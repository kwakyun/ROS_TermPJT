"""ROS 2 노드: 학습한 RL 정책으로 실물 로봇을 20 Hz로 제어한다 (PC에서 실행).

흐름:  /real/joint_states + /cube_obs  →  PolicyCore(관측 생성 → 정책 추론 → IK)  →  /joint_targets
       (Jetson arm_io 가 /joint_targets 를 받아 관절 속도 제한 램프로 서보에 전달)

서비스 (std_srvs/srv/Trigger)
  /pickplace/ready : 준비 자세로 이동(그리퍼 열림). 회차 사이 초기화에 사용
  /pickplace/start : 회차 시작(30 s 타이머, 로그 파일 생성). 시작 후 사람 개입 금지
  /pickplace/stop  : 즉시 정지(현재 자세 유지)

실행:
  source /opt/ros/humble/setup.bash && source ~/termproject/.venv/bin/activate
  export ROS_DOMAIN_ID=<조 번호>
  python3 real/policy_runner.py --config real/config/real.yaml [--run A_sym_s7]
  ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: true}"
  ros2 service call /pickplace/ready std_srvs/srv/Trigger
  ros2 service call /pickplace/start std_srvs/srv/Trigger
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pickplace.controller import PolicyCore, ready_pose  # noqa: E402
from pickplace.env import DEFAULT_MODEL  # noqa: E402
from pickplace.evaluate import load_policy  # noqa: E402
from pickplace.kinematics import GRIPPER_INDEX, JOINT_NAMES, ROLL_INDEX, ArmKinematics  # noqa: E402

try:
    from real.recovery import RecoveryWrapper  # noqa: E402
except ImportError:
    from .recovery import RecoveryWrapper  # noqa: E402


CSV_HEADER = [
    "t", *[f"q_{n}" for n in JOINT_NAMES], "cube_visible", "cube_x", "cube_y",
    "cube_yaw", "est_x", "est_y", "est_z", "grasped_est",
    "a_dx", "a_dy", "a_dz", "a_dyaw", "a_grip", *[f"tgt_{n}" for n in JOINT_NAMES],
    "ik_error", "vision_frozen", "hold_close", "trim_lift", "trim_elbow",
    "trim_pan", "trim_wflex", "trim_wroll", "recovery_state", "recovery_count",
    "approach_guard",                 # 이름 기반 리더(inspect_real_trial)와 호환
    "recovery_reason",                # 38번째 열
    "grasp_obs_remap",                # 39번째 열
    "grasp_hold_clamp",               # 40번째 열
    "grasp_obs_recenter",             # 41번째(끝) 열
]


OBS_CUBE_REL_XY = slice(16, 18)       # observation.py [16:19] 큐브 - 제어점 의 x, y


class _ObsGripRemapModel:
    """정책 입력 관측의 그리퍼 관절(obs[GRIPPER_INDEX])만 바꿔 predict 하는 1회용 프록시.

    recenter=True 이면 큐브-제어점 x,y(obs[16:18])도 0 으로 둔다(가려진 운반 중 잡을 때 오프셋 제거).
    """

    def __init__(self, model, value: float, recenter: bool = False) -> None:
        self.model = model
        self.value = float(value)
        self.recenter = bool(recenter)
        self.obs_in = None

    def predict(self, obs, deterministic: bool = True):
        o = np.array(obs, copy=True)
        o[GRIPPER_INDEX] = self.value
        if self.recenter:
            o[OBS_CUBE_REL_XY] = 0.0
        self.obs_in = o
        return self.model.predict(o, deterministic=deterministic)


class RealRunnerAdapter:
    """실물 제어 보정 어댑터(ROS 비의존): 적분 트림·가림 고정·닫힘 대기·그리퍼 오프셋."""

    def __init__(self, core: PolicyCore, kin: ArmKinematics, q_ready: np.ndarray, rn_cfg: dict) -> None:
        self.core = core
        self.kin = kin
        self.q_ready = np.asarray(q_ready, dtype=float)
        self.rn = rn_cfg
        self.grip_idx = GRIPPER_INDEX
        self.grip_off = float(rn_cfg.get("gripper_offset_rad", 0.0))
        self.grip_open_boost = float(rn_cfg.get("gripper_open_boost_rad", 0.0))
        self.trim_ki = float(rn_cfg.get("trim_ki", 0.0))
        self.trim_max = float(rn_cfg.get("trim_max_rad", 0.12))
        self.trim_dz = float(rn_cfg.get("trim_deadzone_rad", 0.005))
        self.floor_anti_windup_z_m = float(rn_cfg.get("floor_anti_windup_z_m", 0.012))
        self.freeze_dist = float(rn_cfg.get("freeze_vision_dist_m", 0.0))
        self.freeze_max_z = float(rn_cfg.get("freeze_vision_max_z_m", 0.065))
        raw_hold = rn_cfg.get("close_hold_q_rad", None)
        self.close_hold_q = None if raw_hold is None else float(raw_hold)
        self.close_hold_max_s = float(rn_cfg.get("close_hold_max_s", 1.3))
        self.close_stall_s = float(rn_cfg.get("close_hold_stall_s", 0.25))
        self.close_hold_open_thresh = float(rn_cfg.get("close_hold_open_thresh", 0.0))
        # 접근 가드: 수평으로 큐브 옆에 있는 동안(그리퍼 열림) 목표 제어점 z 하한. 0 이면 비활성.
        self.approach_guard_z = float(rn_cfg.get("approach_guard_z_m", 0.0) or 0.0)
        self.approach_guard_xy = float(rn_cfg.get("approach_guard_xy_m", 0.006))
        # 잡힘 관측 재매핑: 실물 그리퍼가 큐브에 막혀 q≈0.17 에서 멈추면(시뮬은 0.01~0.09 까지 조임)
        # 정책이 들기 단계로 넘어가지 못한다. 안정 정지 시 정책 관측의 q_grip 만 target 으로 바꾼다.
        self.grasp_obs_remap_enabled = bool(rn_cfg.get("grasp_obs_remap_enabled", False))
        band = rn_cfg.get("grasp_obs_band", [0.10, 0.30]) or [0.10, 0.30]
        self.grasp_obs_band = (float(band[0]), float(band[1]))
        self.grasp_obs_target = float(rn_cfg.get("grasp_obs_target", 0.02))
        self.grasp_obs_stall_s = float(rn_cfg.get("grasp_obs_stall_s", 0.15))
        # 잡힘 재매핑 중 정책 관측의 큐브-제어점 x,y 를 0 으로(실물은 운반 중 큐브가 가려 잡을 때 오프셋이 남음).
        self.grasp_obs_recenter_enabled = bool(rn_cfg.get("grasp_obs_recenter_enabled", False))
        # 잡힘 재매핑 중 wrist_roll 목표를 잡을 때 측정 roll ± window 로 제한. 0 이면 비활성.
        self.grasp_roll_window = float(rn_cfg.get("grasp_roll_window_rad", 0.0) or 0.0)
        # 잡은 채 운반 중 그리퍼 서보 과부하 방지: 측정값보다 이 이상 더 닫힌 명령은 내지 않는다.
        self.grasp_hold_squeeze = float(rn_cfg.get("grasp_hold_squeeze_rad", 0.08))
        # arm_io 가 한 관절이라도 한계 밖이면 명령 전체를 거부하므로 최종 raw 를 joints.yaml 한계-margin 으로 자른다.
        self.joint_limit_margin = float(rn_cfg.get("joint_limit_margin_rad", 0.002))
        self.raw_limits = self._load_raw_limits()
        self.ready_step_rad = float(rn_cfg.get("ready_step_rad", 0.15))
        self.max_jump = float(rn_cfg["max_target_jump_rad"])
        self.step_lim_arm = np.asarray(core.cfg["robot"]["max_joint_vel_rad_s"][:5], dtype=float) * core.dt
        self.reset()

    def reset(self) -> None:
        self.core.reset()
        self.q_trim = np.zeros(len(JOINT_NAMES), dtype=float)
        self.q_exp_prev = None
        self._q_prev_meas = None
        self._last_a_dz = 0.0
        self._saw_fresh_det = False
        self.close_hold_t0 = None
        self.close_hold_arm_q = None
        self.close_last_g = None
        self.close_stall_acc = 0.0
        self.close_hold_done = False
        self.grasp_obs_last_g = None
        self.grasp_obs_stall_acc = 0.0
        self.grasp_obs_active = False
        self.grasp_roll_ref = None

    def _load_raw_limits(self) -> np.ndarray:
        lim = np.array(self.kin.ranges, dtype=float)
        try:
            path = ROOT / "jetson_ws/src/termproject_hw/config/joints.yaml"
            d = yaml.safe_load(path.read_text(encoding="utf-8"))["limit_rad"]
            out = np.array([[float(d[n][0]), float(d[n][1])] for n in JOINT_NAMES], dtype=float)
            if out.shape == lim.shape and np.all(out[:, 0] < out[:, 1]):
                lim = out
        except Exception:
            pass
        m = max(0.0, self.joint_limit_margin)
        lo, hi = lim[:, 0] + m, lim[:, 1] - m
        bad = lo >= hi
        lo[bad], hi[bad] = lim[bad, 0], lim[bad, 1]
        return np.stack([lo, hi], axis=1)

    def _update_grasp_obs_remap(self, g_now: float) -> bool:
        """닫힘 명령 중 q_grip 이 band 안에서 stall_s 이상 정지(|Δq|<0.008/틱)하면 True. 실제 q 기준."""
        lo, hi = self.grasp_obs_band
        if not (self.grasp_obs_remap_enabled and self.core.grip_closed_cmd and lo <= g_now <= hi):
            self.grasp_obs_last_g = None
            self.grasp_obs_stall_acc = 0.0
            self.grasp_obs_active = False
            return False
        if self.grasp_obs_last_g is None:
            self.grasp_obs_last_g = g_now
            self.grasp_obs_stall_acc = 0.0
        elif abs(g_now - self.grasp_obs_last_g) < 0.008:
            self.grasp_obs_stall_acc += self.core.dt
        else:
            self.grasp_obs_stall_acc = 0.0
            self.grasp_obs_last_g = g_now
        if self.grasp_obs_stall_acc + 1e-9 >= self.grasp_obs_stall_s:
            self.grasp_obs_active = True
        return self.grasp_obs_active

    def _gp_z_lowering_mask(self, q_meas: np.ndarray, shortfall: np.ndarray, eps: float = 1e-3) -> np.ndarray:
        """관절별: shortfall 방향으로 trim 이 늘면 제어점 z 가 내려가는가(FK 유한차분)."""
        z0 = float(self.kin.fk(q_meas)["grasp_point"][2])
        mask = np.zeros(5, dtype=bool)
        for idx in range(5):
            qd = np.asarray(q_meas, dtype=float).copy()
            qd[idx] += eps
            dz_dq = (float(self.kin.fk(qd)["grasp_point"][2]) - z0) / eps
            mask[idx] = abs(dz_dq) > 1e-4 and dz_dq * float(shortfall[idx]) < 0.0
        return mask

    def raw_to_policy_q(self, q_raw: np.ndarray) -> np.ndarray:
        q = np.asarray(q_raw, dtype=float).copy()
        q[self.grip_idx] -= self.grip_off
        return q

    def policy_to_raw_q(self, q_pol: np.ndarray, q_meas_pol: np.ndarray | None = None,
                        step_limit: float | None = None) -> np.ndarray:
        lim = self.kin.ranges
        q = np.clip(np.asarray(q_pol, dtype=float), lim[:, 0], lim[:, 1])
        if q_meas_pol is not None:
            j = self.max_jump if step_limit is None else float(step_limit)
            q = np.clip(q, q_meas_pol - j, q_meas_pol + j)
        q = q.copy()
        boost = self.grip_open_boost if q[self.grip_idx] > 0.3 else 0.0
        g_hi = lim[self.grip_idx, 1] + abs(self.grip_off) + max(0.0, self.grip_open_boost)
        q[self.grip_idx] = float(np.clip(q[self.grip_idx] + self.grip_off + boost, lim[self.grip_idx, 0], g_hi))
        if q_meas_pol is not None and self.grasp_obs_active:
            q[self.grip_idx] = max(q[self.grip_idx], float(q_meas_pol[self.grip_idx]) + self.grip_off
                                   - self.grasp_hold_squeeze)
        return np.clip(q, self.raw_limits[:, 0], self.raw_limits[:, 1])

    def step(self, t: float, q_meas_pol: np.ndarray, cxy, cyaw):
        q_meas = np.asarray(q_meas_pol, dtype=float)
        gp = self.kin.fk(q_meas)["grasp_point"]

        cxy_eff, cyaw_eff = cxy, cyaw
        vision_frozen = False
        if (
            self.freeze_dist > 0.0
            and cxy is not None
            and self._saw_fresh_det
            and not self.core.grip_closed_cmd
            and self.core.estimator.xy is not None
        ):
            if np.linalg.norm(gp[:2] - self.core.estimator.xy) < self.freeze_dist and gp[2] < self.freeze_max_z:
                cxy_eff, cyaw_eff = None, None
                vision_frozen = True
        if cxy is not None:
            self._saw_fresh_det = True

        # 판단은 이전 틱의 닫힘 명령 + 실제 q_grip 기준. 재매핑은 정책 관측 obs[5] 에만 적용되고
        # FK·추정기·grasp 판정·IK·닫힘대기·trim·가드·반환/로그·recovery 는 모두 실제 q_meas 를 쓴다.
        remap = self._update_grasp_obs_remap(float(q_meas[self.grip_idx]))
        if not remap:
            self.grasp_roll_ref = None
        elif self.grasp_roll_ref is None:   # 재매핑이 켜지는 틱의 측정 roll 을 기준으로 고정
            self.grasp_roll_ref = float(q_meas[ROLL_INDEX])
        recenter = bool(remap and self.grasp_obs_recenter_enabled)
        if remap:
            proxy = _ObsGripRemapModel(self.core.model, self.grasp_obs_target, recenter=recenter)
            real_model, self.core.model = self.core.model, proxy
            try:
                q_target, action, info = self.core.step(q_meas, cxy_eff, cyaw_eff)
            finally:
                self.core.model = real_model
            info = {**info, "obs": proxy.obs_in}
        else:
            q_target, action, info = self.core.step(q_meas, cxy_eff, cyaw_eff)
        q_target, guard_meta = self._apply_approach_guard(q_target, gp)

        hold_close = False
        if self.close_hold_q is not None:
            should_reset = (
                action[4] <= self.close_hold_open_thresh
                if self.close_hold_t0 is not None
                else action[4] <= 0.0
            )
            if should_reset:
                self.close_hold_t0 = None
                self.close_hold_arm_q = None
                self.close_last_g = None
                self.close_stall_acc = 0.0
                self.close_hold_done = False
            else:
                g_now = float(q_meas[self.grip_idx])
                if self.close_hold_t0 is None:
                    self.close_hold_t0 = float(t)
                    self.close_hold_arm_q = q_meas[:5].copy()
                    self.close_last_g = g_now
                    self.close_stall_acc = 0.0
                    self.close_hold_done = False
                else:
                    if abs(g_now - self.close_last_g) < 0.008:
                        self.close_stall_acc += self.core.dt
                    else:
                        self.close_stall_acc = 0.0
                        self.close_last_g = g_now
                elapsed = float(t) - self.close_hold_t0
                if (g_now <= self.close_hold_q or elapsed >= self.close_hold_max_s
                        or (elapsed >= 0.30 and self.close_stall_acc >= self.close_stall_s)):
                    self.close_hold_done = True
                if not self.close_hold_done:
                    q_target = q_target.copy()
                    q_target[:5] = self.close_hold_arm_q
                    hold_close = True

        roll_lo = roll_hi = None
        roll_at_edge = 0                    # -1: 하한, +1: 상한에 붙음 (해당 방향 trim 누적 차단)
        if self.grasp_roll_window > 0.0 and self.grasp_roll_ref is not None:
            roll_lo = self.grasp_roll_ref - self.grasp_roll_window
            roll_hi = self.grasp_roll_ref + self.grasp_roll_window
            r_raw = float(q_target[ROLL_INDEX])
            r_clip = float(np.clip(r_raw, roll_lo, roll_hi))
            if r_clip <= roll_lo + 1e-9:
                roll_at_edge = -1
            elif r_clip >= roll_hi - 1e-9:
                roll_at_edge = +1
            if r_clip != r_raw:
                q_target = q_target.copy()
                q_target[ROLL_INDEX] = r_clip

        if not hold_close and self.trim_ki > 0.0 and self.trim_max > 0.0 and self.q_exp_prev is not None:
            floor_block = (
                self.floor_anti_windup_z_m > 0.0
                and gp[2] <= self.floor_anti_windup_z_m
                and self._q_prev_meas is not None
                and float(np.max(np.abs(q_meas[:5] - self._q_prev_meas))) < 1e-3
                and self._last_a_dz < -0.1
            )
            shortfall = self.q_exp_prev - q_meas[:5]
            # 바닥 근처(gp_z <= floor_anti_windup_z_m)에서는 정지 여부와 무관하게 z 를 낮추는 방향의 누적 차단
            lowers_z = (self._gp_z_lowering_mask(q_meas, shortfall)
                        if self.floor_anti_windup_z_m > 0.0 and gp[2] <= self.floor_anti_windup_z_m
                        else np.zeros(5, dtype=bool))
            for idx in range(5):
                if abs(shortfall[idx]) > self.trim_dz:
                    is_rewind = shortfall[idx] * self.q_trim[idx] < 0.0
                    if (floor_block or lowers_z[idx]) and not is_rewind:
                        continue
                    # roll 창 경계에 붙은 목표는 바깥 방향으로 trim 을 쌓지 않는다(와인드업 방지)
                    if idx == ROLL_INDEX and roll_at_edge != 0 and shortfall[idx] * roll_at_edge > 0.0:
                        continue
                    rate = self.trim_ki * (2.0 if is_rewind else 1.0)
                    self.q_trim[idx] = float(np.clip(self.q_trim[idx] + rate * shortfall[idx] * self.core.dt,
                                                     -self.trim_max, self.trim_max))

        if hold_close:
            self.q_exp_prev = q_meas[:5].copy()
        else:
            self.q_exp_prev = q_meas[:5] + np.clip(q_target[:5] - q_meas[:5], -self.step_lim_arm, self.step_lim_arm)

        self._q_prev_meas = q_meas[:5].copy()
        self._last_a_dz = float(action[2])

        if roll_lo is not None:             # 목표 + trim 이 창 밖으로 나가지 않도록 trim 자체를 제한
            r_t = float(q_target[ROLL_INDEX])
            self.q_trim[ROLL_INDEX] = float(np.clip(self.q_trim[ROLL_INDEX], roll_lo - r_t, roll_hi - r_t))
        q_cmd = q_target.copy()
        q_cmd[:5] += self.q_trim[:5]
        if hold_close:                      # 닫힘 대기가 팔 목표를 덮어썼으므로 가드는 무효
            guard_meta["approach_guard"] = False
        g_floor = float(q_meas[self.grip_idx]) + self.grip_off - self.grasp_hold_squeeze
        hold_clamp = bool(self.grasp_obs_active and float(q_cmd[self.grip_idx]) + self.grip_off < g_floor)
        meta = {"vision_frozen": vision_frozen, "hold_close": hold_close, "q_trim": self.q_trim.copy(),
                "grasp_obs_remap": bool(remap), "grasp_hold_clamp": hold_clamp,
                "grasp_obs_recenter": recenter, "grasp_roll_clamp": roll_lo is not None, **guard_meta}
        return q_cmd, q_target, action, info, meta

    def _apply_approach_guard(self, q_target: np.ndarray, gp_meas: np.ndarray) -> tuple[np.ndarray, dict]:
        """그리퍼가 열린 채 큐브와 수평으로 떨어져 있으면 목표 제어점 z 를 approach_guard_z 이상으로 올린다.

        실물에서는 x 수렴이 z 하강보다 늦어 손가락이 큐브 옆면을 밀어내므로, 수평 정렬 전에는 큐브 윗면
        높이 아래로 내려가지 못하게 한다. 목표 xy 는 유지하고 z 만 올려 IK 를 다시 푼다(실패 시 원 목표 유지).
        """
        gm = {"approach_guard": False, "approach_guard_ik_fail": False, "approach_guard_ik_err": 0.0}
        cube_xy = self.core.estimator.xy
        if (
            self.approach_guard_z <= 0.0
            or self.core.grip_closed_cmd
            or cube_xy is None
            or float(np.linalg.norm(np.asarray(gp_meas[:2]) - np.asarray(cube_xy))) <= self.approach_guard_xy
        ):
            return q_target, gm
        tgt_gp = self.kin.fk(q_target)["grasp_point"]
        if tgt_gp[2] >= self.approach_guard_z:
            return q_target, gm
        want = np.array([tgt_gp[0], tgt_gp[1], self.approach_guard_z])
        q_new, err = self.kin.solve(q_target, want)       # roll·gripper 는 q_target 값 유지
        gm["approach_guard_ik_err"] = float(err)
        new_z = float(self.kin.fk(q_new)["grasp_point"][2])
        if err > self.core.mapper.max_ik_err or new_z <= float(tgt_gp[2]):
            gm["approach_guard_ik_fail"] = True
            return q_target, gm
        q_out = np.asarray(q_target, dtype=float).copy()
        q_out[:5] = q_new[:5]
        gm["approach_guard"] = True
        return q_out, gm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "real/config/real.yaml"))
    ap.add_argument("--run", default=None)
    args, ros_args = ap.parse_known_args()
    rcfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    rn = rcfg["runner"]
    run = args.run or rn["run"]
    run_dir = ROOT / "runs" / run
    cfg = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8"))
    model = load_policy(run_dir / f"policy_{rn['which']}.zip", cfg["training"]["algorithm"])
    c = cfg["control"]
    kin = ArmKinematics(DEFAULT_MODEL, iterations=c["ik_iterations"], damping=c["ik_damping"],
                        orientation_weight=c["ik_orientation_weight"])
    core = PolicyCore(cfg, kin, model)
    q_ready = ready_pose(cfg, kin)
    adapter = RealRunnerAdapter(core, kin, q_ready, rn)
    runner = RecoveryWrapper(adapter, rn)
    sim_hz = 1.0 / core.dt
    if abs(sim_hz - rn["rate_hz"]) > 1e-6:
        raise ValueError(f"rate_hz({rn['rate_hz']}) must equal simulation control rate ({sim_hz})")

    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray
    from std_srvs.srv import Trigger

    class PolicyRunner(Node):
        def __init__(self) -> None:
            super().__init__("policy_runner")
            ros = rcfg["ros"]
            self.pub = self.create_publisher(JointState, ros["joint_target_topic"], 10)
            self.create_subscription(JointState, ros["joint_state_topic"], self.on_joint, 10)
            self.create_subscription(Float64MultiArray, ros["cube_topic"], self.on_cube, 10)
            self.create_service(Trigger, "/pickplace/ready", self.srv_ready)
            self.create_service(Trigger, "/pickplace/start", self.srv_start)
            self.create_service(Trigger, "/pickplace/stop", self.srv_stop)
            self.q = None
            self.q_time = 0.0
            self.cube = None
            self.cube_time = 0.0
            self.cube_seq = 0
            self.running = False
            self.moving_ready = False
            self.ready_t0 = 0.0
            self.t0 = 0.0
            self.log = None
            self.trial = 0
            self.last_recovery_state = "POLICY"
            self.create_timer(1.0 / rn["rate_hz"], self.tick)
            self.get_logger().info(
                f"policy {run}/policy_{rn['which']}.zip loaded, obs={cfg['observation']['variant']}, "
                f"gripper_offset={adapter.grip_off:+.3f}, trim_ki={adapter.trim_ki:.2f}, "
                f"freeze_dist={adapter.freeze_dist:.3f}, close_hold_q={adapter.close_hold_q}, "
                f"recovery={runner.recovery_enabled}"
            )

        # ---------------- 입력
        def on_joint(self, msg: JointState) -> None:
            pos = dict(zip(msg.name, msg.position))
            if all(n in pos for n in JOINT_NAMES):
                self.q = runner.raw_to_policy_q([pos[n] for n in JOINT_NAMES])
                self.q_time = time.monotonic()

        def on_cube(self, msg: Float64MultiArray) -> None:
            x, y, yaw, valid = msg.data[:4]
            if valid > 0.5:
                self.cube = (np.array([x, y]), float(yaw))
                self.cube_time = time.monotonic()
                self.cube_seq += 1

        # ---------------- 출력
        def send(self, q: np.ndarray, step_limit: float | None = None) -> None:
            q_raw = runner.policy_to_raw_q(q, q_meas_pol=self.q, step_limit=step_limit)
            m = JointState()
            m.header.stamp = self.get_clock().now().to_msg()
            m.name = list(JOINT_NAMES)
            m.position = [float(v) for v in q_raw]
            self.pub.publish(m)

        # ---------------- 서비스
        def srv_ready(self, req, res):
            self.finish("ready requested")
            runner.reset()
            self.last_recovery_state = "POLICY"
            if self.q is None or time.monotonic() - self.q_time > rn["joint_timeout_s"]:
                self.moving_ready = False
                self.send(q_ready)
                res.success, res.message = False, "no fresh /real/joint_states (sent q_ready once)"
                return res
            self.ready_t0 = time.monotonic()
            self.moving_ready = True
            self.send(q_ready, step_limit=runner.ready_step_rad)
            res.success, res.message = True, "ramping to ready pose (gripper open)"
            return res

        def srv_start(self, req, res):
            self.moving_ready = False
            if self.q is None or time.monotonic() - self.q_time > rn["joint_timeout_s"]:
                res.success, res.message = False, "no fresh /real/joint_states"
                return res
            if np.max(np.abs(self.q[:5] - q_ready[:5])) > 0.08:
                res.success, res.message = False, "robot is not at ready pose: call /pickplace/ready first"
                return res
            if rn.get("require_cube_on_start", False):
                if self.cube is None or time.monotonic() - self.cube_time > rn["cube_timeout_s"]:
                    res.success, res.message = False, "no fresh /cube_obs: verify cube visibility before start"
                    return res
            runner.reset()
            self.last_recovery_state = "POLICY"
            self.trial += 1
            log_dir = ROOT / rn["log_dir"]
            log_dir.mkdir(parents=True, exist_ok=True)
            path = log_dir / f"{datetime.now():%Y%m%d_%H%M%S}_trial{self.trial}.csv"
            self.log_file = path.open("w", newline="")
            self.log = csv.writer(self.log_file)
            self.log.writerow(CSV_HEADER)
            self.t0 = time.monotonic()
            self.running = True
            res.success, res.message = True, f"trial {self.trial} started, log {path.name}"
            self.get_logger().info(res.message)
            return res

        def srv_stop(self, req, res):
            self.moving_ready = False
            self.finish("stopped by service")
            res.success, res.message = True, "stopped"
            return res

        def finish(self, why: str) -> None:
            if self.running:
                self.running = False
                if self.q is not None:
                    self.send(self.q)                 # 현재 자세 유지
                if self.log:
                    self.log_file.close()
                    self.log = None
                self.get_logger().info(f"trial {self.trial} end: {why}")

        # ---------------- 20 Hz 제어 루프
        def tick(self) -> None:
            now = time.monotonic()
            if self.moving_ready:
                if self.q is None or now - self.q_time > rn["joint_timeout_s"]:
                    self.moving_ready = False
                    self.get_logger().warn("ready ramp aborted: joint state timeout")
                    return
                self.send(q_ready, step_limit=runner.ready_step_rad)
                if ((np.max(np.abs(self.q[:5] - q_ready[:5])) <= 0.05
                        and abs(self.q[runner.grip_idx] - q_ready[runner.grip_idx]) <= 0.12)
                        or (now - self.ready_t0 >= 8.0)):
                    self.moving_ready = False
                    self.get_logger().info("ready pose reached")
                return
            if not self.running:
                return
            t = now - self.t0
            if t >= rn["time_limit_s"]:
                self.finish("time limit 30 s")
                return
            if self.q is None or now - self.q_time > rn["joint_timeout_s"]:
                self.finish("joint state timeout (safety stop)")
                return
            fresh = self.cube is not None and now - self.cube_time <= rn["cube_timeout_s"]
            cxy, cyaw = (self.cube if fresh else (None, None))
            q_cmd, q_target, action, info, meta = runner.step(t, self.q, cxy, cyaw, cube_seq=(self.cube_seq if fresh else None))
            rec_state = meta.get("recovery_state", "POLICY")
            if rec_state != self.last_recovery_state:
                self.get_logger().info(
                    f"recovery state: {self.last_recovery_state} -> {rec_state} "
                    f"(count={int(meta.get('recovery_count', 0))}, trigger={meta.get('recovery_trigger')})"
                )
                self.last_recovery_state = rec_state
            self.send(q_cmd)
            if self.log:
                e = info["cube_est"]
                qt = meta["q_trim"]
                self.log.writerow([round(t, 3), *np.round(self.q, 4), int(fresh),
                                   *(np.round(cxy, 4) if fresh else ["", ""]), round(cyaw, 4) if fresh else "",
                                   *np.round(e, 4), int(info["grasped_est"]), *np.round(action, 3),
                                   *np.round(q_target, 4), round(info["ik_error"] * 1000, 2),
                                   int(meta["vision_frozen"]), int(meta["hold_close"]),
                                   round(float(qt[1]), 4), round(float(qt[2]), 4),
                                   round(float(qt[0]), 4), round(float(qt[3]), 4), round(float(qt[4]), 4),
                                   meta.get("recovery_state", "POLICY"), int(meta.get("recovery_count", 0)),
                                   int(bool(meta.get("approach_guard", False))),
                                   meta.get("recovery_reason") or "",
                                   int(bool(meta.get("grasp_obs_remap", False))),
                                   int(bool(meta.get("grasp_hold_clamp", False))),
                                   int(bool(meta.get("grasp_obs_recenter", False)))])

    rclpy.init(args=ros_args)
    node = PolicyRunner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.finish("shutdown")
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
