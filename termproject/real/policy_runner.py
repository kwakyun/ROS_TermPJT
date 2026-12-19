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
  python3 real/policy_runner.py --config real/config/real.yaml [--run A_front_p25_h1]
  ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: true}"
  ros2 service call /pickplace/ready std_srvs/srv/Trigger
  ros2 service call /pickplace/start std_srvs/srv/Trigger
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pickplace.controller import PolicyCore, approach_params, ready_pose  # noqa: E402
from pickplace.env import CLOSE_HOLD_DEFAULTS, DEFAULT_MODEL, RATE_LIMIT_MODES, rate_limited_delta  # noqa: E402
from pickplace.evaluate import load_policy  # noqa: E402
from pickplace.kinematics import GRIPPER_INDEX, JOINT_NAMES, ROLL_INDEX, ArmKinematics  # noqa: E402
from pickplace.observation import est_goal_margin  # noqa: E402

try:
    from real.recovery import RecoveryWrapper  # noqa: E402
    from real.vision import load_homography, reproject_parallax  # noqa: E402
except ImportError:
    from .recovery import RecoveryWrapper  # noqa: E402
    from .vision import load_homography, reproject_parallax  # noqa: E402


INHAND_HEIGHT_MODES = ("none", "hold", "comp")   # runner.inhand_height_mode (W10)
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
    "grasp_obs_recenter",             # first 41 columns remain compatible
    "policy_a_grip", "release_latched", "hold_open", "release_state", "release_open_confirmed",
]


OBS_CUBE_REL_XY = slice(16, 18)       # observation.py [16:19] 큐브 - 제어점 의 x, y


CONTRACT = "contract"                 # runner 값 대신 정책 run_config 계약을 쓰라는 표시


def select_runner_cfg(rn_cfg: dict, cfg: dict) -> dict:
    """real.yaml runner 섹션 → 이 정책에 쓸 runner 설정 (단일 계약 = 정책 run_config).

    runner.by_approach.<control.approach> 블록이 있으면 그 키로 덮어쓴다. 접근 방식은 run_config 가 정하므로
    runner.run 만 바꾸면 그 정책에 맞는 보정 묶음이 따라온다(수직 정책 = 블록 없음 = 기존 값 그대로).
    반환값에는 by_approach 키가 없다(두 번 적용 방지)."""
    out = {k: v for k, v in rn_cfg.items() if k != "by_approach"}
    block = (rn_cfg.get("by_approach") or {}).get(approach_params(cfg)["approach"])
    if block:
        out.update(copy.deepcopy(block))
    return out


def runner_ready_pose(cfg: dict, kin: ArmKinematics, rn_cfg: dict | None = None) -> np.ndarray:
    """grasp_roll_offset_rad 를 반영한 실물/시뮬 준비 자세 계산.
    front_tilt 정책은 ready_pose(cfg, kin) 경로(robot.ready_ctrl_point_xyz·ready_pitch_deg)만 쓴다."""
    off = float((rn_cfg or {}).get("grasp_roll_offset_rad", 0.0) or 0.0)
    if abs(off) < 1e-9:
        return ready_pose(cfg, kin)
    if approach_params(cfg)["approach"] != "down":
        raise ValueError("grasp_roll_offset_rad is a down-approach proxy; front_tilt roll is set by the IK contract")
    r = cfg["robot"]
    lo, hi = kin.ranges[ROLL_INDEX]
    roll_val = float(np.clip(float(r["ready_wrist_roll_rad"]) + off, lo, hi))
    q0 = np.array([0.0, 0.3, 0.0, 1.3, roll_val, float(r["gripper_open_rad"])], dtype=float)
    q, err = kin.solve(q0, r["ready_tcp_xyz"])
    if err > 2e-3:
        raise RuntimeError(f"runner ready pose IK error {err * 1000:.1f} mm")
    return q


class _ObsGripRemapModel:
    """정책 입력 관측의 그리퍼(obs[5])·상대 xy·가상 roll 오프셋을 바꿔 predict 하는 1회용 프록시.

    recenter=True 이면 큐브-제어점 x,y(obs[16:18])도 0 으로 둔다(가려진 운반 중 잡을 때 오프셋 제거).
    roll_offset != 0 이면 정책 관측의 wrist_roll 과 gripper_yaw(sin 2φ, cos 2φ)를 가상 오프셋만큼
    보정해 수직 파지 정책이 수평(±90°) 자세에서도 동일 관측 공간에서 추론하도록 한다.
    """

    def __init__(
        self,
        model,
        value: float | None = None,
        recenter: bool = False,
        roll_offset: float = 0.0,
        roll_to_yaw_sign: float = 1.0,
        recenter_xy: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self.model = model
        self.value = None if value is None else float(value)
        self.recenter = bool(recenter)
        self.roll_offset = float(roll_offset)
        self.roll_to_yaw_sign = float(roll_to_yaw_sign)
        self.recenter_xy = (float(recenter_xy[0]), float(recenter_xy[1]))
        self.obs_in = None

    def predict(self, obs, deterministic: bool = True):
        o = np.array(obs, copy=True)
        if self.value is not None:
            o[GRIPPER_INDEX] = self.value
        if self.recenter:
            o[OBS_CUBE_REL_XY] = self.recenter_xy
        if abs(self.roll_offset) > 1e-9:
            o[ROLL_INDEX] = float(o[ROLL_INDEX]) - self.roll_offset
            delta = -2.0 * self.roll_to_yaw_sign * self.roll_offset
            s2, c2 = float(o[9]), float(o[10])
            cd, sd = math.cos(delta), math.sin(delta)
            o[9] = s2 * cd + c2 * sd
            o[10] = c2 * cd - s2 * sd
        self.obs_in = o
        return self.model.predict(o, deterministic=deterministic)


class MinJerkTrajectory:
    """ROS 비의존 5차 최소저크(S-curve) 관절 궤적 생성기.

    모든 관절이 동일 구간 시간 T_k 에 동시 도착하며 시작·종료 속도와 가속도가 0이다.
    """

    def __init__(
        self,
        waypoints: list[np.ndarray],
        vel_lim: np.ndarray | list[float],
        min_seg_s: list[float] | float = 0.80,
        t0: float = 0.0,
    ) -> None:
        if len(waypoints) < 2:
            raise ValueError("waypoints must contain at least 2 points")
        self.waypoints = [np.asarray(w, dtype=float).copy() for w in waypoints]
        self.vel_lim = np.maximum(np.asarray(vel_lim, dtype=float), 1e-4)
        self.t0 = float(t0)
        n_seg = len(self.waypoints) - 1
        if isinstance(min_seg_s, (int, float)):
            mins = [float(min_seg_s)] * n_seg
        else:
            mins = [float(x) for x in min_seg_s]
        if len(mins) != n_seg:
            raise ValueError(f"min_seg_s length {len(mins)} != {n_seg}")
        self.seg_durations: list[float] = []
        for k in range(n_seg):
            dq = np.abs(self.waypoints[k + 1] - self.waypoints[k])
            if float(np.max(dq)) <= 1e-9:
                dur = 0.0
            else:
                dur = max(mins[k], 1.875 * float(np.max(dq / self.vel_lim)))
            self.seg_durations.append(dur)
        self.total_duration = float(sum(self.seg_durations))

    def eval(self, t: float) -> tuple[np.ndarray, bool]:
        """시각 t 에서 (목표 관절각, 완료 여부) 반환."""
        elapsed = float(t) - self.t0
        if self.total_duration <= 1e-9 or elapsed >= self.total_duration:
            return self.waypoints[-1].copy(), True
        if elapsed <= 0.0:
            return self.waypoints[0].copy(), False
        acc = 0.0
        for k, dur in enumerate(self.seg_durations):
            if dur <= 1e-9:
                continue
            if elapsed <= acc + dur or k == len(self.seg_durations) - 1:
                tau = float(np.clip((elapsed - acc) / dur, 0.0, 1.0))
                s = tau * tau * tau * (10.0 + tau * (-15.0 + 6.0 * tau))
                qa, qb = self.waypoints[k], self.waypoints[k + 1]
                return qa + s * (qb - qa), False
            acc += dur
        return self.waypoints[-1].copy(), True


def build_ready_trajectory(
    q_start: np.ndarray,
    q_ready: np.ndarray,
    kin: ArmKinematics,
    mapper,
    t0: float = 0.0,
    vel_rad_s: float = 0.35,
    clear_back_m: float = 0.04,
    clear_up_m: float = 0.04,
    clear_min_z_m: float = 0.060,
    min_seg1_s: float = 0.50,
    min_seg2_s: float = 0.80,
    max_vel: np.ndarray | list[float] | None = None,
) -> MinJerkTrajectory:
    """놓기 후 큐브 간섭 회피(후·상방 이격 + 그리퍼 열림) 후 ready 까지 2구간 S-curve 생성."""
    qs = np.asarray(q_start, dtype=float).copy()
    qr = np.asarray(q_ready, dtype=float).copy()
    base_vel = (
        np.asarray(max_vel, dtype=float).copy()
        if max_vel is not None
        else np.array([0.35, 0.35, 0.35, 0.45, 0.55, 0.60], dtype=float)
    )
    vel_lim = base_vel.copy()
    vel_lim[:5] = np.minimum(base_vel[:5], float(vel_rad_s))
    gp0 = kin.fk(qs)["grasp_point"]
    gp_r = kin.fk(qr)["grasp_point"]
    if (
        float(gp0[2]) < float(clear_min_z_m)
        and float(np.max(np.abs(qs[:5] - qr[:5]))) > 0.08
        and float(gp0[0]) > float(gp_r[0]) + 0.02
    ):
        want = np.array(
            [
                float(gp0[0]) - float(clear_back_m),
                float(gp0[1]),
                max(float(gp0[2]) + float(clear_up_m), float(clear_min_z_m)),
            ],
            dtype=float,
        )
        q_new, _, ik_ok = mapper.solve(qs, want)
        if ik_ok and float(kin.fk(q_new)["grasp_point"][2]) > float(gp0[2]) + 0.01:
            q_clear = qs.copy()
            q_clear[:5] = q_new[:5]
            q_clear[GRIPPER_INDEX] = float(qr[GRIPPER_INDEX])
            return MinJerkTrajectory([qs, q_clear, qr], vel_lim, [min_seg1_s, min_seg2_s], t0=t0)
    return MinJerkTrajectory([qs, qr], vel_lim, [min_seg2_s], t0=t0)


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
        self.trim_max_vec = np.full(5, self.trim_max, dtype=float)
        trim_by_joint = rn_cfg.get("trim_max_by_joint")
        if isinstance(trim_by_joint, dict):
            for jname, jval in trim_by_joint.items():
                if jname in JOINT_NAMES[:5]:
                    self.trim_max_vec[JOINT_NAMES[:5].index(jname)] = float(jval)
        self.trim_dz = float(rn_cfg.get("trim_deadzone_rad", 0.005))
        # trim 자리의 단일 소유 방식 (W5):
        #   integral (기본, 기존): 기대 이동 부족분 적분 (trim_ki, trim_max*)
        #   carry   : 직전 명령 기준 증분 = control.action_base: commanded 와 같은 의미를 러너 trim 한 곳에서 구현.
        #             q_trim = q_cmd(직전, 팔 0..4) − q_meas. 어느 관절이든 |·| ≥ trim_carry_bound_rad 이면 전부 0(측정 기준 복귀,
        #             controller.action_base 의 bound 규칙과 같음). 불감대 안에서도 정책 증분이 누적돼 빠져나온다.
        #             env 의 control.action_base seam 과 이중 적용하지 않도록, 정책 계약이 commanded 이면 거부한다.
        #   ref_model: 히스테리시스 모델 기준 서보 추종 보상기 (commanded_base 와 병행 허용).
        self.trim_mode = str(rn_cfg.get("trim_mode", "integral") or "integral")
        if self.trim_mode not in ("integral", "carry", "ref_model"):
            raise ValueError(f"runner.trim_mode must be integral|carry|ref_model, got {self.trim_mode!r}")
        # 정책 계약이 commanded 이면 PolicyCore 의 commanded 기준이 서보 띠 갭의 유일한 적분기다(W11).
        self.commanded_base = str(core.cfg.get("control", {}).get("action_base", "measured")) != "measured"
        if self.trim_mode == "carry" and self.commanded_base:
            raise ValueError("runner.trim_mode=carry duplicates control.action_base=commanded (single owner)")
        # integral trim 은 기대 이동 부족분(q_exp_prev − q_meas)을 적분하는데, commanded 목표는 이미 같은 갭을 누적하므로
        # 둘 다 켜면 같은 방향 이중 보정이 된다. real.yaml front 블록은 measured 정책(r1)과 공유되므로 거부 대신 끄고 사유를 남긴다.
        self.trim_disabled_reason = None
        if self.commanded_base and self.trim_mode == "integral" and self.trim_ki > 0.0:
            self.trim_disabled_reason = (f"runner trim_ki={self.trim_ki:g} forced to 0: policy control.action_base=commanded "
                                         "is the single integrator (W11 single owner)")
            self.trim_ki = 0.0
        self.trim_carry_bound = float(rn_cfg.get("trim_carry_bound_rad", 0.06))
        self.ref_trim_engage_rad = float(rn_cfg.get("ref_trim_engage_rad", 0.018))
        self.ref_trim_hold_rad = float(rn_cfg.get("ref_trim_hold_rad", 0.004))
        self.ref_trim_slew_rad = float(rn_cfg.get("ref_trim_slew_rad", 0.004))
        self.ref_trim_rewind_slew_mult = float(rn_cfg.get("ref_trim_rewind_slew_mult", 1.0) or 1.0)
        self.floor_anti_windup_z_m = float(rn_cfg.get("floor_anti_windup_z_m", 0.012))
        raw_floor_goal = rn_cfg.get("floor_anti_windup_goal_z_m", None)
        self.floor_anti_windup_goal_z_m = None if raw_floor_goal is None else float(raw_floor_goal)
        self.freeze_dist = float(rn_cfg.get("freeze_vision_dist_m", 0.0))
        self.freeze_max_z = float(rn_cfg.get("freeze_vision_max_z_m", 0.065))
        raw_hold = rn_cfg.get("close_hold_q_rad", None)
        if raw_hold == CONTRACT:
            # 닫는 동안 팔 정지의 단일 계약 = 정책 run_config control.close_hold (env._apply_close_hold 와 같은 값).
            # 러너 경로에서는 이 어댑터가 유일한 적용자다(PolicyCore·sim step_q 는 env close_hold 를 거치지 않음).
            ch = core.cfg.get("control", {}).get("close_hold", False)
            chc = dict(CLOSE_HOLD_DEFAULTS, **(ch if isinstance(ch, dict) else {})) if ch else None
            self.close_hold_q = None if chc is None else float(chc["q_thr"])
            self.close_hold_max_s = float(chc["max_s"]) if chc else 1.3
            self.close_stall_s = float(chc["stall_s"]) if chc else 0.25
            self.close_hold_open_thresh = float(chc["open_thresh"]) if chc else 0.0
            self.close_hold_min_s = float(chc["min_s"]) if chc else 0.30
            self.close_stall_dq = float(chc["stall_dq"]) if chc else 0.008
        else:
            self.close_hold_q = None if raw_hold is None else float(raw_hold)
            self.close_hold_max_s = float(rn_cfg.get("close_hold_max_s", 1.3))
            self.close_stall_s = float(rn_cfg.get("close_hold_stall_s", 0.25))
            self.close_hold_open_thresh = float(rn_cfg.get("close_hold_open_thresh", 0.0))
            self.close_hold_min_s = 0.30
            self.close_stall_dq = 0.008
        # 목표 놓기(release) 대기·래치·부분열림 비전 가드 (미설정 시 하위호환 비활성)
        raw_open_hold = rn_cfg.get("open_hold_q_rad", None)
        self.open_hold_q = None if raw_open_hold is None else float(raw_open_hold)
        self.open_hold_max_s = float(rn_cfg.get("open_hold_max_s", 0.85))
        self.open_hold_goal_r = float(rn_cfg.get("open_hold_goal_r_m", 0.035))
        self.open_hold_max_z = float(rn_cfg.get("open_hold_max_z_m", 0.016))
        self.release_open_thresh = float(rn_cfg.get("release_open_thresh", -0.15))
        self.release_latch_enabled = bool(rn_cfg.get("release_latch_enabled", False))
        self.release_settle_s = float(rn_cfg.get("release_settle_s", 0.15))
        self.estimator_resight_guard = bool(rn_cfg.get("estimator_resight_guard", False))
        # 접근 가드: 수평으로 큐브 옆에 있는 동안(그리퍼 열림) 목표 제어점 z 하한. 0 이면 비활성.
        self.approach_guard_z = float(rn_cfg.get("approach_guard_z_m", 0.0) or 0.0)
        self.approach_guard_xy = float(rn_cfg.get("approach_guard_xy_m", 0.006))
        self.approach_guard_rearm_xy = float(rn_cfg.get("approach_guard_rearm_xy_m", self.approach_guard_xy))
        self.approach_guard_z_slew = float(rn_cfg.get("approach_guard_z_slew_m", 0.0) or 0.0)
        self.carry_max_z = float(rn_cfg.get("carry_max_z_m", 0.0) or 0.0)
        self.grasp_min_z = float(rn_cfg.get("grasp_min_z_m", 0.0) or 0.0)
        self.post_release_slew_rad = float(rn_cfg.get("post_release_slew_rad", 0.0) or 0.0)
        self.post_release_slew_s = float(rn_cfg.get("post_release_slew_s", 0.60) or 0.60)
        self.post_place_auto_ready = bool(rn_cfg.get("post_place_auto_ready", False))
        self.post_place_enter_margin = float(rn_cfg.get("post_place_enter_margin_m", 0.0015))
        self.post_place_hold_margin = float(rn_cfg.get("post_place_hold_margin_m", 0.0010))
        self.post_place_hold_s = float(rn_cfg.get("post_place_hold_s", 2.2))
        self.ready_traj_vel_rad_s = float(rn_cfg.get("ready_traj_vel_rad_s", 0.35) or 0.35)
        self.ready_clear_back_m = float(rn_cfg.get("ready_clear_back_m", 0.04))
        self.ready_clear_up_m = float(rn_cfg.get("ready_clear_up_m", 0.04))
        self.ready_clear_min_z_m = float(rn_cfg.get("ready_clear_min_z_m", 0.060))
        self.carry_parallax_enabled = bool(rn_cfg.get("carry_parallax_correction", False))
        self.carry_parallax_min_z = float(rn_cfg.get("carry_parallax_min_z_m", 0.015) or 0.015)
        self.carry_parallax_from_h = float(rn_cfg.get("carry_parallax_ref_height_m", 0.025) or 0.025)
        # 손 안 추정 높이 일관화(W10 대안 A, 기본 none). 12/17 실물: 쥔 큐브 판독이 운반 높이에서 판 근처보다
        # −X 9~13 mm 치우침(reports/real_inrange/no_release_diag.md §4, inhand_hold_result.md).
        #   hold: 쥔 동안 제어점 z > min_z 이면 판독을 추정기에 넘기지 않음 → CubeEstimator 가 판 근처 오프셋 + FK 유지
        #         (이 높이에서는 carry_parallax 입력도 없음). 손 안 미끄럼을 못 따라감.
        #   comp: 쥔 동안 판독(carry_parallax 뒤)에 w(z)·comp_xy 를 더함, w = min_z→full_z 에서 0→1 선형. 미끄럼은 따라감.
        # 둘 다 래치(놓기) 이후·빈 손에는 적용하지 않는다. 추정기 계약(CubeEstimator)은 바꾸지 않는다.
        mode = str(rn_cfg.get("inhand_height_mode", "none") or "none")
        if mode not in INHAND_HEIGHT_MODES:
            raise ValueError(f"runner.inhand_height_mode must be {'|'.join(INHAND_HEIGHT_MODES)}, got {mode!r}")
        self.inhand_height_mode = mode
        self.inhand_height_min_z = float(rn_cfg.get("inhand_height_min_z_m", 0.015))
        self.inhand_height_full_z = float(rn_cfg.get("inhand_height_full_z_m", 0.025))
        if mode == "comp" and not self.inhand_height_full_z > self.inhand_height_min_z:
            raise ValueError("runner.inhand_height_full_z_m must be > inhand_height_min_z_m")
        self.inhand_height_comp_xy = np.asarray(rn_cfg.get("inhand_height_comp_xy_m", [0.0, 0.0]), dtype=float)[:2]
        self._surface_z = float(core.cfg["task"]["surface_z_m"])
        self._cube_half = float(core.cfg["task"]["cube_half_size_m"])
        self._parallax_cam_h = 0.0
        self._parallax_nadir = np.zeros(2, dtype=float)
        if self.carry_parallax_enabled:
            calib = rn_cfg.get("carry_parallax_calib")
            if calib is None:
                hpath = Path(str(rn_cfg.get("carry_parallax_homography", "real/config/homography.yaml")))
                if not hpath.is_absolute():
                    hpath = ROOT / hpath
                try:
                    calib = load_homography(str(hpath))
                except Exception:
                    calib = None
            if isinstance(calib, dict) and float(calib.get("camera_height_m", 0.0) or 0.0) > 0.0:
                self._parallax_cam_h = float(calib["camera_height_m"])
                self._parallax_nadir = np.asarray(calib["camera_nadir_xy"], dtype=float)[:2]
        raw_smooth_alpha = rn_cfg.get("target_smooth_alpha", 1.0)
        self.target_smooth_alpha = 1.0 if raw_smooth_alpha is None else float(raw_smooth_alpha)
        self.max_arm_target_delta = float(rn_cfg.get("max_arm_target_delta_rad", 0.0) or 0.0)
        # 팔 목표 1-틱 변화량 제한 방식. auto = 정책 run_config 의 control.joint_rate_limit (단일 계약)
        mode = str(rn_cfg.get("arm_rate_limit_mode", "auto") or "auto")
        if mode == "auto":
            mode = str(core.cfg.get("control", {}).get("joint_rate_limit", "per_joint"))
        if mode not in RATE_LIMIT_MODES:
            raise ValueError(f"runner.arm_rate_limit_mode must be auto|{'|'.join(RATE_LIMIT_MODES)}, got {mode!r}")
        self.arm_rate_limit_mode = mode
        self.grasp_roll_offset = float(rn_cfg.get("grasp_roll_offset_rad", 0.0) or 0.0)
        q_p = self.q_ready.copy()
        q_m = self.q_ready.copy()
        q_p[ROLL_INDEX] += 0.05
        q_m[ROLL_INDEX] -= 0.05
        yaw_plus = float(self.kin.fk(q_p)["gripper_yaw"])
        yaw_minus = float(self.kin.fk(q_m)["gripper_yaw"])
        dyaw = (yaw_plus - yaw_minus + math.pi / 2.0) % math.pi - math.pi / 2.0
        self._roll_to_yaw_sign = 1.0 if dyaw >= 0.0 else -1.0
        # 잡힘 관측 재매핑: 실물 그리퍼가 큐브에 막혀 q≈0.17 에서 멈추면(시뮬은 0.01~0.09 까지 조임)
        # 정책이 들기 단계로 넘어가지 못한다. 안정 정지 시 정책 관측의 q_grip 만 target 으로 바꾼다.
        self.grasp_obs_remap_enabled = bool(rn_cfg.get("grasp_obs_remap_enabled", False))
        band = rn_cfg.get("grasp_obs_band", [0.10, 0.30]) or [0.10, 0.30]
        self.grasp_obs_band = (float(band[0]), float(band[1]))
        self.grasp_obs_target = float(rn_cfg.get("grasp_obs_target", 0.02))
        self.grasp_obs_stall_s = float(rn_cfg.get("grasp_obs_stall_s", 0.15))
        # 잡힘 재매핑 중 정책 관측의 큐브-제어점 x,y 를 0(또는 고정 조 오프셋)으로
        self.grasp_obs_recenter_enabled = bool(rn_cfg.get("grasp_obs_recenter_enabled", False))
        # 가림 운반 중 닫힌 조가 큐브를 고정 조 쪽(site +Z 반대)으로 밀착시키는 물리 오프셋 [m] (예: -0.0055)
        self.grasp_jaw_contact_offset_m = float(rn_cfg.get("grasp_jaw_contact_offset_m", 0.0) or 0.0)
        # 잡힘 재매핑 중 wrist_roll 목표를 잡을 때 측정 roll ± window 로 제한. 0 이면 비활성.
        self.grasp_roll_window = float(rn_cfg.get("grasp_roll_window_rad", 0.0) or 0.0)
        # 잡은 채 운반 중 그리퍼 서보 과부하 방지: 측정값보다 이 이상 더 닫힌 명령은 내지 않는다.
        self.grasp_hold_squeeze = float(rn_cfg.get("grasp_hold_squeeze_rad", 0.08))
        # arm_io 가 한 관절이라도 한계 밖이면 명령 전체를 거부하므로 최종 raw 를 joints.yaml 한계-margin 으로 자른다.
        self.joint_limit_margin = float(rn_cfg.get("joint_limit_margin_rad", 0.002))
        self.raw_limits = self._load_raw_limits()
        self.ready_step_rad = float(rn_cfg.get("ready_step_rad", 0.15))
        self.ready_tol_rad = float(rn_cfg.get("ready_tol_rad", 0.05))
        self.start_ready_tol_rad = float(rn_cfg.get("start_ready_tol_rad", 0.08))
        self.max_jump = float(rn_cfg["max_target_jump_rad"])
        self.step_lim_arm = np.asarray(core.cfg["robot"]["max_joint_vel_rad_s"][:5], dtype=float) * core.dt
        self.reset()

    def reset(self) -> None:
        self.core.reset()
        self.q_trim = np.zeros(len(JOINT_NAMES), dtype=float)
        self.q_exp_prev = None
        self._ref_q: np.ndarray | None = None
        self._ref_engaged = np.zeros(5, dtype=bool)
        self._q_cmd_prev = None
        self._q_prev_meas = None
        self._last_a_dz = 0.0
        self._saw_fresh_det = False
        self.close_hold_t0 = None
        self.close_hold_arm_q = None
        self.close_last_g = None
        self.close_stall_acc = 0.0
        self.close_hold_done = False
        self.open_hold_t0: float | None = None
        self.open_hold_arm_q: np.ndarray | None = None
        self.open_hold_done = False
        self.release_latched = False
        self.release_latch_t0: float | None = None
        self.release_done_t: float | None = None
        self._was_grasped_for_open = False
        self.grasp_obs_last_g = None
        self.grasp_obs_stall_acc = 0.0
        self.grasp_obs_active = False
        self.grasp_roll_ref = None
        self._approach_guard_released = False
        self._prev_guard_z: float | None = None
        self._q_target_smooth_prev: np.ndarray | None = None
        self._blind_grasp_t_comp: float | None = None
        self._post_release_slew_until: float | None = None
        self._post_release_slew_prev: np.ndarray | None = None
        self._post_place_traj: MinJerkTrajectory | None = None
        self._post_place_active = False
        self._post_place_hold_acc = 0.0
        self._post_place_outside_streak = 0
        self._post_place_vis_lost_s = 0.0
        self._post_place_ready_eligible = False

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

    def _gp_z_raising_mask(self, q_meas: np.ndarray, shortfall: np.ndarray, eps: float = 1e-3) -> np.ndarray:
        """관절별: shortfall 방향으로 trim 이 늘면 제어점 z 가 올라가는가(FK 유한차분)."""
        z0 = float(self.kin.fk(q_meas)["grasp_point"][2])
        mask = np.zeros(5, dtype=bool)
        for idx in range(5):
            qd = np.asarray(q_meas, dtype=float).copy()
            qd[idx] += eps
            dz_dq = (float(self.kin.fk(qd)["grasp_point"][2]) - z0) / eps
            mask[idx] = abs(dz_dq) > 1e-4 and dz_dq * float(shortfall[idx]) > 0.0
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

        # 놓기 래치 중 조가 아직 완전히 벌어지기 전에는 부분 가림/조 간섭 비전 검출을 억제해 추정기 튐 방지
        thresh_q = self.open_hold_q if self.open_hold_q is not None else 0.40
        if (
            self.estimator_resight_guard
            and ((self.release_latched and self.release_done_t is None)
                 or (self.open_hold_t0 is not None and not self.open_hold_done))
            and float(q_meas[self.grip_idx]) < thresh_q
        ):
            cxy_eff, cyaw_eff = None, None

        was_grasped_now = bool(
            self.core.grip_closed_cmd and float(q_meas[self.grip_idx]) > float(self.core.grasp_detect)
        )
        g_now_top = float(q_meas[self.grip_idx])
        if was_grasped_now or self.grasp_obs_active:
            self._post_place_ready_eligible = False

        if (
            self.post_place_auto_ready
            and not self._post_place_active
            and self._post_place_ready_eligible
            and not self.release_latched
            and not self.core.grip_closed_cmd
            and g_now_top >= thresh_q
            and cxy is not None
        ):
            yaw_chk = float(cyaw) if cyaw is not None else (math.pi / 4.0)
            margin_chk = est_goal_margin(
                np.asarray(cxy, dtype=float),
                yaw_chk,
                self.core.goal_xyz[:2],
                self.core.cube_half,
                self.core.goal_half,
            )
            if margin_chk >= self.post_place_enter_margin:
                q_start = q_meas.copy()
                if self._q_cmd_prev is not None:
                    q_start[:5] = np.clip(self._q_cmd_prev, q_meas[:5] - 0.05, q_meas[:5] + 0.05)
                self._post_place_traj = build_ready_trajectory(
                    q_start,
                    self.q_ready,
                    self.kin,
                    self.core.mapper,
                    t0=float(t),
                    vel_rad_s=self.ready_traj_vel_rad_s,
                    clear_back_m=self.ready_clear_back_m,
                    clear_up_m=self.ready_clear_up_m,
                    clear_min_z_m=self.ready_clear_min_z_m,
                    max_vel=self.core.cfg.get("robot", {}).get("max_joint_vel_rad_s"),
                )
                self._post_place_active = True
                self._post_place_hold_acc = 0.0
                self._post_place_outside_streak = 0
                self._post_place_vis_lost_s = 0.0

        if self._post_place_active and self._post_place_traj is not None:
            q_traj, traj_done = self._post_place_traj.eval(float(t))
            if cxy is not None:
                self._post_place_vis_lost_s = 0.0
                yaw_chk = float(cyaw) if cyaw is not None else (math.pi / 4.0)
                margin_chk = est_goal_margin(
                    np.asarray(cxy, dtype=float),
                    yaw_chk,
                    self.core.goal_xyz[:2],
                    self.core.cube_half,
                    self.core.goal_half,
                )
                if margin_chk >= self.post_place_hold_margin and g_now_top >= thresh_q:
                    self._post_place_hold_acc += self.core.dt
                    self._post_place_outside_streak = 0
                else:
                    self._post_place_outside_streak += 1
            else:
                self._post_place_vis_lost_s += self.core.dt

            if self._post_place_outside_streak >= 2 or (not traj_done and self._post_place_vis_lost_s > 0.5):
                prev_tgt = q_traj[:5].copy()
                self._post_place_active = False
                self._post_place_traj = None
                self._post_place_ready_eligible = False
                self.core.last_target = None
                self._ref_q = q_meas[:5].copy()
                self.q_exp_prev = q_meas[:5].copy()
                self._q_target_smooth_prev = prev_tgt.copy()
                if self.post_release_slew_rad > 0.0:
                    self._post_release_slew_until = float(t) + self.post_release_slew_s
                    self._post_release_slew_prev = prev_tgt.copy()
            else:
                f_cur = self.kin.fk(q_meas)
                cube_xyz, yaw_est = self.core.estimator.update(
                    cxy, cyaw, False, gp, f_cur["gripper_yaw"], g_now_top
                )
                self.core.grip_closed_cmd = False
                self.core.steps += 1
                self.core.last_target = q_traj.copy()
                self.q_exp_prev = q_traj[:5].copy()
                self._q_prev_meas = q_meas[:5].copy()
                self._q_cmd_prev = q_traj[:5].copy()
                self._q_target_smooth_prev = q_traj[:5].copy()
                if self._ref_q is not None:
                    self._ref_q = q_traj[:5].copy()
                self.q_trim[:] = 0.0
                self._last_a_dz = 0.0
                ready_reached = bool(
                    traj_done
                    and float(np.max(np.abs(q_meas[:5] - self.q_ready[:5]))) <= self.ready_tol_rad
                    and g_now_top >= thresh_q
                )
                post_place_done = bool(
                    ready_reached and (self._post_place_hold_acc + 1e-9 >= self.post_place_hold_s)
                )
                info = {
                    "grasp_point": gp.copy(),
                    "gripper_yaw": float(f_cur["gripper_yaw"]),
                    "cube_est": cube_xyz,
                    "cube_yaw_est": float(yaw_est),
                    "grasped_est": False,
                    "ik_error": 0.0,
                }
                meta = {
                    "vision_frozen": False,
                    "hold_close": False,
                    "hold_open": False,
                    "release_latched": False,
                    "release_state": "auto_ready",
                    "policy_a_grip": -1.0,
                    "release_open_confirmed": True,
                    "q_trim": self.q_trim.copy(),
                    "carry_z_clamped": False,
                    "grasp_min_z_clamped": False,
                    "grasp_obs_remap": False,
                    "grasp_hold_clamp": False,
                    "grasp_obs_recenter": False,
                    "grasp_roll_clamp": False,
                    "approach_guard": False,
                    "approach_guard_ik_fail": False,
                    "approach_guard_ik_err": 0.0,
                    "post_place_active": True,
                    "post_place_done": post_place_done,
                    "post_place_hold_s": float(self._post_place_hold_acc),
                }
                return q_traj.copy(), q_traj.copy(), np.array([0.0, 0.0, 0.0, 0.0, -1.0], dtype=float), info, meta

        if was_grasped_now or self.grasp_obs_active:
            if not self.open_hold_done:
                self._was_grasped_for_open = True
        elif not self.release_latched and self.open_hold_t0 is None:
            self.open_hold_done = False

        inhand_height = bool(
            self.inhand_height_mode != "none"
            and cxy_eff is not None
            and was_grasped_now          # = PolicyCore 의 grasped 판정(같은 틱) → 추정기가 손 안 오프셋 경로를 탄다
            and not self.release_latched
            and float(gp[2]) > self.inhand_height_min_z
        )
        if inhand_height and self.inhand_height_mode == "hold":
            cxy_eff, cyaw_eff = None, None

        if (
            self.carry_parallax_enabled
            and cxy_eff is not None
            and (was_grasped_now or self.grasp_obs_active)
            and not self.release_latched
            and float(gp[2]) > self.carry_parallax_min_z
            and self._parallax_cam_h > 0.0
        ):
            h_true = float(gp[2]) - self._surface_z + self._cube_half
            cxy_eff = reproject_parallax(
                np.asarray(cxy_eff, dtype=float),
                self._parallax_nadir,
                self._parallax_cam_h,
                self.carry_parallax_from_h,
                h_true,
            )

        if inhand_height and self.inhand_height_mode == "comp":
            w = min(1.0, (float(gp[2]) - self.inhand_height_min_z) / (self.inhand_height_full_z - self.inhand_height_min_z))
            cxy_eff = np.asarray(cxy_eff, dtype=float) + w * self.inhand_height_comp_xy

        # 판단은 이전 틱의 닫힘 명령 + 실제 q_grip 기준. 재매핑은 정책 관측 obs[5] 에만 적용되고
        # FK·추정기·grasp 판정·IK·닫힘대기·trim·가드·반환/로그·recovery 는 모두 실제 q_meas 를 쓴다.
        remap = self._update_grasp_obs_remap(float(q_meas[self.grip_idx]))
        if self.release_latched:
            remap = False
            self.grasp_obs_active = False
            self.grasp_obs_last_g = None
            self.grasp_obs_stall_acc = 0.0
        if not remap:
            self.grasp_roll_ref = None
        elif self.grasp_roll_ref is None:   # 재매핑이 켜지는 틱의 측정 roll 을 기준으로 고정
            self.grasp_roll_ref = float(q_meas[ROLL_INDEX])

        rot_cached = None
        if abs(self.grasp_jaw_contact_offset_m) > 1e-9:
            grasped_now = bool(self.core.grip_closed_cmd and float(q_meas[self.grip_idx]) > float(self.core.grasp_detect))
            if not grasped_now:
                self._blind_grasp_t_comp = None
            elif cxy_eff is None:
                _, rot_cached = self.kin.site_pose(q_meas)
                z_xy = rot_cached[:2, 2]
                zn = float(np.linalg.norm(z_xy))
                if zn > 1e-6:
                    z_xy = z_xy / zn
                    t_xy = np.array([-z_xy[1], z_xy[0]], dtype=float)
                    if self.core.estimator._grasp_offset is None:
                        ref = self.core.estimator.xy if self.core.estimator.xy is not None else gp[:2]
                        off0 = np.asarray(ref, dtype=float) - gp[:2]
                        self._blind_grasp_t_comp = float(np.clip(float(np.dot(off0, t_xy)), -0.015, 0.015))
                        gyaw = float(self.kin.gripper_yaw_from_rot(rot_cached))
                        self.core.estimator._grasp_yaw_offset = float(
                            (self.core.estimator.yaw - gyaw + math.pi) % (2.0 * math.pi) - math.pi
                        )
                    if self._blind_grasp_t_comp is not None:
                        self.core.estimator._grasp_offset = (
                            self.grasp_jaw_contact_offset_m * z_xy + self._blind_grasp_t_comp * t_xy
                        ).copy()

        recenter = bool(remap and self.grasp_obs_recenter_enabled)
        recenter_xy = (0.0, 0.0)
        if recenter and abs(self.grasp_jaw_contact_offset_m) > 1e-9:
            if rot_cached is None:
                _, rot_cached = self.kin.site_pose(q_meas)
            z_xy = rot_cached[:2, 2]
            zn = float(np.linalg.norm(z_xy))
            if zn > 1e-6:
                recenter_xy = (
                    float(self.grasp_jaw_contact_offset_m * z_xy[0] / zn),
                    float(self.grasp_jaw_contact_offset_m * z_xy[1] / zn),
                )
        if remap or abs(self.grasp_roll_offset) > 1e-9:
            proxy = _ObsGripRemapModel(
                self.core.model,
                value=(self.grasp_obs_target if remap else None),
                recenter=recenter,
                roll_offset=self.grasp_roll_offset,
                roll_to_yaw_sign=self._roll_to_yaw_sign,
                recenter_xy=recenter_xy,
            )
            real_model, self.core.model = self.core.model, proxy
            try:
                q_target, action, info = self.core.step(q_meas, cxy_eff, cyaw_eff)
            finally:
                self.core.model = real_model
            info = {**info, "obs": proxy.obs_in}
        else:
            q_target, action, info = self.core.step(q_meas, cxy_eff, cyaw_eff)

        policy_a_grip = float(action[4])
        g_now = float(q_meas[self.grip_idx])
        d_goal_est = float(
            np.linalg.norm(np.asarray(info["cube_est"][:2], dtype=float) - np.asarray(self.core.goal_xyz[:2], dtype=float))
        )
        in_release_zone = (d_goal_est <= self.open_hold_goal_r) and (float(gp[2]) <= self.open_hold_max_z)

        if self.release_latch_enabled:
            if (
                not self.release_latched
                and self._was_grasped_for_open
                and in_release_zone
                and float(action[4]) <= self.release_open_thresh
            ):
                self.release_latched = True
                self.release_latch_t0 = float(t)
                self.release_done_t = None
            if self.release_latched:
                if g_now >= thresh_q:
                    if self.release_done_t is None:
                        self.release_done_t = float(t)
                # A timeout is not jaw-opening confirmation. Missing camera input
                # cannot justify a new close (and a new grasp estimate).
                # Use the fresh-input contract cxy, not cxy_eff: approach
                # freezing may intentionally suppress an otherwise fresh detection.
                if (self.release_done_t is not None
                        and (float(t) - self.release_done_t) + 1e-9 >= self.release_settle_s
                        and g_now >= thresh_q and cxy is not None):
                    self.release_latched = False
                    self.release_latch_t0 = None
                    self.release_done_t = None
                    self._was_grasped_for_open = False
                    self._post_place_ready_eligible = True
                if self.release_latched:
                    if action[4] > 0.0:
                        action = action.copy()
                        action[4] = -1.0
                    q_target = q_target.copy()
                    q_target[self.grip_idx] = float(self.core.mapper.g_open)
                    self.core.grip_closed_cmd = False
                    remap = False
                    recenter = False
                    self.close_hold_t0 = None
                    self.close_hold_arm_q = None
                    self.close_last_g = None
                    self.close_stall_acc = 0.0
                    self.close_hold_done = False
                    self.grasp_obs_active = False
                    self.grasp_obs_last_g = None
                    self.grasp_obs_stall_acc = 0.0

        q_target, guard_meta = self._apply_approach_guard(q_target, gp)

        carry_z_clamped = False
        if (
            self.carry_max_z > 0.0
            and (was_grasped_now or self.grasp_obs_active)
            and not self.release_latched
        ):
            tgt_gp = self.kin.fk(q_target)["grasp_point"]
            if float(tgt_gp[2]) > self.carry_max_z:
                want = np.array([tgt_gp[0], tgt_gp[1], self.carry_max_z], dtype=float)
                q_new, _, ik_ok = self.core.mapper.solve(q_target, want)
                if ik_ok and float(self.kin.fk(q_new)["grasp_point"][2]) < float(tgt_gp[2]):
                    q_target = q_target.copy()
                    q_target[:5] = q_new[:5]
                    carry_z_clamped = True
                    if self.commanded_base and self.core.last_target is not None:
                        self.core.last_target = self.core.last_target.copy()
                        self.core.last_target[:5] = q_target[:5]

        grasp_min_z_clamped = False
        if (
            self.grasp_min_z > 0.0
            and not (was_grasped_now or self.grasp_obs_active)
            and not self.core.grip_closed_cmd
            and not self.release_latched
        ):
            tgt_gp = self.kin.fk(q_target)["grasp_point"]
            if float(tgt_gp[2]) < self.grasp_min_z:
                want = np.array([tgt_gp[0], tgt_gp[1], self.grasp_min_z], dtype=float)
                q_new, _, ik_ok = self.core.mapper.solve(q_target, want)
                if ik_ok and float(self.kin.fk(q_new)["grasp_point"][2]) > float(tgt_gp[2]):
                    q_target = q_target.copy()
                    q_target[:5] = q_new[:5]
                    grasp_min_z_clamped = True
                    if self.commanded_base and self.core.last_target is not None:
                        self.core.last_target = self.core.last_target.copy()
                        self.core.last_target[:5] = q_target[:5]

        hold_close = False
        if self.close_hold_q is not None and not self.release_latched:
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
                if self.close_hold_t0 is None:
                    self.close_hold_t0 = float(t)
                    self.close_hold_arm_q = q_meas[:5].copy()
                    self.close_last_g = g_now
                    self.close_stall_acc = 0.0
                    self.close_hold_done = False
                else:
                    if abs(g_now - self.close_last_g) < self.close_stall_dq:
                        self.close_stall_acc += self.core.dt
                    else:
                        self.close_stall_acc = 0.0
                        self.close_last_g = g_now
                elapsed = float(t) - self.close_hold_t0
                if (g_now <= self.close_hold_q or elapsed >= self.close_hold_max_s
                        or (elapsed >= self.close_hold_min_s and self.close_stall_acc >= self.close_stall_s)):
                    self.close_hold_done = True
                if not self.close_hold_done:
                    q_target = q_target.copy()
                    q_target[:5] = self.close_hold_arm_q
                    hold_close = True

        hold_open = False
        if self.open_hold_q is not None and not hold_close and not self.open_hold_done:
            opening_cmd = (float(action[4]) <= self.release_open_thresh) or self.release_latched
            if not opening_cmd:
                if self.open_hold_t0 is not None and not self.release_latched:
                    self.open_hold_t0 = None
                    self.open_hold_arm_q = None
            elif self._was_grasped_for_open and (self.open_hold_t0 is not None or in_release_zone):
                if self.open_hold_t0 is None:
                    self.open_hold_t0 = float(t)
                    self.open_hold_arm_q = q_meas[:5].copy()
                elapsed_o = float(t) - self.open_hold_t0
                if g_now >= self.open_hold_q or elapsed_o + 1e-9 >= self.open_hold_max_s:
                    hold_prev = (
                        self.open_hold_arm_q.copy()
                        if self.open_hold_arm_q is not None
                        else q_meas[:5].copy()
                    )
                    self.open_hold_done = True
                    self.open_hold_t0 = None
                    self.open_hold_arm_q = None
                    if not self.release_latched:
                        self._was_grasped_for_open = False
                        if g_now >= thresh_q:
                            self._post_place_ready_eligible = True
                    if self.post_release_slew_rad > 0.0:
                        self._post_release_slew_until = float(t) + self.post_release_slew_s
                        self._post_release_slew_prev = hold_prev
                else:
                    q_target = q_target.copy()
                    q_target[:5] = self.open_hold_arm_q
                    q_target[self.grip_idx] = float(self.core.mapper.g_open)
                    self.core.grip_closed_cmd = False
                    self.grasp_obs_active = False
                    hold_open = True

        hold_arm = hold_close or hold_open
        if hold_arm and self.commanded_base and self.core.last_target is not None:
            # commanded 기준 = 대기(hold)가 덮어쓴 뒤의 팔 목표 (env 는 _apply_close_hold 뒤 policy_target 을 다음 기준으로 씀).
            # 이 동기화가 없으면 대기 중 정책 증분이 팔이 멈춘 동안 기준에 누적돼 해제 순간 목표가 튄다.
            # measured 계약에서는 last_target 을 기준으로 쓰지 않으므로 건드리지 않는다(비트 동일).
            self.core.last_target = self.core.last_target.copy()
            self.core.last_target[:5] = q_target[:5]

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

        if hold_arm:
            self._q_target_smooth_prev = q_target[:5].copy()
        elif (0.0 < self.target_smooth_alpha < 1.0) or (self.max_arm_target_delta > 0.0):
            prev = self._q_target_smooth_prev if self._q_target_smooth_prev is not None else q_meas[:5]
            q_sm = (
                self.target_smooth_alpha * q_target[:5] + (1.0 - self.target_smooth_alpha) * prev
                if (0.0 < self.target_smooth_alpha < 1.0)
                else q_target[:5].copy()
            )
            if self.max_arm_target_delta > 0.0:
                q_sm = prev + rate_limited_delta(q_sm - prev, self.max_arm_target_delta, self.arm_rate_limit_mode)
            if roll_lo is not None:
                q_sm[ROLL_INDEX] = float(np.clip(q_sm[ROLL_INDEX], roll_lo, roll_hi))
            q_target = q_target.copy()
            q_target[:5] = q_sm
            self._q_target_smooth_prev = q_sm.copy()
        else:
            self._q_target_smooth_prev = q_target[:5].copy()

        if (
            not hold_arm
            and self.post_release_slew_rad > 0.0
            and self._post_release_slew_until is not None
            and float(t) <= self._post_release_slew_until + 1e-9
            and self._post_release_slew_prev is not None
        ):
            q_sl = self._post_release_slew_prev + rate_limited_delta(
                q_target[:5] - self._post_release_slew_prev,
                self.post_release_slew_rad,
                self.arm_rate_limit_mode,
            )
            if roll_lo is not None:
                q_sl[ROLL_INDEX] = float(np.clip(q_sl[ROLL_INDEX], roll_lo, roll_hi))
            q_target = q_target.copy()
            q_target[:5] = q_sl
            self._post_release_slew_prev = q_sl.copy()
            self._q_target_smooth_prev = q_sl.copy()
            if self.commanded_base and self.core.last_target is not None:
                self.core.last_target = self.core.last_target.copy()
                self.core.last_target[:5] = q_sl

        eff_floor_z = self.floor_anti_windup_z_m
        if self.floor_anti_windup_goal_z_m is not None and bool(info.get("grasped_est", False)) and d_goal_est <= 0.04:
            eff_floor_z = self.floor_anti_windup_goal_z_m
        if self.grasp_min_z > 0.0 and not (was_grasped_now or self.grasp_obs_active) and not self.core.grip_closed_cmd:
            eff_floor_z = max(eff_floor_z, self.grasp_min_z)

        if self.trim_mode == "carry":
            if not hold_arm and self._q_cmd_prev is not None:
                carry = self._q_cmd_prev - q_meas[:5]
                self.q_trim[:5] = carry if float(np.max(np.abs(carry))) < self.trim_carry_bound else 0.0
        elif self.trim_mode == "ref_model":
            if self.trim_ki <= 0.0 or float(np.max(self.trim_max_vec)) <= 0.0:
                self.q_trim[:5] = 0.0
                self._ref_q = None
                self._ref_engaged[:] = False
            elif self._ref_q is None:
                self._ref_q = q_meas[:5].copy()
                self.q_trim[:5] = 0.0
                self._ref_engaged[:] = False
            elif hold_arm:
                # 닫힘/열림 대기 중에는 기존 처짐 보정 q_trim 을 유지하고 기준점만 현재 유지 목표로 고정
                self._ref_q = q_target[:5].copy()
            else:
                err = self._ref_q - q_meas[:5]
                floor_block = (
                    eff_floor_z > 0.0
                    and gp[2] <= eff_floor_z
                    and self._q_prev_meas is not None
                    and float(np.max(np.abs(q_meas[:5] - self._q_prev_meas))) < 1e-3
                    and self._last_a_dz < -0.1
                )
                lowers_z = (
                    self._gp_z_lowering_mask(q_meas, err)
                    if eff_floor_z > 0.0 and gp[2] <= eff_floor_z
                    else np.zeros(5, dtype=bool)
                )
                raises_z = (
                    self._gp_z_raising_mask(q_meas, err)
                    if self.carry_max_z > 0.0
                    and (was_grasped_now or self.grasp_obs_active)
                    and not self.release_latched
                    and float(gp[2]) >= self.carry_max_z
                    else np.zeros(5, dtype=bool)
                )
                for idx in range(5):
                    cap_i = float(self.trim_max_vec[idx])
                    if cap_i <= 0.0:
                        continue
                    if not self._ref_engaged[idx] and abs(err[idx]) > self.ref_trim_engage_rad:
                        self._ref_engaged[idx] = True
                    if self._ref_engaged[idx] and abs(err[idx]) > self.ref_trim_hold_rad:
                        eff = float(err[idx] - math.copysign(self.ref_trim_hold_rad, err[idx]))
                        is_rewind = eff * self.q_trim[idx] < 0.0
                        if (floor_block or lowers_z[idx] or raises_z[idx]) and not is_rewind:
                            continue
                        if idx == ROLL_INDEX and roll_at_edge != 0 and eff * roll_at_edge > 0.0:
                            continue
                        rate = self.trim_ki * (2.0 if is_rewind else 1.0)
                        dq = rate * eff * self.core.dt
                        if self.ref_trim_slew_rad > 0.0:
                            slew_lim = self.ref_trim_slew_rad * (self.ref_trim_rewind_slew_mult if is_rewind else 1.0)
                            dq = float(np.clip(dq, -slew_lim, slew_lim))
                        self.q_trim[idx] = float(np.clip(self.q_trim[idx] + dq, -cap_i, cap_i))
                self._ref_q = self._ref_q + rate_limited_delta(
                    q_target[:5] - self._ref_q, self.step_lim_arm, self.arm_rate_limit_mode
                )
        elif not hold_arm and self.trim_ki > 0.0 and float(np.max(self.trim_max_vec)) > 0.0 and self.q_exp_prev is not None:
            floor_block = (
                eff_floor_z > 0.0
                and gp[2] <= eff_floor_z
                and self._q_prev_meas is not None
                and float(np.max(np.abs(q_meas[:5] - self._q_prev_meas))) < 1e-3
                and self._last_a_dz < -0.1
            )
            shortfall = self.q_exp_prev - q_meas[:5]
            # 바닥 근처(gp_z <= eff_floor_z)에서는 정지 여부와 무관하게 z 를 낮추는 방향의 누적 차단
            lowers_z = (self._gp_z_lowering_mask(q_meas, shortfall)
                        if eff_floor_z > 0.0 and gp[2] <= eff_floor_z
                        else np.zeros(5, dtype=bool))
            raises_z = (
                self._gp_z_raising_mask(q_meas, shortfall)
                if self.carry_max_z > 0.0
                and (was_grasped_now or self.grasp_obs_active)
                and not self.release_latched
                and float(gp[2]) >= self.carry_max_z
                else np.zeros(5, dtype=bool)
            )
            for idx in range(5):
                cap_i = float(self.trim_max_vec[idx])
                if cap_i <= 0.0:
                    continue
                if abs(shortfall[idx]) > self.trim_dz:
                    is_rewind = shortfall[idx] * self.q_trim[idx] < 0.0
                    if (floor_block or lowers_z[idx] or raises_z[idx]) and not is_rewind:
                        continue
                    # roll 창 경계에 붙은 목표는 바깥 방향으로 trim 을 쌓지 않는다(와인드업 방지)
                    if idx == ROLL_INDEX and roll_at_edge != 0 and shortfall[idx] * roll_at_edge > 0.0:
                        continue
                    rate = self.trim_ki * (2.0 if is_rewind else 1.0)
                    self.q_trim[idx] = float(np.clip(self.q_trim[idx] + rate * shortfall[idx] * self.core.dt,
                                                     -cap_i, cap_i))

        if hold_arm:
            self.q_exp_prev = q_meas[:5].copy()
        else:
            self.q_exp_prev = q_meas[:5] + rate_limited_delta(q_target[:5] - q_meas[:5], self.step_lim_arm,
                                                              self.arm_rate_limit_mode)

        self._q_prev_meas = q_meas[:5].copy()
        self._last_a_dz = float(action[2])

        if roll_lo is not None:             # 목표 + trim 이 창 밖으로 나가지 않도록 trim 자체를 제한
            r_t = float(q_target[ROLL_INDEX])
            self.q_trim[ROLL_INDEX] = float(np.clip(self.q_trim[ROLL_INDEX], roll_lo - r_t, roll_hi - r_t))
        q_cmd = q_target.copy()
        q_cmd[:5] += self.q_trim[:5]
        self._q_cmd_prev = q_cmd[:5].copy()
        if hold_arm:                        # 닫힘/열림 대기가 팔 목표를 덮어썼으므로 가드는 무효
            guard_meta["approach_guard"] = False
        g_floor = float(q_meas[self.grip_idx]) + self.grip_off - self.grasp_hold_squeeze
        hold_clamp = bool(self.grasp_obs_active and float(q_cmd[self.grip_idx]) + self.grip_off < g_floor)
        release_state = "policy"
        if self.release_latched:
            if g_now < thresh_q:
                elapsed = float(t) - self.release_latch_t0
                release_state = "open_timeout" if elapsed >= self.open_hold_max_s else "opening"
            elif self.release_done_t is None or float(t) - self.release_done_t + 1e-9 < self.release_settle_s:
                release_state = "settling"
            else:
                release_state = "awaiting_vision"
        meta = {"vision_frozen": vision_frozen, "hold_close": hold_close,
                "hold_open": hold_open, "release_latched": self.release_latched,
                "release_state": release_state, "policy_a_grip": policy_a_grip,
                "release_open_confirmed": bool(self.release_done_t is not None and g_now >= thresh_q),
                "q_trim": self.q_trim.copy(), "carry_z_clamped": carry_z_clamped,
                "grasp_min_z_clamped": grasp_min_z_clamped,
                "post_place_active": False, "post_place_done": False,
                "post_place_hold_s": float(self._post_place_hold_acc),
                "grasp_obs_remap": bool(remap), "grasp_hold_clamp": hold_clamp,
                "grasp_obs_recenter": recenter, "grasp_roll_clamp": roll_lo is not None,
                "inhand_height": inhand_height, **guard_meta}
        return q_cmd, q_target, action, info, meta

    def _apply_approach_guard(self, q_target: np.ndarray, gp_meas: np.ndarray) -> tuple[np.ndarray, dict]:
        """그리퍼가 열린 채 큐브와 수평으로 떨어져 있으면 목표 제어점 z 를 approach_guard_z 이상으로 올린다.

        수평 거리 히스테리시스(approach_guard_xy / approach_guard_rearm_xy)와 z 슬루 제한
        (approach_guard_z_slew)으로 경계 플립 및 1-틱 급변을 방지한다.
        """
        gm = {"approach_guard": False, "approach_guard_ik_fail": False, "approach_guard_ik_err": 0.0}
        cube_xy = self.core.estimator.xy
        if (
            self.approach_guard_z <= 0.0
            or self.core.grip_closed_cmd
            or cube_xy is None
        ):
            self._approach_guard_released = False
            self._prev_guard_z = None
            return q_target, gm

        d_xy = float(np.linalg.norm(np.asarray(gp_meas[:2]) - np.asarray(cube_xy)))
        if not self._approach_guard_released and d_xy <= self.approach_guard_xy:
            self._approach_guard_released = True
        elif self._approach_guard_released and d_xy > self.approach_guard_rearm_xy:
            self._approach_guard_released = False

        tgt_gp = self.kin.fk(q_target)["grasp_point"]
        tgt_z = float(tgt_gp[2])

        if not self._approach_guard_released:
            if tgt_z >= self.approach_guard_z:
                self._prev_guard_z = tgt_z
                return q_target, gm
            want_z = self.approach_guard_z
            if self.approach_guard_z_slew > 0.0:
                z_ref = self._prev_guard_z if self._prev_guard_z is not None else float(gp_meas[2])
                want_z = min(self.approach_guard_z, max(tgt_z, z_ref + self.approach_guard_z_slew))
            want = np.array([tgt_gp[0], tgt_gp[1], want_z])
            # 계약 IK(core.mapper.solve): down = 기존 kin.solve 와 비트 동일, front_tilt = pitch·해 가족 유지
            q_new, err, ik_ok = self.core.mapper.solve(q_target, want)   # gripper 는 q_target 값 유지
            gm["approach_guard_ik_err"] = float(err)
            new_z = float(self.kin.fk(q_new)["grasp_point"][2])
            if not ik_ok or new_z <= tgt_z:
                gm["approach_guard_ik_fail"] = True
                self._prev_guard_z = tgt_z
                return q_target, gm
            q_out = np.asarray(q_target, dtype=float).copy()
            q_out[:5] = q_new[:5]
            gm["approach_guard"] = True
            self._prev_guard_z = new_z
            return q_out, gm

        if (
            self.approach_guard_z_slew > 0.0
            and self._prev_guard_z is not None
            and tgt_z < self._prev_guard_z - self.approach_guard_z_slew
        ):
            want_z = self._prev_guard_z - self.approach_guard_z_slew
            want = np.array([tgt_gp[0], tgt_gp[1], want_z])
            q_new, err, ik_ok = self.core.mapper.solve(q_target, want)
            gm["approach_guard_ik_err"] = float(err)
            new_z = float(self.kin.fk(q_new)["grasp_point"][2])
            if ik_ok and new_z < self._prev_guard_z:
                q_out = np.asarray(q_target, dtype=float).copy()
                q_out[:5] = q_new[:5]
                self._prev_guard_z = new_z
                return q_out, gm

        self._prev_guard_z = tgt_z
        return q_target, gm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "real/config/real.yaml"))
    ap.add_argument("--run", default=None)
    args, ros_args = ap.parse_known_args()
    rcfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    run = args.run or rcfg["runner"]["run"]
    run_dir = ROOT / "runs" / run
    cfg = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8"))
    rn = select_runner_cfg(rcfg["runner"], cfg)       # 정책 접근 방식(run_config)이 runner.by_approach 블록을 고른다
    model = load_policy(run_dir / f"policy_{rn['which']}.zip", cfg["training"]["algorithm"])
    c = cfg["control"]
    kin = ArmKinematics(DEFAULT_MODEL, iterations=c["ik_iterations"], damping=c["ik_damping"],
                        orientation_weight=c["ik_orientation_weight"])
    core = PolicyCore(cfg, kin, model)
    q_ready = runner_ready_pose(cfg, kin, rn)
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
            self.ready_traj = None
            self.t0 = 0.0
            self.log = None
            self.trial = 0
            self.last_recovery_state = "POLICY"
            self.create_timer(1.0 / rn["rate_hz"], self.tick)
            self.get_logger().info(
                f"policy {run}/policy_{rn['which']}.zip loaded, obs={cfg['observation']['variant']}, "
                f"gripper_offset={adapter.grip_off:+.3f}, trim_mode={adapter.trim_mode}, trim_ki={adapter.trim_ki:.2f}, "
                f"freeze_dist={adapter.freeze_dist:.3f}, close_hold_q={adapter.close_hold_q}, "
                f"roll_offset={adapter.grasp_roll_offset:+.3f}, recovery={runner.recovery_enabled}, "
                f"approach={core.mapper.ap['approach']}, guard_z={adapter.approach_guard_z:.3f}, "
                f"action_base={'commanded' if adapter.commanded_base else 'measured'}"
            )
            if adapter.trim_disabled_reason:
                self.get_logger().warn(adapter.trim_disabled_reason)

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
            now = time.monotonic()
            self.ready_t0 = now
            self.moving_ready = True
            self.ready_traj = build_ready_trajectory(
                self.q,
                q_ready,
                kin,
                core.mapper,
                t0=now,
                vel_rad_s=adapter.ready_traj_vel_rad_s,
                clear_back_m=adapter.ready_clear_back_m,
                clear_up_m=adapter.ready_clear_up_m,
                clear_min_z_m=adapter.ready_clear_min_z_m,
                max_vel=cfg["robot"]["max_joint_vel_rad_s"],
            )
            q_step, _ = self.ready_traj.eval(now)
            self.send(q_step, step_limit=runner.ready_step_rad)
            res.success = True
            res.message = f"s-curve trajectory to ready pose (T={self.ready_traj.total_duration:.2f}s, gripper open)"
            return res

        def srv_start(self, req, res):
            self.moving_ready = False
            self.ready_traj = None
            if self.q is None or time.monotonic() - self.q_time > rn["joint_timeout_s"]:
                res.success, res.message = False, "no fresh /real/joint_states"
                return res
            ready_err = float(np.max(np.abs(self.q[:5] - q_ready[:5])))
            if ready_err > runner.start_ready_tol_rad:
                res.success = False
                res.message = (
                    f"robot is not at ready pose (max_err={ready_err:.4f} > {runner.start_ready_tol_rad:.3f} rad): "
                    "call /pickplace/ready first"
                )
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
            self.ready_traj = None
            self.finish("stopped by service")
            res.success, res.message = True, "stopped"
            return res

        def finish(self, why: str, hold_q: np.ndarray | None = None) -> None:
            if self.running:
                self.running = False
                if hold_q is not None:
                    self.send(hold_q)
                elif self.q is not None:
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
                    self.ready_traj = None
                    self.get_logger().warn("ready ramp aborted: joint state timeout")
                    return
                if self.ready_traj is not None:
                    q_step, traj_done = self.ready_traj.eval(now)
                    timeout_s = max(12.0, self.ready_traj.total_duration + 3.0)
                else:
                    q_step, traj_done = q_ready, True
                    timeout_s = 8.0
                self.send(q_step, step_limit=runner.ready_step_rad)
                if ((traj_done and np.max(np.abs(self.q[:5] - q_ready[:5])) <= runner.ready_tol_rad
                        and abs(self.q[runner.grip_idx] - q_ready[runner.grip_idx]) <= 0.12)
                        or (now - self.ready_t0 >= timeout_s)):
                    self.moving_ready = False
                    self.ready_traj = None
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
                                   int(bool(meta.get("grasp_obs_recenter", False))),
                                   meta.get("policy_a_grip", float(action[4])),
                                   int(bool(meta.get("release_latched", False))),
                                   int(bool(meta.get("hold_open", False))),
                                   meta.get("release_state", "recovery"),
                                   int(bool(meta.get("release_open_confirmed", False)))])
            if meta.get("post_place_done", False):
                self.finish("place success & ready reached", hold_q=q_ready)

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
