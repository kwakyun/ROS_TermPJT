"""정책 Action → 관절 목표 변환과 관측 생성 — 시뮬레이션·실물 공용 코어.

PickPlaceEnv(시뮬레이션)와 real/policy_runner.py(실물)가 이 클래스를 똑같이 사용한다.
→ "정책 로딩 → 추론 → 로봇 명령" 경로가 시뮬레이션과 실물에서 같은 코드임을 보고서에서 근거로 쓸 수 있다.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .kinematics import APPROACHES, GRIPPER_INDEX, IK_JOINTS, ROLL_INDEX, SHOULDER_XY, ArmKinematics
from .observation import CubeEstimator, build_observation


def configure_kinematics(cfg: dict, kin: ArmKinematics) -> None:
    """설정의 제어점 오프셋(control.grasp_offset_local)을 kin 한 곳에 반영한다 (키 없으면 기본값 유지).
    FK 관측(grasp_point)·IK·실물 PolicyCore 가 모두 이 kin 을 쓰므로 값의 출처는 설정 하나다."""
    off = cfg["control"].get("grasp_offset_local")
    if off is not None:
        off = np.asarray(off, dtype=float).reshape(3)
        kin.grasp_offset = off.copy()


def approach_params(cfg: dict) -> dict:
    """접근 방식 설정(기본 = 기존 수직 접근). front_tilt 키는 구 docs/24(→ docs/27 §6) Phase 2 (W2 설계)."""
    c = cfg["control"]
    approach = str(c.get("approach", "down"))
    if approach not in APPROACHES:
        raise ValueError(f"control.approach must be one of {APPROACHES}, got {approach!r}")
    return {
        "approach": approach,
        "pitch_deg": float(c.get("front_pitch_deg", 30.0)),
        "pitch_table": [tuple(map(float, rp)) for rp in (c.get("front_pitch_table") or [])],
        "branch": int(c.get("front_branch", 1)),
        "phi_max_deg": float(c.get("front_phi_max_deg", 0.0)),
        "max_pitch_err_deg": float(c.get("front_max_pitch_err_deg", 3.0)),
    }


def pitch_at(ap: dict, xy) -> float:
    """pitch(r): r = 어깨 축에서의 수평 거리. 표가 없으면 front_pitch_deg 상수."""
    if not ap["pitch_table"]:
        return ap["pitch_deg"]
    t = np.asarray(ap["pitch_table"], dtype=float)
    r = float(np.hypot(xy[0] - SHOULDER_XY[0], xy[1] - SHOULDER_XY[1]))
    return float(np.interp(r, t[:, 0], t[:, 1]))


ACTION_BASES = ("measured", "commanded")


def action_base(cfg: dict, q_meas, prev_target) -> Optional[np.ndarray]:
    """행동 증분의 기준 관절값 (control.action_base, 기본 measured = 기존: None 반환 → 측정값 기준).
    commanded: 직전 명령 목표(팔 4관절+roll)를 기준으로 증분을 쌓는다 → 서보 불감대 안에서도 목표가 누적돼 빠져나온다.
    기준과 측정 차이가 control.action_base_bound_rad(기본 0.06) 를 넘으면 측정값으로 되돌린다(접촉으로 막힘·와인드업 방지).
    시뮬 env 와 실물 PolicyCore 가 이 함수 하나를 쓴다."""
    c = cfg["control"]
    mode = str(c.get("action_base", "measured"))
    if mode not in ACTION_BASES:
        raise ValueError(f"control.action_base must be one of {ACTION_BASES}, got {mode!r}")
    if mode == "measured" or prev_target is None:
        return None
    q = np.asarray(q_meas, dtype=float).copy()
    pt = np.asarray(prev_target, dtype=float)
    if np.max(np.abs(pt[:ROLL_INDEX + 1] - q[:ROLL_INDEX + 1])) < float(c.get("action_base_bound_rad", 0.06)):
        q[:ROLL_INDEX + 1] = pt[:ROLL_INDEX + 1]
    return q


def ready_pose(cfg: dict, kin: ArmKinematics) -> np.ndarray:
    """준비 자세(그리퍼 열림, 제어점이 시작 영역 위 약 8 cm). 시뮬레이션 reset·실물 /pickplace/ready 공용.
    front_tilt: 제어점 robot.ready_ctrl_point_xyz(없으면 ready_tcp_xyz), pitch robot.ready_pitch_deg, φ 0."""
    r = cfg["robot"]
    configure_kinematics(cfg, kin)
    ap = approach_params(cfg)
    if ap["approach"] == "front_tilt":
        xyz = np.asarray(r.get("ready_ctrl_point_xyz", r["ready_tcp_xyz"]), dtype=float)
        pitch = float(r.get("ready_pitch_deg", pitch_at(ap, xyz)))
        q, err = kin.solve_multi(xyz, pitch, 0.0, branch=ap["branch"], grip=float(r["gripper_open_rad"]))
        if err > 2e-3 or kin.last_pitch_err_deg > 1.0:
            raise RuntimeError(f"front ready pose IK error {err * 1000:.1f} mm / {kin.last_pitch_err_deg:.1f} deg")
        q[GRIPPER_INDEX] = float(r["gripper_open_rad"])
        return q
    q0 = np.array([0.0, 0.3, 0.0, 1.3, r["ready_wrist_roll_rad"], r["gripper_open_rad"]])
    q, err = kin.solve(q0, r["ready_tcp_xyz"])
    if err > 2e-3:
        raise RuntimeError(f"ready pose IK error {err * 1000:.1f} mm")
    return q


class ActionMapper:
    """Action(5) = [Δx, Δy, Δz, Δyaw, grip] ∈ [-1,1] → 6관절 목표.

    approach="down"(기본): 기존과 같다 — IK 는 수직 접근, Δyaw 는 wrist_roll 증분.
    approach="front_tilt": IK 가 pitch(r)·φ 로 자세(roll 포함)를 정한다. Δyaw 는 φ 증분으로 쓰되 |φ| ≤ front_phi_max_deg
        (기본 0 = Δyaw 무시; W2 1-3: roll 보정은 들어올림을 떨어뜨림). 관측·행동 차원은 그대로.
    """

    def __init__(self, cfg: dict, kin: ArmKinematics) -> None:
        c, r = cfg["control"], cfg["robot"]
        self.kin = kin
        configure_kinematics(cfg, kin)
        self.ap = approach_params(cfg)
        self.front = self.ap["approach"] == "front_tilt"
        self.scale = np.asarray(c["action_scale"], dtype=float)
        self.low = np.asarray(c["tcp_low"], dtype=float)
        self.high = np.asarray(c["tcp_high"], dtype=float)
        self.max_ik_err = float(c["max_accepted_ik_error_m"])
        self.g_open = float(r["gripper_open_rad"])
        self.g_closed = float(r["gripper_closed_rad"])

    def solve(self, q_seed, target) -> tuple[np.ndarray, float, bool]:
        """설정된 접근 방식으로 제어점 target 의 관절해. 반환 (q, 위치 오차, 수용 가능 여부). 복구 시연·도구용."""
        if not self.front:
            q, err = self.kin.solve(q_seed, target)
            return q, err, err <= self.max_ik_err
        ap = self.ap
        q, err = self.kin.solve(q_seed, target, "front_tilt", pitch_at(ap, target), 0.0, branch=ap["branch"])
        ok = (err <= self.max_ik_err and self.kin.last_pitch_err_deg <= ap["max_pitch_err_deg"]
              and self.kin.family_ok(q, target))
        return q, err, ok

    def __call__(self, action, q_meas, q_base=None) -> tuple[np.ndarray, float]:
        """q_base: 증분 기준(action_base). None 이면 측정값 q_meas (기존)."""
        a = np.clip(np.asarray(action, dtype=float).reshape(5), -1.0, 1.0)
        q_meas = np.asarray(q_meas, dtype=float) if q_base is None else np.asarray(q_base, dtype=float)
        if self.front:
            return self._front(a, q_meas)
        gp = self.kin.fk(q_meas)["grasp_point"]
        target = np.clip(gp + a[:3] * self.scale[:3], self.low, self.high)
        q_t, err = self.kin.solve(q_meas, target)
        if err > self.max_ik_err:                     # 도달 불가 요청 → 팔은 제자리
            q_t[:IK_JOINTS] = q_meas[:IK_JOINTS]
        lo, hi = self.kin.ranges[ROLL_INDEX]
        q_t[ROLL_INDEX] = np.clip(q_meas[ROLL_INDEX] + a[3] * self.scale[3], lo, hi)
        q_t[GRIPPER_INDEX] = self.g_closed if a[4] > 0 else self.g_open
        return q_t, err

    def _front(self, a: np.ndarray, q_meas: np.ndarray) -> tuple[np.ndarray, float]:
        ap = self.ap
        pos, rot = self.kin.site_pose(q_meas)
        gp = pos + rot @ self.kin.grasp_offset
        target = np.clip(gp + a[:3] * self.scale[:3], self.low, self.high)
        if ap["phi_max_deg"] > 0.0:
            phi = float(np.clip(self.kin.phi_of(rot, ap["branch"]) + np.degrees(a[3] * self.scale[3]),
                                -ap["phi_max_deg"], ap["phi_max_deg"]))
        else:
            phi = 0.0
        q_t, err = self.kin.solve(q_meas, target, "front_tilt", pitch_at(ap, target), phi, branch=ap["branch"])
        if (err > self.max_ik_err or self.kin.last_pitch_err_deg > ap["max_pitch_err_deg"]
                or not self.kin.family_ok(q_t, target)):
            q_t[:ROLL_INDEX + 1] = q_meas[:ROLL_INDEX + 1]   # 도달 불가·다른 해 가족 → 팔(roll 포함) 제자리
        q_t[GRIPPER_INDEX] = self.g_closed if a[4] > 0 else self.g_open
        return q_t, err


class PolicyCore:
    """실물 루프용: (관절 측정, 카메라 측정) → 관측 → 정책 → 관절 목표. ROS 비의존."""

    def __init__(self, cfg: dict, kin: ArmKinematics, model) -> None:
        self.cfg = cfg
        self.kin = kin
        self.model = model
        self.mapper = ActionMapper(cfg, kin)
        t = cfg["task"]
        self.rest_z = float(t["surface_z_m"]) + float(t["cube_half_size_m"])
        self.goal_xyz = np.array([*t["goal"]["center_xy"], self.rest_z])
        self.dt = 0.002 * int(cfg["control"]["frame_skip"])
        self.max_steps = int(round(float(t["time_limit_s"]) / self.dt))
        self.variant = cfg["observation"]["variant"]
        self.include_goal_margin = bool(cfg["observation"].get("include_goal_margin", False))
        self.cube_half = float(t["cube_half_size_m"])
        self.goal_half = float(t["goal"]["half_size_m"])
        self.grasp_detect = float(cfg["robot"]["grasp_detect_rad"])
        self.estimator = CubeEstimator(rest_z=self.rest_z)
        self.reset()

    def reset(self) -> None:
        self.estimator.reset()
        self.steps = 0
        self.grip_closed_cmd = False
        self.last_target = None

    def observe(self, q_meas, cube_xy: Optional[np.ndarray], cube_yaw: Optional[float]) -> np.ndarray:
        q = np.asarray(q_meas, dtype=float)
        f = self.kin.fk(q)
        grasped = self.grip_closed_cmd and q[GRIPPER_INDEX] > self.grasp_detect
        cube_xyz, yaw = self.estimator.update(cube_xy, cube_yaw, grasped, f["grasp_point"], f["gripper_yaw"], float(q[GRIPPER_INDEX]))
        self.last = {"grasp_point": f["grasp_point"], "gripper_yaw": f["gripper_yaw"],
                     "cube_est": cube_xyz, "cube_yaw_est": yaw, "grasped_est": grasped}
        return build_observation(
            variant=self.variant, joint_q=q, grasp_point=f["grasp_point"], gripper_yaw=f["gripper_yaw"],
            cube_xyz=cube_xyz, cube_yaw=yaw, goal_xyz=self.goal_xyz, grasped=grasped,
            gripper_cmd_closed=self.grip_closed_cmd, cube_visible=cube_xy is not None,
            time_fraction=1.0 - self.steps / self.max_steps,
            include_goal_margin=self.include_goal_margin,
            cube_half=self.cube_half, goal_half=self.goal_half)

    def step(self, q_meas, cube_xy, cube_yaw) -> tuple[np.ndarray, np.ndarray, dict]:
        obs = self.observe(q_meas, cube_xy, cube_yaw)
        action, _ = self.model.predict(obs, deterministic=True)
        q_target, ik_err = self.mapper(action, q_meas, action_base(self.cfg, q_meas, self.last_target))
        self.last_target = q_target.copy()
        self.grip_closed_cmd = bool(action[4] > 0)
        self.steps += 1
        return q_target, np.asarray(action), {"obs": obs, "ik_error": ik_err, **self.last}
