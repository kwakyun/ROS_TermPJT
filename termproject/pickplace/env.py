"""Advanced 단일 큐브 Pick-and-place Gymnasium 환경 (7조 텀프로젝트).

- 공통 시작 조건: Seed로 큐브 중심 X[0.270,0.330], Y[-0.060,0.060], yaw[-π,π] 균등 추출,
  빈 그리퍼 준비 자세, 로봇-큐브 비접촉 확인, 물리 시간 30초 상한.
- 공통 성공 조건: geometry.SuccessTracker (집기→들기→내려놓기→해제→밑면 전체 목표 안 2초 유지)
- Action(5): [Δx, Δy, Δz, Δyaw(손목 roll), 그리퍼(>0 닫기)] ∈ [-1,1]
  → 제어점 목표 → kinematics.ArmKinematics IK → 관절 목표 → 속도 제한(rate_limited_delta,
  control.joint_rate_limit: per_joint(기본) | uniform — 실물 policy_runner·Jetson arm_io 램프와 같은 계산)
- 관측: observation.build_observation (base / sym) — 실물과 같은 함수
- Domain Randomization: cfg.randomization.enabled
- 구 docs/24(→ docs/27 §6) Phase 2 (모든 키의 기본값 = 기존 동작):
  sim.scene                (장면 파일, models/ 기준. 기본 pickplace_scene.xml)
  control.approach         (down | front_tilt) + front_pitch_deg / front_pitch_table / front_branch / front_phi_max_deg
  control.grasp_offset_local, robot.ready_ctrl_point_xyz / ready_pitch_deg  (controller.py)
  sim.joint_deadband_rad   (서보 불감대 [rad], 스칼라 또는 6관절. tools.servo_models.ServoModelV2 snap = sim_faults.ServoModel 과 같은 계산. 기본 없음)
  randomization.joint_deadband_range  ([[lo×6], [hi×6]] 회차마다 관절별 균등 추출 — randomization.enabled 와 무관하게 키가 있으면 사용)
  control.close_hold       (닫는 동안 팔 정지 — 실물 policy_runner close_hold 와 같은 조건, W3 CloseHoldMixin 과 같은 계산)
- docs/26 단계 C (W10, 모든 키의 기본값 = 기존 동작 비트 동일):
  sim.servo_preset         (tools.servo_models 프리셋: ideal | real_fit | real_fit_pan0 | real_fit_pan_hi. 기본 없음 = 위 불감대 경로.
                            수치는 real/config/servo_fit.yaml 에서만 읽는다. joint_deadband_* 와 동시 사용 금지)
  sim.servo_dynamics       (기본 true. false 면 띠만, 전달 지연·1차 응답 끔 — sim_faults servo_dynamics 와 같은 뜻)
  sim.jetson_tick          (off(기본) | 50 | 100 | time_interp | dict → tools.sim_faults.JetsonModel 틱 경로, 보상기 off)
  randomization.servo_fit_scale          ([lo, hi] 회차마다 측정 관절 servo_fit 파라미터(띠·k·τ) 관절별 배율)
  randomization.servo_unmeasured_range   ([lo, hi] 미측정 관절(pan·wrist_flex) 반폭 = u × 기준 반폭, 기본 = 프리셋 감도 전체 범위)
  set_servo_strength(s)    (커리큘럼 강도 0..1: 서보 결함(띠·k·τ·지연)에 곱함, 다음 reset 부터. 기본 1. train curriculum.servo_ramp_frac)
"""
from __future__ import annotations

import copy
from collections import deque
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
import mujoco
import numpy as np
import yaml
from gymnasium import spaces

from .geometry import (StepFacts, SuccessTracker, bottom_corners, fold_quarter,
                       region_margin, wrap_pi, yaw_from_rot)
from .controller import ActionMapper, action_base, ready_pose
from .kinematics import GRIPPER_INDEX, JOINT_NAMES, ArmKinematics
from .observation import CubeEstimator, build_observation, make_space
from .reward import staged_reward

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "task.yaml"
DEFAULT_MODEL = ROOT / "models" / "pickplace_scene.xml"
CLOSE_HOLD_DEFAULTS = {"q_thr": 0.04, "max_s": 1.3, "stall_s": 0.25, "open_thresh": 0.0,
                       "min_s": 0.30, "stall_dq": 0.008}


def scene_path(cfg: dict) -> Path:
    """sim.scene (models/ 기준 파일명 또는 경로). 없으면 기존 장면."""
    sc = (cfg.get("sim") or {}).get("scene")
    if not sc:
        return DEFAULT_MODEL
    p = Path(sc)
    return p if p.is_absolute() else ROOT / "models" / p


def _vec6(val) -> np.ndarray:
    """None → 0(6), 스칼라 → (6,) 브로드캐스트, 길이 6 시퀀스 → ndarray(6). 그 외 ValueError."""
    if val is None:
        return np.zeros(6, dtype=float)
    if isinstance(val, bool):
        raise ValueError("expected None, scalar, or length-6 sequence, got bool")
    try:
        arr = np.asarray(val, dtype=float)
    except TypeError as exc:
        raise ValueError(f"expected None, scalar, or length-6 sequence, got {type(val).__name__}") from exc
    if arr.ndim == 0:
        return np.broadcast_to(arr, (6,)).copy()
    if arr.shape == (6,):
        return arr.copy()
    raise ValueError(f"expected None, scalar, or length-6 sequence, got shape {arr.shape}")


def deep_update(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


ARM_RATE_JOINTS = 4   # IK 가 함께 푸는 팔 관절 0..3 (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex)
RATE_LIMIT_MODES = ("per_joint", "uniform")


def rate_limited_delta(delta, step_lim, mode: str = "per_joint", n_arm: int = ARM_RATE_JOINTS) -> np.ndarray:
    """1 제어주기 관절 변화량에 속도 한계를 적용한다 (시뮬 env · 실물 policy_runner · Jetson 램프 공통 계산).

    per_joint : 관절마다 따로 clip (기존). 한 관절만 한계에 걸리면 관절 사이 비율이 깨져
                제어점 경로가 휘고, 측정 관절 기준 재계산과 맞물려 2스텝 주기 떨림을 만든다(구 docs/24(→ docs/27 §6) §2.5).
    uniform   : 앞 n_arm 관절은 max(|d_i|/lim_i) > 1 일 때 같은 비율로 축소(경로 방향 보존),
                나머지 관절(wrist_roll, gripper)은 관절별 clip.
    """
    d = np.asarray(delta, dtype=np.float64)
    lim = np.broadcast_to(np.asarray(step_lim, dtype=np.float64), d.shape)
    if mode == "per_joint":
        return np.clip(d, -lim, lim)
    if mode != "uniform":
        raise ValueError(f"unknown joint rate limit mode: {mode!r} (expected one of {RATE_LIMIT_MODES})")
    d = d.copy()
    la, da = lim[:n_arm], d[:n_arm]
    pos = la > 0.0
    s = float(np.max(np.abs(da[pos]) / la[pos])) if np.any(pos) else 0.0
    if s > 1.0:
        d[:n_arm] = da / s
    return np.clip(d, -lim, lim)


def load_config(*paths: str | Path) -> dict:
    """task.yaml 위에 실험 설정(exp_*.yaml)을 순서대로 덮어쓴다."""
    with open(DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for p in paths:
        if p:
            with open(p, encoding="utf-8") as f:
                cfg = deep_update(cfg, yaml.safe_load(f) or {})
    return cfg


class PickPlaceEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, config: Optional[dict] = None, config_paths: tuple = (),
                 render_mode: Optional[str] = None, render_size=(640, 480)) -> None:
        super().__init__()
        self.cfg = config if config is not None else load_config(*config_paths)
        t, r, c = self.cfg["task"], self.cfg["robot"], self.cfg["control"]
        self.render_mode = render_mode
        self.render_size = render_size
        self.model = mujoco.MjModel.from_xml_path(str(scene_path(self.cfg)))
        self.data = mujoco.MjData(self.model)
        self.kin = ArmKinematics(model=self.model, iterations=c["ik_iterations"],
                                 damping=c["ik_damping"],
                                 orientation_weight=c["ik_orientation_weight"])
        m = self.model
        name = lambda kind, n: mujoco.mj_name2id(m, kind, n)  # noqa: E731
        self.jq = self.kin.qadr
        self.act = np.array([name(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JOINT_NAMES])
        cube_joint = name(mujoco.mjtObj.mjOBJ_JOINT, "object_cube_free")
        self.cube_qadr = int(m.jnt_qposadr[cube_joint])
        self.cube_dadr = int(m.jnt_dofadr[cube_joint])
        self.cube_body = name(mujoco.mjtObj.mjOBJ_BODY, "object_cube")
        self.cube_geom = name(mujoco.mjtObj.mjOBJ_GEOM, "object_cube_geom")
        self.floor_geom = name(mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.cam_top = name(mujoco.mjtObj.mjOBJ_CAMERA, "top_view")
        # 손가락 충돌 geom: 고정 손가락(wrist_roll_follower 메시), 움직이는 손가락(moving_jaw 메시)
        mesh_of = lambda g: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[g])  # noqa: E731
                             if m.geom_dataid[g] >= 0 else "")
        coll = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
        gname = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""  # noqa: E731
        # 고정 손가락: 원본 메시 + 실형상 장면(pickplace_scene_bracket.xml)의 fixed_* 박스
        self.fixed_jaw = {g for g in coll if mesh_of(g) == "wrist_roll_follower_so101_v1"
                          or gname(g).startswith("fixed_")}
        self.moving_jaw = {g for g in coll if mesh_of(g) == "moving_jaw_so101_v1"}
        robot_root = name(mujoco.mjtObj.mjOBJ_BODY, "base")
        self.robot_geoms = {g for g in coll if self._is_descendant(m.geom_bodyid[g], robot_root)}
        if not self.fixed_jaw or not self.moving_jaw:
            raise RuntimeError("finger collision geoms not found")
        sim = self.cfg.get("sim", {})
        m.opt.noslip_iterations = int(sim.get("noslip_iterations", 0))
        if "cube_solref" in sim:
            m.geom_solref[self.cube_geom] = sim["cube_solref"]
        if "gripper_forcerange_nm" in sim:
            fr = float(sim["gripper_forcerange_nm"])
            m.actuator_forcerange[self.act[GRIPPER_INDEX]] = [-fr, fr]
        self._nominal = {
            "cube_friction": m.geom_friction[self.cube_geom].copy(),
            "cube_mass": float(m.body_mass[self.cube_body]),
            "kp": m.actuator_gainprm[self.act, 0].copy(),
            "biasprm": m.actuator_biasprm[self.act, :3].copy(),
        }
        # 상수
        self.dt = m.opt.timestep * c["frame_skip"]
        self.metadata["render_fps"] = int(round(1.0 / self.dt))
        self.max_steps = int(round(t["time_limit_s"] / self.dt))
        self.surface_z = float(t["surface_z_m"])
        self.half = float(t["cube_half_size_m"])
        self.rest_z = self.surface_z + self.half
        self.goal_xy = np.array(t["goal"]["center_xy"], dtype=float)
        self.goal_half = float(t["goal"]["half_size_m"])
        self.goal_xyz = np.array([*self.goal_xy, self.rest_z])
        self.act_scale = np.array(c["action_scale"], dtype=float)
        self.tcp_low = np.array(c["tcp_low"], dtype=float)
        self.tcp_high = np.array(c["tcp_high"], dtype=float)
        self.vmax_nominal = np.array(r["max_joint_vel_rad_s"], dtype=float)
        self.rate_limit_mode = str(c.get("joint_rate_limit", "per_joint"))
        if self.rate_limit_mode not in RATE_LIMIT_MODES:
            raise ValueError(f"control.joint_rate_limit must be one of {RATE_LIMIT_MODES}, got {self.rate_limit_mode!r}")
        ch = c.get("close_hold", False)
        self.close_hold_cfg = (dict(CLOSE_HOLD_DEFAULTS, **(ch if isinstance(ch, dict) else {}))
                               if ch else None)
        db = sim.get("joint_deadband_rad")
        self.deadband_fixed = None if db is None else np.broadcast_to(np.asarray(db, float), (len(JOINT_NAMES),)).copy()
        dbr = (self.cfg.get("randomization") or {}).get("joint_deadband_range")
        self.deadband_range = None if dbr is None else np.asarray(dbr, float).reshape(2, len(JOINT_NAMES))
        self.deadband = None
        cor = (self.cfg.get("randomization") or {}).get("joint_ctrl_offset_range")
        self.ctrl_offset_range = None if cor is None else np.asarray(cor, float).reshape(2, len(JOINT_NAMES))
        self.ctrl_offset = None
        self._init_servo_model(sim)
        self.obs_variant = self.cfg["observation"]["variant"]
        self.include_goal_margin = bool(self.cfg["observation"].get("include_goal_margin", False))
        self.rew_variant = self.cfg["reward"]["variant"]
        self.observation_space = make_space(self.obs_variant, self.include_goal_margin)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)
        self.mapper = ActionMapper(self.cfg, self.kin)
        self.tracker = SuccessTracker(dt=self.dt, hold_time=t["hold_time_s"],
                                      lift_clearance=t["lift_clearance_m"])
        self.estimator = CubeEstimator(rest_z=self.rest_z)
        self.curriculum_scale = 1.0
        self._renderer = None
        self._ready_q = None

    # ================================================================ 실물형 서보 (docs/26 C1)
    def _init_servo_model(self, sim: dict) -> None:
        """sim.servo_preset / sim.jetson_tick / randomization.servo_* (기본 없음 → 아무것도 바꾸지 않음)."""
        self.servo_strength = 1.0
        self.servo_model = None
        self.servo_preset = sim.get("servo_preset")
        self._jet = self._make_jetson(sim.get("jetson_tick", "off"))
        rnd = self.cfg.get("randomization") or {}
        self.servo_fit_scale = rnd.get("servo_fit_scale")
        if not self.servo_preset:
            if self.servo_fit_scale is not None or rnd.get("servo_unmeasured_range") is not None:
                raise ValueError("randomization.servo_fit_scale/servo_unmeasured_range need sim.servo_preset")
            return
        if self.deadband_fixed is not None or self.deadband_range is not None:
            raise ValueError("sim.servo_preset and sim.joint_deadband_rad / randomization.joint_deadband_range "
                             "are exclusive (single servo owner)")
        # 의존 방향: pickplace → tools.servo_models (servo_models 는 pickplace 를 import 하지 않음, 지연 import)
        from tools import servo_models as sm
        n = len(JOINT_NAMES)
        self._servo_call_hz = float(self._jet.control_hz) if self._jet is not None else 1.0 / self.dt
        self._servo_dynamics = bool(sim.get("servo_dynamics", True))
        self._servo_joint_delays = bool(sim.get("servo_joint_delays", True))
        self._sm = sm
        if self.servo_preset == "ideal":
            self._servo_base = None
        else:
            p = sm.preset_params(str(self.servo_preset), n=n)
            fit = sm.load_servo_fit()
            if list(fit["joints"]) != list(JOINT_NAMES):
                raise ValueError(f"servo_fit joints {fit['joints']} != env joints {list(JOINT_NAMES)}")
            unmeas = np.array([(not m) and name != "gripper" for m, name in zip(fit["measured"], fit["joints"])])
            # 미측정 관절 단위 반폭(= 기준 관절 반폭): 감도 최대 프리셋의 띠 / 그 배율 (수치 복사 없이 servo_models 규칙으로)
            top = max(sm.PRESET_UNMEASURED_SCALE, key=sm.PRESET_UNMEASURED_SCALE.get)
            top_s = float(sm.PRESET_UNMEASURED_SCALE[top])
            pt = sm.preset_params(top, n=n)
            unit_w = (0.5 * (np.asarray(pt["band_hi_rad"]) - np.asarray(pt["band_lo_rad"])) / top_s
                      if top_s > 0 else np.zeros(n))
            sc = sorted(float(v) for v in sm.PRESET_UNMEASURED_SCALE.values())
            self._servo_base = {
                "lo": np.asarray(p["band_lo_rad"], float), "hi": np.asarray(p["band_hi_rad"], float),
                "k": np.asarray(p["grav_k_rad_per_nm"], float), "tau": np.asarray(p["resp_tau_s"], float),
                "lag_s": float(p["lag_s"]), "lag_s_by_joint": np.asarray(p["lag_s_by_joint"], float),
                "unmeas": unmeas, "unit_w": unit_w,
                "shared_k": float(fit["models"][fit["adopted"]].get("shared_k_rad_per_nm", 0.0)),
                "unmeas_range": np.asarray(rnd.get("servo_unmeasured_range", [sc[0], sc[-1]]), float).reshape(2),
            }
        jnt = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, nm) for nm in JOINT_NAMES]
        self._servo_dof = np.asarray(self.model.jnt_dofadr[jnt], int)

    def _make_jetson(self, spec):
        """sim.jetson_tick → tools.sim_faults.JetsonModel (W8 소유, 재사용). off/None/False → None (PC 주기 경로)."""
        if spec in (None, False, "off", 0):
            return None
        if isinstance(spec, dict):
            js = dict(spec)
        elif spec == "time_interp":
            js = {"tick_sync": "time_interp"}
        elif str(spec) in ("50", "100"):
            js = {"control_hz": float(spec), "tick_sync": "off"}
        else:
            raise ValueError(f"sim.jetson_tick must be off|50|100|time_interp|dict, got {spec!r}")
        from tools.sim_faults import JetsonModel   # 지연 import (sim_faults 는 pickplace.env 를 import 한다)
        return JetsonModel(js)

    def set_servo_strength(self, s: float) -> None:
        """서보 결함 커리큘럼 강도 0..1 (다음 reset 에서 반영)."""
        self.servo_strength = float(np.clip(s, 0.0, 1.0))

    def _sample_servo_model(self):
        """회차마다 ServoModelV2 생성: 프리셋 → (DR 배율) → (커리큘럼 강도). 강도 0 = ideal 과 같은 계산."""
        sm, n = self._sm, len(JOINT_NAMES)
        b = self._servo_base
        if b is None:                       # ideal
            return sm.ServoModelV2(name="ideal")
        lo, hi, k, tau = b["lo"].copy(), b["hi"].copy(), b["k"].copy(), b["tau"].copy()
        if self.servo_fit_scale is not None:
            f = self.np_random.uniform(*self.servo_fit_scale, size=n)
            m = ~b["unmeas"]
            lo[m] *= f[m]; hi[m] *= f[m]; k[m] *= f[m]; tau[m] *= f[m]
        if self.servo_fit_scale is not None or "servo_unmeasured_range" in (self.cfg.get("randomization") or {}):
            u = self.np_random.uniform(*b["unmeas_range"], size=n)
            um = b["unmeas"]
            lo[um], hi[um] = -u[um] * b["unit_w"][um], u[um] * b["unit_w"][um]
            k[um] = np.where(u[um] > 0.0, b["shared_k"], 0.0)
        s = self.servo_strength
        lag = int(round(s * b["lag_s"] * self._servo_call_hz)) if self._servo_dynamics else 0
        delays = ([int(round(s * v * self._servo_call_hz)) for v in b["lag_s_by_joint"]]
                  if self._servo_dynamics and self._servo_joint_delays else None)
        tau = s * tau if self._servo_dynamics else np.zeros(n)
        return sm.ServoModelV2(mode="play", band_lo_rad=(s * lo).tolist(), band_hi_rad=(s * hi).tolist(),
                               grav_k_rad_per_nm=(s * k).tolist(), lag_steps=lag, resp_tau_s=tau.tolist(),
                               lag_steps_by_joint=delays,
                               call_dt_s=1.0 / self._servo_call_hz, name=str(self.servo_preset))

    def _gravity_torque(self) -> np.ndarray:
        """관절 중력 일반화력 τg [N·m] = −qfrc_bias (env MuJoCo 데이터, servo_models.GravityModel 과 같은 부호).
        qfrc_bias 에는 코리올리 항도 들어 있으나 서보 속도에서 무시할 만하다(정지 가정)."""
        return -self.data.qfrc_bias[self._servo_dof].copy()

    def _servo_ctrl_from(self, cmd: np.ndarray, step_lim: np.ndarray) -> np.ndarray:
        """τg 는 처짐 계수 k ≠ 0 인 모델(M2 계열)에서만 계산한다 (채택 M1 은 k = 0)."""
        sv = self.servo_model
        need = sv.mode == "play" and np.any(np.asarray(sv.grav_k_rad_per_nm, float) != 0.0)
        return sv.apply(cmd, step_lim=step_lim, tau_g=self._gravity_torque() if need else None)

    def _tick_physics(self, vmax: np.ndarray) -> None:
        """PC 1 주기를 Jetson 틱(control_hz)·측정 갱신(publish_hz) 경계로 나눠 진행.
        tools/sim_faults.RealisticSimRobot._jetson_physics 와 같은 순서·계산 (W8 이 이 seam 으로 위임 가능).
        서보는 self.servo_model (없으면 이상 서보 = 보상기 출력 그대로)."""
        J = self._jet
        ts = float(self.model.opt.timestep)
        tick_n = max(1, int(round(1.0 / (J.control_hz * ts))))
        pub_n = max(1, int(round(1.0 / (J.publish_hz * ts))))
        lim = vmax * (tick_n * ts)
        servo_lim = lim
        if J.servo_speed == "write_speed":          # 서보 내부 속도 제한 (sim_faults 와 같은 규칙, 그리퍼 제외)
            servo_lim = lim.copy()
            servo_lim[:GRIPPER_INDEX] = J.write_speed_rad_s * (tick_n * ts)
        n = int(self.cfg["control"]["frame_skip"])
        interp = J.tick_sync == "time_interp"
        if interp:
            hw = J.hw
            grp = tuple(range(ARM_RATE_JOINTS)) if self.rate_limit_mode == "uniform" else ()
            vel = [float(v) for v in vmax]
            J.seg = hw.tick_sync_begin(J.seg, list(self.cmd), list(self.policy_target), J.phys * ts,
                                       J.tick_sync_period_s, vel, self.rate_limit_mode, grp)
        done = 0
        while done < n:
            c = J.phys
            if c % pub_n == 0:
                J.meas = self.joint_q().copy()
                J.fresh = True
            if c % tick_n == 0:
                if interp:
                    q, _, J.seg = hw.tick_sync_step(J.seg, c * ts, vel, self.rate_limit_mode, grp,
                                                    lead_s=J.tick_sync_lead_ticks / J.control_hz)
                    self.cmd = np.asarray(q, dtype=float)
                else:
                    self.cmd = self.cmd + rate_limited_delta(self.policy_target - self.cmd, lim, self.rate_limit_mode)
                w = J.tick(self.cmd)
                ctrl = w if self.servo_model is None else self._servo_ctrl_from(w, servo_lim)
                self.data.ctrl[self.act] = ctrl if self.ctrl_offset is None else (ctrl + self.ctrl_offset)
            chunk = min(tick_n - c % tick_n, pub_n - c % pub_n, n - done)
            mujoco.mj_step(self.model, self.data, nstep=chunk)
            done += chunk
            J.phys += chunk

    @staticmethod
    def _is_descendant_static(m, body, root):
        while body > 0:
            if body == root:
                return True
            body = m.body_parentid[body]
        return body == root

    def _is_descendant(self, body, root):
        return self._is_descendant_static(self.model, body, root)

    # ================================================================ 시작 조건
    def set_curriculum(self, scale: float) -> None:
        self.curriculum_scale = float(np.clip(scale, 0.0, 1.0))

    def _sample_start(self) -> tuple[np.ndarray, float]:
        sp = self.cfg["task"]["spawn"]
        s = self.curriculum_scale
        def rng(lo_hi):
            lo, hi = lo_hi
            mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo) * s
            return self.np_random.uniform(mid - half, mid + half)
        xy = np.array([rng(sp["x"]), rng(sp["y"])])
        yaw = float(rng(sp["yaw"]))
        diag_p = float((self.cfg.get("randomization") or {}).get("spawn_diag_yaw_prob", 0.0) or 0.0)
        if diag_p > 0.0 and self.np_random.random() < diag_p:
            yaw = wrap_pi(
                int(self.np_random.integers(0, 4)) * (np.pi / 2.0)
                + np.pi / 4.0
                + float(self.np_random.uniform(-np.pi / 12.0, np.pi / 12.0))
            )
        return xy, yaw

    def _ready_pose(self) -> np.ndarray:
        if self._ready_q is None:
            self._ready_q = ready_pose(self.cfg, self.kin)
        return self._ready_q.copy()

    def _apply_randomization(self) -> None:
        m, nom, dr = self.model, self._nominal, self.cfg.get("randomization") or {}
        m.geom_friction[self.cube_geom] = nom["cube_friction"]
        m.body_mass[self.cube_body] = nom["cube_mass"]
        m.actuator_gainprm[self.act, 0] = nom["kp"]
        m.actuator_biasprm[self.act, :3] = nom["biasprm"]
        self.vmax = self.vmax_nominal.copy()
        occ_cfg = self.cfg["observation"].get("occlusion_radius_m", 0.0)
        occ_val = float(self.np_random.choice(occ_cfg)) if isinstance(occ_cfg, (list, tuple)) else float(occ_cfg)
        jb = _vec6(dr.get("joint_obs_bias_rad"))
        boost_rng = dr.get("gripper_open_boost_range")
        self._dr = {
            "bias_xy": np.zeros(2), "bias_yaw": 0.0, "delay": 0,
            "noise_xy": 0.0, "noise_yaw": 0.0, "dropout": 0.0,
            "occlusion": occ_val,
            "joint_obs_bias": self.np_random.uniform(-jb, jb) if np.any(jb > 0.0) else np.zeros(6, dtype=float),
            "joint_obs_noise": _vec6(dr.get("joint_obs_noise_rad")),
            "grip_open_boost": (float(self.np_random.uniform(float(boost_rng[0]), float(boost_rng[1])))
                                if boost_rng is not None else 0.0),
        }
        if not dr.get("enabled", False):
            return
        u = lambda ab: self.np_random.uniform(*ab)  # noqa: E731
        m.geom_friction[self.cube_geom, 0] = nom["cube_friction"][0] * u(dr["cube_friction_scale"])
        m.body_mass[self.cube_body] = nom["cube_mass"] * u(dr["cube_mass_scale"])
        kp_scale = u(dr["actuator_kp_scale"])
        m.actuator_gainprm[self.act, 0] = nom["kp"] * kp_scale
        m.actuator_biasprm[self.act, 1] = nom["biasprm"][:, 1] * kp_scale
        self.vmax = self.vmax_nominal * u(dr["joint_vel_scale"])
        b = dr["obs_pos_bias_m"]
        lo, hi = dr["obs_delay_steps"]
        self._dr.update({
            "bias_xy": self.np_random.uniform(-b, b, size=2),
            "bias_yaw": u([-dr["obs_yaw_bias_rad"], dr["obs_yaw_bias_rad"]]),
            "delay": int(self.np_random.integers(lo, hi + 1)),
            "noise_xy": dr["obs_pos_noise_m"], "noise_yaw": dr["obs_yaw_noise_rad"],
            "dropout": dr["obs_dropout_prob"], "occlusion": dr["occlusion_radius_m"],
        })

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        options = options or {}
        self._apply_randomization()
        q_ready = self._ready_pose()
        if self._dr["grip_open_boost"] != 0.0:
            q_ready = q_ready.copy()
            q_ready[GRIPPER_INDEX] = float(np.clip(
                q_ready[GRIPPER_INDEX] + self._dr["grip_open_boost"],
                self.kin.ranges[GRIPPER_INDEX, 0], self.kin.ranges[GRIPPER_INDEX, 1],
            ))
        for _ in range(50):
            if "cube_xy" in options:
                xy, yaw = np.asarray(options["cube_xy"], float), float(options.get("cube_yaw", 0.0))
            else:
                xy, yaw = self._sample_start()
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[self.jq] = q_ready
            self.data.ctrl[self.act] = q_ready
            half = 0.5 * yaw
            self.data.qpos[self.cube_qadr:self.cube_qadr + 7] = (
                xy[0], xy[1], self.rest_z + 0.0003, np.cos(half), 0, 0, np.sin(half))
            mujoco.mj_forward(self.model, self.data)
            if not self._robot_touches_cube():
                break
        else:
            raise RuntimeError("could not create a contact-free start")
        # 큐브를 작업면에 안착시키는 짧은 정착(로봇 정지 상태, 시간은 0으로 되돌림)
        for _ in range(20):
            mujoco.mj_step(self.model, self.data)
        self.data.time = 0.0
        self.start = {"cube_xy": xy.copy(), "cube_yaw": wrap_pi(yaw)}
        if self.deadband_range is not None:
            self.deadband = self.np_random.uniform(self.deadband_range[0], self.deadband_range[1])
        else:
            self.deadband = self.deadband_fixed
        if self.ctrl_offset_range is not None:
            s = float(self.curriculum_scale)
            self.ctrl_offset = self.np_random.uniform(self.ctrl_offset_range[0] * s, self.ctrl_offset_range[1] * s)
        else:
            self.ctrl_offset = None
        if self.servo_preset:
            self.servo_model = self._sample_servo_model()
        elif self.deadband is not None:
            # 기존 대칭 불감대 키 → ServoModelV2 snap (같은 계산, 비트 동일: tests/test_env_servo S1, test_servo_model S1)
            from tools.servo_models import ServoModelV2
            self.servo_model = ServoModelV2(mode="snap", deadband_rad=self.deadband.tolist())
        if self.servo_model is not None:
            self.servo_model.reset(q_ready)
        if self._jet is not None:
            self._jet.reset(self.joint_q())
        self.cmd = q_ready.copy()            # arm_io 램프 상태(실제로 서보에 보내는 목표)
        self.policy_target = q_ready.copy()  # 정책이 요청한 목표
        self.grip_closed_cmd = False
        self._close_onset = False
        self.steps = 0
        self.tracker.reset()
        self.estimator.reset()
        self._meas_queue = deque(maxlen=8)
        self._prev_cube_xy = self.cube_pos()[:2].copy()
        self._last_action = np.zeros(5)
        self._close_hold_state = dict(t0=None, arm=None, last_g=None, stall=0.0, done=False)
        self.close_hold_steps = 0
        self._finger_touch_started = False
        self._hover_s = 0.0
        self._prev_gp = self.kin.fk(q_ready)["grasp_point"].copy()
        obs = self._observe()
        return obs, self._info(False, False, "running")

    # ================================================================ 상태 질의
    def joint_q(self) -> np.ndarray:
        return self.data.qpos[self.jq].copy()

    def cube_pos(self) -> np.ndarray:
        return self.data.xpos[self.cube_body].copy()

    def cube_rot(self) -> np.ndarray:
        return self.data.xmat[self.cube_body].reshape(3, 3).copy()

    def cube_yaw(self) -> float:
        return yaw_from_rot(self.cube_rot())

    def _contacts(self) -> dict:
        fixed = moving = floor = robot = False
        for con in self.data.contact[: self.data.ncon]:
            g1, g2 = int(con.geom1), int(con.geom2)
            if self.cube_geom not in (g1, g2):
                continue
            other = g2 if g1 == self.cube_geom else g1
            fixed |= other in self.fixed_jaw
            moving |= other in self.moving_jaw
            floor |= other == self.floor_geom
            robot |= other in self.robot_geoms
        return {"fixed": fixed, "moving": moving, "floor": floor, "robot": robot}

    def _robot_touches_cube(self) -> bool:
        return self._contacts()["robot"]

    def _grasp_flag_from_joint(self) -> bool:
        """실물과 같은 방식의 '잡힘' 추정: 닫힘 명령인데 그리퍼가 다 닫히지 못함."""
        return self.grip_closed_cmd and self.joint_q()[GRIPPER_INDEX] > self.cfg["robot"]["grasp_detect_rad"]

    # ================================================================ 관측
    def _camera_measurement(self, grasp_point: np.ndarray):
        """시뮬레이션 카메라 측정: 참값 + (DR) 편향·잡음·지연·검출 실패·가림."""
        dr = self._dr
        xy = self.cube_pos()[:2] + dr["bias_xy"] + self.np_random.normal(0, dr["noise_xy"] + 1e-12, 2)
        yaw = self.cube_yaw() + dr["bias_yaw"] + self.np_random.normal(0, dr["noise_yaw"] + 1e-12)
        self._meas_queue.append((xy, yaw))
        idx = max(0, len(self._meas_queue) - 1 - dr["delay"])
        xy, yaw = self._meas_queue[idx]
        occluded = dr["occlusion"] > 0 and np.linalg.norm(grasp_point[:2] - self.cube_pos()[:2]) < dr["occlusion"]
        if occluded or self.np_random.random() < dr["dropout"]:
            return None, None
        if self.obs_variant == "sym":
            yaw = fold_quarter(yaw)          # 실물 minAreaRect 처럼 90° 모호성 그대로
        return xy, yaw

    def _observe(self) -> np.ndarray:
        q_true = self.joint_q()
        jb, jn = self._dr["joint_obs_bias"], self._dr["joint_obs_noise"]
        if np.any(jb != 0.0) or np.any(jn != 0.0):
            noise = self.np_random.normal(0.0, jn) if np.any(jn > 0.0) else 0.0
            q_obs = np.clip(q_true + jb + noise, self.kin.ranges[:, 0], self.kin.ranges[:, 1])
        else:
            q_obs = q_true
        f_true = self.kin.fk(q_true)
        meas_xy, meas_yaw = self._camera_measurement(f_true["grasp_point"])
        f = f_true if q_obs is q_true else self.kin.fk(q_obs)
        gp = f["grasp_point"]
        grasped = bool(self.grip_closed_cmd and q_obs[GRIPPER_INDEX] > self.cfg["robot"]["grasp_detect_rad"])
        cube_xyz, cube_yaw = self.estimator.update(
            meas_xy, meas_yaw, grasped, gp, f["gripper_yaw"], float(q_obs[GRIPPER_INDEX])
        )
        self._obs_cache = {"grasp_point": gp, "gripper_yaw": f["gripper_yaw"],
                           "cube_est": cube_xyz, "cube_yaw_est": cube_yaw, "grasped_est": grasped,
                           "meas_xy": meas_xy, "meas_yaw": meas_yaw, "q_obs": q_obs.copy()}
        return build_observation(
            variant=self.obs_variant, joint_q=q_obs, grasp_point=gp, gripper_yaw=f["gripper_yaw"],
            cube_xyz=cube_xyz, cube_yaw=cube_yaw, goal_xyz=self.goal_xyz, grasped=grasped,
            gripper_cmd_closed=self.grip_closed_cmd, cube_visible=meas_xy is not None,
            time_fraction=1.0 - self.steps / self.max_steps,
            include_goal_margin=self.include_goal_margin,
            cube_half=self.half, goal_half=self.goal_half)

    # ================================================================ 제어
    def action_to_joint_target(self, action: np.ndarray, q_meas: np.ndarray) -> tuple[np.ndarray, float]:
        """정책 Action → 6관절 목표 (controller.ActionMapper — 실물 policy_runner와 같은 코드).
        control.action_base: commanded 이면 직전 명령 목표를 증분 기준으로 쓴다(controller.action_base)."""
        prev = self.policy_target if self.steps > 0 else None
        base = action_base(self.cfg, q_meas, prev)
        # 기준이 없으면(기본 measured) 2인자 호출 — mapper 를 감싸는 기존 도구(release_repro.CloseHoldMixin 등) 호환
        return self.mapper(action, q_meas) if base is None else self.mapper(action, q_meas, base)

    def _apply_close_hold(self, q_t: np.ndarray, action: np.ndarray, q_meas: np.ndarray) -> np.ndarray:
        """닫는 동안 팔 정지(실물 policy_runner close_hold 와 같은 조건, W3 tools/release_repro.CloseHoldMixin 과 같은 계산).
        닫힘 명령 시작 시점의 팔 관절 5개(roll 포함)를 고정. q_gripper ≤ q_thr, 경과 ≥ max_s,
        또는 (경과 ≥ min_s 이고 그리퍼 정지 ≥ stall_s) 이면 해제. 열림 명령이면 초기화."""
        c, s = self.close_hold_cfg, self._close_hold_state
        t, g = float(self.data.time), float(q_meas[GRIPPER_INDEX])
        reset = (action[4] <= c["open_thresh"]) if s["t0"] is not None else (action[4] <= 0.0)
        if reset:
            s.update(t0=None, arm=None, last_g=None, stall=0.0, done=False)
            return q_t
        if s["t0"] is None:
            s.update(t0=t, arm=np.asarray(q_meas[:5], float).copy(), last_g=g, stall=0.0, done=False)
        elif abs(g - s["last_g"]) < c["stall_dq"]:
            s["stall"] += self.dt
        else:
            s["stall"], s["last_g"] = 0.0, g
        el = t - s["t0"]
        if g <= c["q_thr"] or el >= c["max_s"] or (el >= c["min_s"] and s["stall"] >= c["stall_s"]):
            s["done"] = True
        if not s["done"]:
            q_t = q_t.copy()
            q_t[:5] = s["arm"]
            self.close_hold_steps += 1
        return q_t

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).reshape(5)
        q_meas = self.joint_q()
        self.policy_target, ik_err = self.action_to_joint_target(action, q_meas)
        if self._dr["grip_open_boost"] != 0.0 and action[4] <= 0.0:
            self.policy_target = self.policy_target.copy()
            self.policy_target[GRIPPER_INDEX] = float(np.clip(
                self.policy_target[GRIPPER_INDEX] + self._dr["grip_open_boost"],
                self.kin.ranges[GRIPPER_INDEX, 0], self.kin.ranges[GRIPPER_INDEX, 1],
            ))
        if self.close_hold_cfg is not None:
            self.policy_target = self._apply_close_hold(self.policy_target, action, q_meas)
        self._close_onset = bool(action[4] > 0) and not self.grip_closed_cmd   # 열림→닫힘 지령 전환 스텝
        self.grip_closed_cmd = bool(action[4] > 0)
        step_lim = self.vmax * self.dt
        if self._jet is not None:
            self._tick_physics(self.vmax)     # Jetson 틱 경로: 램프·서보·물리 스텝을 틱 단위로 진행
        else:
            self.cmd = self.cmd + rate_limited_delta(self.policy_target - self.cmd, step_lim, self.rate_limit_mode)
            # 서보: 없으면 이상 서보(램프 명령 그대로), 있으면 ServoModelV2 (snap 불감대 | play 유격 띠)
            ctrl = self.cmd if self.servo_model is None else self._servo_ctrl_from(self.cmd, step_lim)
            self.data.ctrl[self.act] = ctrl if self.ctrl_offset is None else (ctrl + self.ctrl_offset)
            mujoco.mj_step(self.model, self.data, nstep=self.cfg["control"]["frame_skip"])
        self.steps += 1

        # ---- 판정용 사실(시뮬레이션 참값)
        con = self._contacts()
        cpos, crot = self.cube_pos(), self.cube_rot()
        corners = bottom_corners(cpos, crot, self.half)
        margin = region_margin(corners, self.goal_xy, self.goal_half)
        clearance = float(corners[:, 2].min() - self.surface_z)
        q = self.joint_q()
        gripper_open = (not self.grip_closed_cmd) and q[GRIPPER_INDEX] > 0.6 * self.cfg["robot"]["gripper_open_rad"]
        facts = StepFacts(both_fingers_contact=con["fixed"] and con["moving"],
                          cube_on_floor=con["floor"], bottom_clearance_m=clearance,
                          robot_cube_contact=con["robot"], gripper_open=gripper_open,
                          goal_margin_m=margin)
        prev_drops = self.tracker.drops
        stage = self.tracker.update(facts, self.data.time)
        dropped_now = self.tracker.drops > prev_drops
        success = self.tracker.success
        tw = self.cfg["task"]["workspace_cube_xy"]
        out = not (tw["x"][0] <= cpos[0] <= tw["x"][1] and tw["y"][0] <= cpos[1] <= tw["y"][1]) \
            or cpos[2] < self.surface_z - 0.01 or cpos[2] > 0.25
        timeout = self.steps >= self.max_steps

        grasped = facts.both_fingers_contact
        lifted = grasped and not con["floor"] and clearance > self.tracker.lift_clearance
        disp = float(np.linalg.norm(cpos[:2] - self._prev_cube_xy))
        push = disp if (con["robot"] and not grasped) else 0.0
        self._prev_cube_xy = cpos[:2].copy()
        gp_now = self.kin.fk(q)["grasp_point"]
        finger = con["fixed"] or con["moving"]
        if not self.grip_closed_cmd:
            self._finger_touch_started = False
        elif finger:
            self._finger_touch_started = True
        pre_lift = not self.tracker.ever_lifted
        # W3 권고 보상 입력 (가중치 기본 0 → 보상 불변)
        grasp_motion = (float(np.linalg.norm(gp_now[:2] - self._prev_gp[:2]))
                        if (self.grip_closed_cmd and pre_lift and con["floor"] and self._finger_touch_started) else 0.0)
        finger_push = disp if (finger and con["floor"] and pre_lift and not self.grip_closed_cmd) else 0.0
        hovering = (grasped and self.tracker.ever_lifted and not con["floor"]
                    and float(np.linalg.norm(cpos[:2] - self.goal_xy)) <= float(self.cfg["reward"].get("hover_radius_m", 0.035)))
        self._hover_s = self._hover_s + self.dt if hovering else 0.0
        # 놓은 뒤(들었던 큐브가 바닥 + 열기 명령) 낮은 높이에서의 수평 이동과 큐브 끌림 (가중치 기본 0 → 보상 불변)
        post_open = self.tracker.ever_lifted and con["floor"] and not self.grip_closed_cmd
        clear_z = self.rest_z + float(self.cfg["reward"].get("release_clear_dz_m", 0.035))
        release_lateral = (float(np.linalg.norm(gp_now[:2] - self._prev_gp[:2]))
                           if (post_open and gp_now[2] < clear_z) else 0.0)
        release_disturb = disp if (post_open and con["robot"] and not grasped) else 0.0
        release_lift = (float(np.clip((gp_now[2] - self.rest_z) / max(clear_z - self.rest_z, 1e-6), 0.0, 1.0))
                        if post_open else 0.0)
        self._prev_gp = gp_now.copy()
        reward, terms = staged_reward({
            "grasp_point": gp_now, "cube_pos": cpos, "goal_xy": self.goal_xy,
            "grasped": grasped, "lifted": lifted, "clearance": clearance, "on_floor": con["floor"],
            "inside_goal": margin >= 0.0, "released": (not con["robot"]) and gripper_open,
            "ever_lifted": self.tracker.ever_lifted,
            "hold_fraction": self.tracker.hold_elapsed / self.tracker.hold_time,
            "grip_closed_cmd": self.grip_closed_cmd, "close_onset": self._close_onset,
            "gripper_open_frac": float(np.clip(q[GRIPPER_INDEX] / (0.6 * self.cfg["robot"]["gripper_open_rad"]), 0.0, 1.0)),
            "cube_yaw": self.cube_yaw(), "gripper_yaw": self.kin.fk(q)["gripper_yaw"],
            "push_displacement": push, "action": action, "success": success, "failure": out,
            "dropped_now": dropped_now, "goal_margin_m": margin,
            "grasp_motion_m": grasp_motion, "finger_push_m": finger_push, "hover_s": self._hover_s,
            "release_lateral_m": release_lateral, "release_disturb_m": release_disturb,
            "release_lift_frac": release_lift,
            "prev_action": self._last_action,
        }, self.cfg["reward"], self.rew_variant)

        terminated = bool(success or out)
        truncated = bool(timeout and not terminated)
        reason = self.tracker.end_reason(out, timeout or terminated)
        obs = self._observe()
        info = self._info(success, out, reason)
        info.update({"reward_terms": terms, "stage": stage, "ik_error": ik_err, "goal_margin_m": margin})
        self._last_action = action
        return obs, reward, terminated, truncated, info

    def _info(self, success: bool, out: bool, reason: str) -> dict[str, Any]:
        return {
            "is_success": bool(success), "out_of_area": bool(out), "end_reason": reason,
            "stage_name": ("approach", "grasped", "lifted", "placed", "released", "success")[self.tracker.stage],
            "max_stage": self.tracker.max_stage, "drops": self.tracker.drops,
            "sim_time": float(self.data.time), "steps": self.steps,
            "start_xy": self.start["cube_xy"].tolist(), "start_yaw": self.start["cube_yaw"],
            "cube_pos": self.cube_pos().tolist(), "cube_yaw": self.cube_yaw(),
        }

    # ================================================================ 렌더링
    def render(self, camera: str | int = "top_view"):
        if self._renderer is None:
            w, h = self.render_size
            self._renderer = mujoco.Renderer(self.model, height=h, width=w)
        opt = mujoco.MjvOption()
        self._renderer.update_scene(self.data, camera=camera, scene_option=opt)
        return self._renderer.render().copy()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
