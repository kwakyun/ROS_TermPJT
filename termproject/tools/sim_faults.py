"""결함 주입 시뮬레이션 시험장 라이브러리 (실물 제어 경로 PolicyCore + RealRunnerAdapter 사용).

기존 pickplace/env.py, real/policy_runner.py 등은 수정하지 않고, 서브클래스/래퍼로
서보 불감대·지연·그리퍼 속도·카메라 가림/편향/필터 결함을 주입한다.
"""
from __future__ import annotations

import copy
import csv
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pickplace.controller import PolicyCore, ready_pose  # noqa: E402
from pickplace.env import ARM_RATE_JOINTS, DEFAULT_MODEL, PickPlaceEnv, deep_update, rate_limited_delta  # noqa: E402
from pickplace.evaluate import load_policy  # noqa: E402
from pickplace.geometry import (StepFacts, bottom_corners, fold_quarter,  # noqa: E402
                                region_margin)
from pickplace.kinematics import GRIPPER_INDEX, JOINT_NAMES, ArmKinematics  # noqa: E402
from pickplace.reward import staged_reward  # noqa: E402

REAL_CONFIG_PATH = ROOT / "real" / "config" / "real.yaml"
HW_PKG_ROOT = ROOT / "jetson_ws" / "src" / "termproject_hw"
JOINTS_YAML_PATH = HW_PKG_ROOT / "config" / "joints.yaml"
OCCLUSION_MODEL_PATH = ROOT / "real" / "config" / "occlusion_model.yaml"

# A4 산출물(occlusion_model.yaml)이 없을 때 사용하는 day1_facts 기반 기본값
DEFAULT_OCCLUSION_PARAMS: dict[str, dict[str, Any]] = {
    "real": {
        "bias_start_m": 0.034,
        "loss_dist_m": 0.022,
        "bias_max_m": 0.010,
        "bias_dir": "+x",
    },
    "sim": {
        "bias_start_m": 0.028,
        "loss_dist_m": 0.012,
        "bias_max_m": 0.006,
        "bias_dir": "+x",
    },
}


def load_real_config(path: Path | str | None = None) -> dict:
    """real/config/real.yaml 로드."""
    p = Path(path) if path is not None else REAL_CONFIG_PATH
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_occlusion_params(profile: str | dict | None = "recommended",
                          yaml_path: Path | str | None = None) -> dict[str, Any]:
    """가림 모델 파라미터 로드. real/config/occlusion_model.yaml 을 읽으며 명명된 프로파일에서 파일 누락 시 즉시 실패한다."""
    if profile is None or profile == "none":
        return {"bias_start_m": 0.0, "loss_dist_m": 0.0, "bias_max_m": 0.0, "bias_dir": "+x"}
    if isinstance(profile, dict):
        out = copy.deepcopy(DEFAULT_OCCLUSION_PARAMS["real"])
        out.update(profile)
        return out

    key = str(profile)
    if key == "sim_render":
        key = "sim"

    p = Path(yaml_path) if yaml_path is not None else OCCLUSION_MODEL_PATH
    if not p.is_file():
        raise FileNotFoundError(f"missing occlusion calibration file: {p}")
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if key == "recommended":
        key = data.get("recommended_for_harness", "real")
        if key == "sim_render":
            key = "sim"

    if isinstance(data.get(key), dict):
        params = copy.deepcopy(DEFAULT_OCCLUSION_PARAMS.get(key, DEFAULT_OCCLUSION_PARAMS["real"]))
        params.update(data[key])
        return params
    raise KeyError(f"missing occlusion profile {key!r} in calibration file: {p}")


@dataclass
class ServoModel:
    """서보 결함 모델: 불감대(deadband), 명령 지연(lag), 중력 처짐(sag), 관절 측정 지연·양자화."""
    deadband_rad: float | Sequence[float] = 0.0
    gravity_sag_rad: float | Sequence[float] = 0.0
    lag_steps: int = 0
    joint_delay_steps: int = 0
    joint_quantization_rad: float = 0.0

    def __post_init__(self) -> None:
        self._cmd_queue: deque[np.ndarray] = deque()
        self._last_ctrl: Optional[np.ndarray] = None

    def reset(self, q_init: np.ndarray) -> None:
        self._cmd_queue.clear()
        self._last_ctrl = np.asarray(q_init, dtype=float).copy()

    def _as_vec(self, val: float | Sequence[float], n: int = 6) -> np.ndarray:
        arr = np.asarray(val, dtype=float)
        if arr.ndim == 0:
            return np.full(n, float(arr), dtype=float)
        if arr.shape != (n,):
            raise ValueError(f"Expected scalar or length-{n} vector, got {arr.shape}")
        return arr

    def apply(self, cmd: np.ndarray, step_lim: Optional[np.ndarray] = None) -> np.ndarray:
        """ramped 목표 cmd 에 지연·불감대·중력 처짐을 적용한 실제 액추에이터 ctrl 반환."""
        cmd = np.asarray(cmd, dtype=float).copy()
        if self._last_ctrl is None:
            self._last_ctrl = cmd.copy()

        # 1) 명령 전달 지연
        if self.lag_steps > 0:
            self._cmd_queue.append(cmd)
            if len(self._cmd_queue) <= self.lag_steps:
                delayed = self._last_ctrl.copy()
            else:
                delayed = self._cmd_queue.popleft()
        else:
            delayed = cmd

        # 2) 불감대: |목표 - 현재 유지 명령| < deadband 이면 이전 액추에이터 명령 유지
        #    움직일 때도 서보 최대 속도(step_lim) 이상으로 한 틱에 튀지 않도록 제한
        db = self._as_vec(self.deadband_rad, len(cmd))
        out = self._last_ctrl.copy()
        moved = np.abs(delayed - self._last_ctrl) >= db
        delta = delayed - self._last_ctrl
        if step_lim is not None:
            delta = np.clip(delta, -step_lim, step_lim)
        out[moved] = self._last_ctrl[moved] + delta[moved]
        self._last_ctrl = out.copy()

        # 3) 선택적 중력 처짐 (정상상태 오차)
        sag = self._as_vec(self.gravity_sag_rad, len(cmd))
        return out - sag


def _import_jetson_hw():
    """Jetson termproject_hw.hardware_interface 를 그대로 import (복사 금지, 단일 진실 공급원)."""
    if str(HW_PKG_ROOT) not in sys.path:
        sys.path.insert(0, str(HW_PKG_ROOT))
    import termproject_hw.hardware_interface as hw  # noqa: E402
    return hw


def measured_band(source: str = "servo_fit") -> tuple[list[float], list[float]]:
    """band 보상기가 아는 띠 = servo_fit.yaml 채택 모델의 **측정 관절** 값 (미측정 관절·그리퍼 = 0, 모름은 보상 안 함).
    실물 joints.yaml 의 band_lo/hi 도 이 함수(tools.make_band_comp)로만 만든다."""
    from tools.servo_models import PRESET_UNMEASURED_SCALE, load_servo_fit, preset_params
    if source in PRESET_UNMEASURED_SCALE:   # 감도 실험 전용: 미측정 관절도 프리셋 추정 띠로 보상 (실측 아님)
        p = preset_params(source)
        return [float(v) for v in p["band_lo_rad"]], [float(v) for v in p["band_hi_rad"]]
    fit = load_servo_fit(None if source == "servo_fit" else source)
    prm = fit["models"][fit["adopted"]]["params"]
    lo, hi = [], []
    for j, name in enumerate(fit["joints"]):
        ok = bool(fit["measured"][j]) and name != "gripper"
        lo.append(float(prm["band_lo_rad"][j]) if ok else 0.0)
        hi.append(float(prm["band_hi_rad"][j]) if ok else 0.0)
    return lo, hi


def measured_lead(source: str = "servo_fit") -> list[float]:
    """band 보상기의 속도 앞먹임 시간. '<출처>' = 관절별 (lag_s + resp_tau_s), '<출처>:tau' = resp_tau_s 만
    (1차 응답의 정확한 역; 순수 지연은 앞먹임으로 못 지운다). servo_fit = 측정 관절만, 프리셋 이름 = 미측정 추정 포함.
    wrist_roll 은 roll 이 접근 중 고정이라(front 계약) 앞먹임에서 뺀다."""
    from tools.servo_models import PRESET_UNMEASURED_SCALE, load_servo_fit, preset_params
    src, _, kind = source.partition(":")
    with_lag = kind != "tau"
    if src in PRESET_UNMEASURED_SCALE:
        p = preset_params(src)
        out = [0.0 if t == 0.0 else (float(p["lag_s"]) if with_lag else 0.0) + float(t) for t in p["resp_tau_s"]]
    else:
        fit = load_servo_fit(None if src == "servo_fit" else src)
        prm = fit["models"][fit["adopted"]]["params"]
        out = [(float(prm["lag_s_by_joint"][j]) if with_lag else 0.0) + float(prm["resp_tau_s_by_joint"][j])
               if fit["measured"][j] and name != "gripper" else 0.0 for j, name in enumerate(fit["joints"])]
    out[4] = 0.0
    return out


class JetsonModel:
    """Jetson arm_io 제어 루프 모사 (W6). 실물과 같은 순서·주기:
    PC 목표(20 Hz) → [control_hz 틱마다] 램프 → hardware_interface.compute_deadband_comp → 서보(ServoModel).
    보상기가 보는 측정은 publish_hz 로만 갱신된다 (arm_io._read_and_publish 와 같음, 최대 1/publish_hz 묵음).
    램프는 정책 계약(run_config control.joint_rate_limit, max_joint_vel_rad_s)을 틱 dt 로 적용한다.
    faults 키 jetson=None(기본)이면 이 모델은 쓰이지 않고 기존 PC 주기 경로 그대로다 (비트 동일)."""

    def __init__(self, spec: dict | str | None = None) -> None:
        hw = _import_jetson_hw()
        self.hw = hw
        jc = hw.load_joint_config(str(JOINTS_YAML_PATH))
        spec = {} if spec in (None, True, "joints_yaml", "tick") else dict(spec)
        self.control_hz = float(spec.get("control_hz", jc.control_hz))
        self.publish_hz = float(spec.get("publish_hz", jc.publish_hz))
        # 틱 동기 (W8): joints.yaml tick_sync / tick_sync_period_s 가 단일 소유자, spec 은 실험용 덮어쓰기만
        self.tick_sync = str(spec.get("tick_sync", jc.tick_sync))
        if self.tick_sync not in hw.TICK_SYNC_MODES:
            raise ValueError(f"jetson tick_sync must be one of {hw.TICK_SYNC_MODES}, got {self.tick_sync!r}")
        if "tick_sync_period_s" in spec:
            self.tick_sync_period_s = float(spec["tick_sync_period_s"])
        elif jc.tick_sync_period_s is not None:
            self.tick_sync_period_s = float(jc.tick_sync_period_s)
        else:
            self.tick_sync_period_s = 1.0 / self.publish_hz   # hw.tick_sync_period 와 같은 규칙(publish_hz 덮어쓰기 반영)
        self.tick_sync_lead_ticks = float(spec.get("tick_sync_lead_ticks", jc.tick_sync_lead_ticks))
        # 서보 모델의 틱당 이동 한계 (W8 민감도). 'ramp'(기본, W6 와 같음) = 정책 램프 속도 vmax × 틱 dt
        # | 'write_speed' = joints.yaml feetech.write_speed [tick/s] 를 rad/s 로 (실물 서보 내부 속도 제한, 그리퍼 제외)
        self.servo_speed = str(spec.get("servo_speed", "ramp"))
        if self.servo_speed not in ("ramp", "write_speed"):
            raise ValueError(f"jetson servo_speed must be ramp|write_speed, got {self.servo_speed!r}")
        self.write_speed_rad_s = float(jc.write_speed) * 2.0 * np.pi / float(jc.ticks_per_rev)
        # W13 T3: Jetson 틱 램프 최고 속도 배율 (팔 관절 0..4 만, 그리퍼 제외). 실물 단일 소유자 = joints.yaml
        # max_vel_rad_s (arm_io → hardware_interface.ramp_limits). 시뮬 램프 기준값은 정책 run_config
        # robot.max_joint_vel_rad_s(현재 joints.yaml 과 같은 값)이고 이 배율은 실험용 덮어쓰기다. 서보 자체
        # 속도 한계(servo_lim)는 바꾸지 않는다. 1.0(기본) = 기존 경로 비트 동일.
        self.vel_scale = float(spec.get("vel_scale", 1.0))
        if not self.vel_scale > 0.0:
            raise ValueError(f"jetson vel_scale must be > 0, got {self.vel_scale!r}")
        self.limits = [jc.limit_rad[n] for n in jc.joint_names]
        comp = jc.deadband_comp
        c = spec.get("deadband_comp")
        if c is not None:
            db = c.get("db_rad", comp.db_rad)
            db = [float(v) * float(c.get("db_scale", 1.0)) for v in db]
            blo, bhi = list(comp.band_lo_rad), list(comp.band_hi_rad)
            if c.get("band_source"):           # W12: band 역보상 띠 = servo_fit.yaml 측정 관절만 (단일 출처, 복사 금지)
                blo, bhi = measured_band(str(c["band_source"]))
            lead = list(comp.lead_s)
            if c.get("lead_source"):           # W12: 속도 앞먹임 = 같은 출처의 (전달 지연 + 1차 응답 τ) × lead_scale
                lead = [float(c.get("lead_scale", 1.0)) * v for v in measured_lead(str(c["lead_source"]))]
            comp = hw.DeadbandCompConfig(mode=str(c.get("mode", "off")), db_rad=db,
                                         eps_rad=float(c.get("eps_rad", comp.eps_rad)),
                                         release_rad=float(c.get("release_rad", comp.release_rad)),
                                         move_eps_rad=float(c.get("move_eps_rad", comp.move_eps_rad)),
                                         stall_samples=int(c.get("stall_samples", comp.stall_samples)),
                                         max_blocked_samples=int(c.get("max_blocked_samples",
                                                                       comp.max_blocked_samples)),
                                         learn_up=float(c.get("learn_up", comp.learn_up)),
                                         learn_down=float(c.get("learn_down", comp.learn_down)),
                                         rev_eps_rad=float(c.get("rev_eps_rad", comp.rev_eps_rad)),
                                         db_init_frac=float(c.get("db_init_frac", comp.db_init_frac)),
                                         band_lo_rad=blo, band_hi_rad=bhi,
                                         band_frac=float(c.get("band_frac", comp.band_frac)),
                                         lead_s=lead, tick_dt_s=1.0 / self.control_hz)
        elif spec.get("comp_off", True) and not spec.get("use_yaml_comp", False):
            comp = hw.DeadbandCompConfig(mode="off", db_rad=list(comp.db_rad))
        if abs(comp.tick_dt_s - 1.0 / self.control_hz) > 1e-12:   # control_hz 덮어쓰기와 lead 틱 주기 일치
            import dataclasses
            comp = dataclasses.replace(comp, tick_dt_s=1.0 / self.control_hz)
        self.comp = comp
        self.reset(np.zeros(len(jc.joint_names)))

    def reset(self, q0: np.ndarray) -> None:
        q0 = np.asarray(q0, dtype=float)
        self.state = self.hw.new_deadband_comp_state(len(q0), getattr(self, "comp", None))
        self.meas = q0.copy()
        self.fresh = True
        self.phys = 0
        self.seg = None              # tick_sync=time_interp 의 현재 구간 (hardware_interface.TickSyncSegment)
        self.last_write: Optional[np.ndarray] = None
        self.n_ticks = 0
        self.write_tv = 0.0          # 팔 관절(0..4) 쓰기 값 총변화 [rad] — 서보 마모·버징 대리 지표
        self.write_rev = 0           # 팔 관절 쓰기 값 증감 반전 횟수 (Δ > 1e-4 rad 인 변화만)
        self.comp_ticks = 0          # 보상이 걸린(쓰기 ≠ 램프 명령) 틱 수
        self.overshoot = 0.0         # 램프 명령이 멈춘 관절에서 측정이 명령을 이동 방향으로 지나친 최대량 [rad]
        self._prev_d = np.zeros(5)
        self._dir = np.zeros(len(q0))
        self._prev_cmd: Optional[np.ndarray] = None
        self._prev_meas: Optional[np.ndarray] = None
        self.track_err_sum = 0.0     # 팔 관절 |램프 명령 - 측정| 평균의 틱 합
        self.db_hat_max = np.zeros(5)  # adaptive: 학습된 db_hat 의 회차 최대

    def stats(self, dt_total: float) -> dict[str, Any]:
        T = max(float(dt_total), 1e-9)
        return {"jet_write_tv_rad_s": round(self.write_tv / T, 4), "jet_write_rev_s": round(self.write_rev / T, 3),
                "jet_comp_frac": round(self.comp_ticks / max(self.n_ticks, 1), 4),
                "jet_overshoot_rad": round(self.overshoot, 4),
                "jet_track_err_mrad": round(1000.0 * self.track_err_sum / max(self.n_ticks, 1), 3),
                "jet_db_hat_max": [round(float(v), 4) for v in self.db_hat_max]}

    def tick(self, cmd: np.ndarray) -> np.ndarray:
        w, self.state = self.hw.compute_deadband_comp(list(cmd), list(self.meas), self.state, self.comp,
                                                      limits=self.limits, meas_fresh=self.fresh)
        self.fresh = False
        w = np.asarray(w, dtype=float)
        self.n_ticks += 1
        if self.state.db_hat:
            self.db_hat_max = np.maximum(self.db_hat_max, np.asarray(self.state.db_hat[:5]))
        if np.any(np.abs(w - cmd) > 1e-12):
            self.comp_ticks += 1
        # 과주행: 서보(측정)가 마지막으로 움직인 방향으로 멈춘 램프 명령을 지나친 양 (불감대 지연과 구분)
        if self._prev_cmd is not None and self._prev_meas is not None:
            dm = self.meas - self._prev_meas
            self._dir = np.where(np.abs(dm) > 1e-4, np.sign(dm), self._dir)
            still = np.abs(cmd - self._prev_cmd) < 1e-12
            ov = np.where(still, (self.meas - cmd) * self._dir, 0.0)[:5]
            self.overshoot = max(self.overshoot, float(np.max(ov)))
            self.track_err_sum += float(np.mean(np.abs(cmd - self.meas)[:5]))
        self._prev_cmd = cmd.copy()
        self._prev_meas = self.meas.copy()
        if self.last_write is not None:
            dw = (w - self.last_write)[:5]
            self.write_tv += float(np.sum(np.abs(dw)))
            big = np.abs(dw) > 1e-4
            rev = big & (np.sign(dw) == -self._prev_d) & (self._prev_d != 0)
            self.write_rev += int(rev.sum())
            self._prev_d = np.where(big, np.sign(dw), self._prev_d)
        self.last_write = w.copy()
        return w


def build_jetson_model(faults: Optional[dict[str, Any]]) -> Optional[JetsonModel]:
    """faults['jetson']: None(기본, PC 주기 경로) | 'tick'(Jetson 틱, 보상 off) | 'joints_yaml'(joints.yaml 그대로)
    | dict(control_hz, publish_hz, tick_sync(off|time_interp), tick_sync_period_s,
           deadband_comp={mode, db_rad, db_scale, eps_rad, release_rad}). 없는 키는 joints.yaml 값(W8)."""
    spec = (faults or {}).get("jetson")
    if spec is None or spec is False:
        return None
    if spec == "joints_yaml":
        return JetsonModel({"use_yaml_comp": True})
    return JetsonModel(spec)


@dataclass
class GripperModel:
    """그리퍼 결함 모델: 느린 닫힘 속도(close_time_s) 및 잔여 0점 오프셋."""
    close_time_s: Optional[float] = None
    offset_rad: float = 0.0

    def max_vel_rad_s(self, g_open: float, g_closed: float, nominal_vel: float) -> float:
        if self.close_time_s is None or self.close_time_s <= 0.0:
            return float(nominal_vel)
        return abs(float(g_open) - float(g_closed)) / float(self.close_time_s)


@dataclass
class CameraModel:
    """카메라 결함 모델: A4 가림/편향 + 잡음/드롭아웃/지연 + cube_detector.py 필터 체인."""
    occlusion: str | dict | None = "none"
    bias_start_m: Optional[float] = None
    loss_dist_m: Optional[float] = None
    bias_max_m: Optional[float] = None
    bias_dir: Optional[str] = None
    bias_xy_m: tuple[float, float] = (0.0, 0.0)
    bias_yaw_rad: float = 0.0
    noise_xy_m: float = 0.0
    noise_yaw_rad: float = 0.0
    delay_steps: int = 0
    dropout_prob: float = 0.0
    fold_yaw: bool = True
    xy_offset_m: tuple[float, float] = (0.0, 0.0)
    workspace_xy: Optional[dict] = None
    max_jump_m: Optional[float] = None
    smoothing_alpha: float = 1.0
    occlusion_max_z_m: Optional[float] = None
    occlusion_yaml_path: Optional[Path] = None
    lifted_parallax_calib: Optional[dict] = None
    lifted_parallax_ref_h: float = 0.025
    # 높이 의존 손 안 판독 편향 (12/17 실물: 운반 높이 판독이 판 근처보다 −X 9~13 mm, reports/real_inrange/no_release_diag.md §4).
    # 큐브가 판에서 inhand_lift_min_m 이상 들렸을 때만, 그립점 z 가 z0→z1 사이에서 0→1 선형 가중으로 더한다. 기본 0 = 비활성.
    inhand_height_bias_xy_m: tuple[float, float] = (0.0, 0.0)
    inhand_height_bias_z_m: tuple[float, float] = (0.015, 0.025)
    inhand_lift_min_m: float = 0.003
    surface_z_m: float = -0.0048495945
    cube_half_size_m: float = 0.0125

    def __post_init__(self) -> None:
        self._occ = load_occlusion_params(self.occlusion, self.occlusion_yaml_path)
        if self.bias_start_m is not None:
            self._occ["bias_start_m"] = float(self.bias_start_m)
        if self.loss_dist_m is not None:
            self._occ["loss_dist_m"] = float(self.loss_dist_m)
        if self.bias_max_m is not None:
            self._occ["bias_max_m"] = float(self.bias_max_m)
        if self.bias_dir is not None:
            self._occ["bias_dir"] = str(self.bias_dir)
        self.bias_start_m = float(self._occ.get("bias_start_m", 0.0))
        self.loss_dist_m = float(self._occ.get("loss_dist_m", 0.0))
        self.bias_max_m = float(self._occ.get("bias_max_m", 0.0))
        self.bias_dir = str(self._occ.get("bias_dir", "+x"))
        self._delay_q: deque[tuple[np.ndarray, float]] = deque(maxlen=max(1, int(self.delay_steps) + 1))
        self._prev_det: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._delay_q.clear()
        self._prev_det = None

    def _bias_vector(self, gp_xy: np.ndarray, cube_xy: np.ndarray, mag: float) -> np.ndarray:
        if mag <= 0.0:
            return np.zeros(2, dtype=float)
        d = str(self._occ.get("bias_dir", "+x")).strip().lower()
        if d.startswith("+x") or "plus_x" in d:
            return np.array([mag, 0.0], dtype=float)
        if d.startswith("-x"):
            return np.array([-mag, 0.0], dtype=float)
        if d.startswith("+y"):
            return np.array([0.0, mag], dtype=float)
        if d.startswith("-y"):
            return np.array([0.0, -mag], dtype=float)
        if "away" in d:
            diff = cube_xy - gp_xy
            n = float(np.linalg.norm(diff))
            return (diff / n * mag) if n > 1e-6 else np.array([mag, 0.0], dtype=float)
        return np.array([mag, 0.0], dtype=float)

    def measure(
        self,
        cube_xy: Sequence[float],
        cube_yaw: float,
        grasp_point: Sequence[float],
        arm_links: Optional[Sequence[Sequence[float]]] = None,
        rng: Optional[np.random.Generator] = None,
        cube_z: Optional[float] = None,
    ) -> tuple[Optional[np.ndarray], Optional[float]]:
        """참값 큐브 pose 와 grasp_point 로부터 실물 cube_detector 와 같은 순서로 (xy, yaw) 반환."""
        _ = arm_links
        rng = rng if rng is not None else np.random.default_rng(0)
        cxy = np.asarray(cube_xy, dtype=float)[:2]
        gp = np.asarray(grasp_point, dtype=float)

        # 1) 기본 편향 + 잡음 + 지연 큐 (+ 선택적 상승 큐브 2D 호모그래피 시차)
        xy_proj = cxy
        if self.lifted_parallax_calib is not None and cube_z is not None:
            h_cam = float(self.lifted_parallax_calib.get("camera_height_m", 0.0) or 0.0)
            if h_cam > 0.0:
                from real.vision import reproject_parallax
                h_cube_top = float(cube_z) - float(self.surface_z_m) + float(self.cube_half_size_m)
                xy_proj = reproject_parallax(
                    cxy, self.lifted_parallax_calib["camera_nadir_xy"],
                    h_cam, h_cube_top, float(self.lifted_parallax_ref_h),
                )
        xy_raw = xy_proj + np.asarray(self.bias_xy_m, dtype=float)
        hb = np.asarray(self.inhand_height_bias_xy_m, dtype=float)
        if np.any(hb != 0.0) and cube_z is not None:
            lift = float(cube_z) - (float(self.surface_z_m) + float(self.cube_half_size_m))
            if lift >= float(self.inhand_lift_min_m):
                z0, z1 = (float(v) for v in self.inhand_height_bias_z_m)
                w = float(np.clip((float(gp[2]) - z0) / max(z1 - z0, 1e-9), 0.0, 1.0))
                xy_raw = xy_raw + w * hb
        yaw_raw = float(cube_yaw) + float(self.bias_yaw_rad)
        if self.noise_xy_m > 0.0:
            xy_raw = xy_raw + rng.normal(0.0, self.noise_xy_m, size=2)
        if self.noise_yaw_rad > 0.0:
            yaw_raw = yaw_raw + float(rng.normal(0.0, self.noise_yaw_rad))

        self._delay_q.append((xy_raw, yaw_raw))
        idx = max(0, len(self._delay_q) - 1 - int(self.delay_steps))
        det_xy, det_yaw = self._delay_q[idx]
        det_xy = det_xy.copy()

        # 2) 가림 및 부분 가림 편향 (d_loss < d < d_bias -> 선형 편향, d <= d_loss -> 소실)
        d = float(np.linalg.norm(gp[:2] - cxy))
        z_ok = self.occlusion_max_z_m is None or float(gp[2]) < float(self.occlusion_max_z_m)
        d_bias = float(self._occ.get("bias_start_m", 0.0))
        d_loss = float(self._occ.get("loss_dist_m", 0.0))
        b_max = float(self._occ.get("bias_max_m", 0.0))

        occluded = z_ok and d_loss > 0.0 and d <= d_loss
        if occluded or (self.dropout_prob > 0.0 and rng.random() < self.dropout_prob):
            return None, None

        if z_ok and d_bias > d_loss and d < d_bias and b_max > 0.0:
            frac = float(np.clip((d_bias - d) / (d_bias - d_loss), 0.0, 1.0))
            det_xy = det_xy + self._bias_vector(gp[:2], cxy, b_max * frac)

        if self.fold_yaw:
            det_yaw = fold_quarter(det_yaw)

        # 3) real/cube_detector.py 와 동일한 필터 체인 (xy_offset -> workspace -> max_jump -> smoothing)
        det_xy = det_xy + np.asarray(self.xy_offset_m, dtype=float)
        if self.workspace_xy is not None:
            x_lo, x_hi = self.workspace_xy["x"]
            y_lo, y_hi = self.workspace_xy["y"]
            if not (x_lo <= det_xy[0] <= x_hi and y_lo <= det_xy[1] <= y_hi):
                return None, None
        if self.max_jump_m is not None and self._prev_det is not None:
            if float(np.linalg.norm(det_xy - self._prev_det[:2])) > float(self.max_jump_m):
                self._prev_det = None
                return None, None

        a = float(self.smoothing_alpha)
        if self._prev_det is None or a >= 1.0:
            xy_out = det_xy
        else:
            xy_out = a * det_xy + (1.0 - a) * self._prev_det[:2]
        self._prev_det = np.array([xy_out[0], xy_out[1], det_yaw], dtype=float)
        return xy_out.copy(), float(det_yaw)


class RealisticSimRobot(PickPlaceEnv):
    """PickPlaceEnv 서브클래스: 관절 목표를 직접 받는 step_q() 와 결함 주입 지원."""

    def __init__(
        self,
        config: Optional[dict] = None,
        config_paths: tuple = (),
        servo: Optional[ServoModel] = None,
        gripper: Optional[GripperModel] = None,
        camera: Optional[CameraModel] = None,
        render_mode: Optional[str] = None,
        render_size: tuple[int, int] = (640, 480),
        jetson: Optional[JetsonModel] = None,
    ) -> None:
        super().__init__(config=config, config_paths=config_paths,
                         render_mode=render_mode, render_size=render_size)
        self.jetson = jetson
        self.servo = servo or ServoModel()
        self.gripper = gripper or GripperModel()
        self.camera = camera
        self._q_hist: deque[np.ndarray] = deque(maxlen=32)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = super().reset(seed=seed, options=options)
        q0 = self.joint_q()
        self.servo.reset(self.cmd)
        if self.jetson is not None:
            self.jetson.reset(q0)
        if self.camera is not None:
            self.camera.reset()
        self._q_hist.clear()
        self._q_hist.append(q0.copy())
        return obs, info

    def joint_measure(self) -> np.ndarray:
        """측정 관절각 반환 (지연, 양자화, 그리퍼 잔여 오프셋 반영)."""
        if self.servo.joint_delay_steps > 0 and len(self._q_hist) > 0:
            idx = max(0, len(self._q_hist) - 1 - int(self.servo.joint_delay_steps))
            q = self._q_hist[idx].copy()
        else:
            q = self.joint_q()
        if self.servo.joint_quantization_rad > 0.0:
            step = float(self.servo.joint_quantization_rad)
            q = np.round(q / step) * step
        if self.gripper.offset_rad != 0.0:
            q[GRIPPER_INDEX] += float(self.gripper.offset_rad)
        return q

    def step_q(
        self,
        q_target: Sequence[float],
        grip_closed_cmd: bool,
        action_for_log: Optional[np.ndarray] = None,
        is_raw: bool = False,
        adapter_grip_offset: float = 0.0,
    ):
        """관절 목표를 받아 1 제어주기(dt)를 진행하고 env.step 과 동일한 (obs, reward, term, trunc, info) 반환."""
        qt = np.asarray(q_target, dtype=np.float64).reshape(len(JOINT_NAMES)).copy()
        if is_raw:
            qt[GRIPPER_INDEX] -= float(adapter_grip_offset)
        if self.gripper.offset_rad != 0.0:
            qt[GRIPPER_INDEX] -= float(self.gripper.offset_rad)

        self.policy_target = qt
        self.grip_closed_cmd = bool(grip_closed_cmd)

        vmax = self.vmax.copy()
        r = self.cfg["robot"]
        vmax[GRIPPER_INDEX] = self.gripper.max_vel_rad_s(
            r["gripper_open_rad"], r["gripper_closed_rad"], vmax[GRIPPER_INDEX]
        )
        if self.jetson is not None:
            self._jetson_physics(vmax)
        else:
            step_lim = vmax * self.dt
            # PickPlaceEnv.step 과 같은 램프 (control.joint_rate_limit: per_joint | uniform, run_config 계약)
            self.cmd = self.cmd + rate_limited_delta(self.policy_target - self.cmd, step_lim, self.rate_limit_mode)
            ctrl = self.servo.apply(self.cmd, step_lim=step_lim)
            self.data.ctrl[self.act] = ctrl
            mujoco.mj_step(self.model, self.data, nstep=self.cfg["control"]["frame_skip"])
        self.steps += 1
        self._q_hist.append(self.joint_q())

        act_vec = (np.zeros(5, dtype=np.float64) if action_for_log is None
                   else np.asarray(action_for_log, dtype=np.float64).reshape(5))
        return self._after_physics_step(act_vec)

    def _jetson_physics(self, vmax: np.ndarray) -> None:
        """PC 1 주기(frame_skip 물리 스텝)를 Jetson 틱(control_hz)과 측정 갱신(publish_hz) 경계로 나눠 진행.
        틱·측정 위상은 에피소드 전체 물리 스텝 수로 이어진다 (50 Hz / 20 Hz → PC 주기당 틱 2~3회)."""
        J = self.jetson
        ts = float(self.model.opt.timestep)
        tick_n = max(1, int(round(1.0 / (J.control_hz * ts))))
        pub_n = max(1, int(round(1.0 / (J.publish_hz * ts))))
        lim = vmax * (tick_n * ts)
        servo_lim = lim
        if J.vel_scale != 1.0:               # W13 T3: 램프만 느리게, 서보 한계(ramp 모드 = 원래 램프 속도)는 그대로
            vmax = vmax.copy()
            vmax[:GRIPPER_INDEX] *= J.vel_scale
            lim = vmax * (tick_n * ts)
        if J.servo_speed == "write_speed":
            servo_lim = lim.copy()
            servo_lim[:GRIPPER_INDEX] = J.write_speed_rad_s * (tick_n * ts)
        n = int(self.cfg["control"]["frame_skip"])
        interp = J.tick_sync == "time_interp"
        if interp:
            # 목표 수신(PC 주기 시작) → Jetson 과 같은 함수로 새 보간 구간. 램프 계약(속도·uniform)은 정책 run_config.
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
                self.data.ctrl[self.act] = self.servo.apply(w, step_lim=servo_lim)
            chunk = min(tick_n - c % tick_n, pub_n - c % pub_n, n - done)
            mujoco.mj_step(self.model, self.data, nstep=chunk)
            done += chunk
            J.phys += chunk

    def _after_physics_step(self, action: np.ndarray, ik_err: float = 0.0):
        """PickPlaceEnv.step (env.py L315-360) 의 접촉·판정·보상·종료 로직을 그대로 재사용."""
        con = self._contacts()
        cpos, crot = self.cube_pos(), self.cube_rot()
        corners = bottom_corners(cpos, crot, self.half)
        margin = region_margin(corners, self.goal_xy, self.goal_half)
        clearance = float(corners[:, 2].min() - self.surface_z)
        q = self.joint_q()
        gripper_open = (not self.grip_closed_cmd) and q[GRIPPER_INDEX] > 0.6 * self.cfg["robot"]["gripper_open_rad"]
        facts = StepFacts(
            both_fingers_contact=con["fixed"] and con["moving"],
            cube_on_floor=con["floor"],
            bottom_clearance_m=clearance,
            robot_cube_contact=con["robot"],
            gripper_open=gripper_open,
            goal_margin_m=margin,
        )
        prev_drops = self.tracker.drops
        stage = self.tracker.update(facts, self.data.time)
        dropped_now = self.tracker.drops > prev_drops
        success = self.tracker.success
        tw = self.cfg["task"]["workspace_cube_xy"]
        out = (not (tw["x"][0] <= cpos[0] <= tw["x"][1] and tw["y"][0] <= cpos[1] <= tw["y"][1])
               or cpos[2] < self.surface_z - 0.01 or cpos[2] > 0.25)
        timeout = self.steps >= self.max_steps

        grasped = facts.both_fingers_contact
        lifted = grasped and not con["floor"] and clearance > self.tracker.lift_clearance
        disp = float(np.linalg.norm(cpos[:2] - self._prev_cube_xy))
        push = disp if (con["robot"] and not grasped) else 0.0
        self._prev_cube_xy = cpos[:2].copy()
        reward, terms = staged_reward({
            "grasp_point": self.kin.fk(q)["grasp_point"], "cube_pos": cpos, "goal_xy": self.goal_xy,
            "grasped": grasped, "lifted": lifted, "clearance": clearance, "on_floor": con["floor"],
            "inside_goal": margin >= 0.0, "released": (not con["robot"]) and gripper_open,
            "ever_lifted": self.tracker.ever_lifted,
            "hold_fraction": self.tracker.hold_elapsed / self.tracker.hold_time,
            "grip_closed_cmd": self.grip_closed_cmd,
            "gripper_open_frac": float(np.clip(q[GRIPPER_INDEX] / (0.6 * self.cfg["robot"]["gripper_open_rad"]), 0.0, 1.0)),
            "cube_yaw": self.cube_yaw(), "gripper_yaw": self.kin.fk(q)["gripper_yaw"],
            "push_displacement": push, "action": action, "success": success, "failure": out,
            "dropped_now": dropped_now, "goal_margin_m": margin,
        }, self.cfg["reward"], self.rew_variant)

        terminated = bool(success or out)
        truncated = bool(timeout and not terminated)
        reason = self.tracker.end_reason(out, timeout or terminated)
        obs = self._observe()
        info = self._info(success, out, reason)
        info.update({
            "reward_terms": terms, "stage": stage, "ik_error": ik_err, "goal_margin_m": margin,
            "both_fingers_contact": bool(grasped), "robot_cube_contact": bool(con["robot"]),
        })
        self._last_action = action
        return obs, reward, terminated, truncated, info


# ========================================================================= 프리셋
PRESETS: dict[str, dict[str, Any]] = {
    "ideal": {
        "name": "ideal",
        "plan_a": False,
        "deadband_rad": 0.0,
        "gravity_sag_rad": 0.0,
        "lag_steps": 0,
        "joint_delay_steps": 0,
        "joint_quantization_rad": 0.0,
        "close_time_s": None,
        "gripper_offset_rad": 0.0,
        "occlusion": "none",
        "bias_max_m": None,
        "noise_xy_m": 0.0,
        "noise_yaw_rad": 0.0,
        "delay_steps": 0,
        "dropout_prob": 0.0,
        "smoothing_alpha": 1.0,
        "max_jump_m": None,
        "workspace_xy": None,
    },
    "day1": {
        "name": "day1",
        "plan_a": False,
        "deadband_rad": 0.04,
        "gravity_sag_rad": 0.0,
        "lag_steps": 0,
        "joint_delay_steps": 0,
        "joint_quantization_rad": 0.0,
        "close_time_s": 1.2,
        "gripper_offset_rad": 0.0,
        "occlusion": "recommended",
        "bias_max_m": None,
        "noise_xy_m": 0.0003,
        "noise_yaw_rad": 0.0,
        "delay_steps": 0,
        "dropout_prob": 0.0,
        "smoothing_alpha": 0.6,
        "max_jump_m": 0.03,
        "workspace_xy": {"x": [0.18, 0.45], "y": [-0.13, 0.13]},
    },
    "day1_planA": {
        "name": "day1_planA",
        "plan_a": True,
        "deadband_rad": 0.04,
        "gravity_sag_rad": 0.0,
        "lag_steps": 0,
        "joint_delay_steps": 0,
        "joint_quantization_rad": 0.0,
        "close_time_s": 1.2,
        "gripper_offset_rad": 0.0,
        "occlusion": "recommended",
        "bias_max_m": None,
        "noise_xy_m": 0.0003,
        "noise_yaw_rad": 0.0,
        "delay_steps": 0,
        "dropout_prob": 0.0,
        "smoothing_alpha": 0.6,
        "max_jump_m": 0.03,
        "workspace_xy": {"x": [0.18, 0.45], "y": [-0.13, 0.13]},
    },
}

# 러너 보정 '전부 off' 단일 정의 (W1b). 이 설정이면 RealRunnerAdapter 의 팔/그리퍼 목표 = PolicyCore 목표,
# 관측 = PolicyCore 관측이어야 한다 (tests.test_adapter::test_AO1 이 강제). 안전 clip(max_target_jump_rad,
# joint_limit_margin_rad) 과 gripper_offset_rad(좌표 변환) 은 보정이 아니라 하드웨어 계약이므로 남긴다.
# 주의: tools/eval_horizontal_grasp.RAW_IDEAL_ADAPTER_OFF 는 V7 놓기 키(open_hold·release_latch·resight_guard)
# 이전에 만들어져 이 키들이 켜진 채였다 → '보정 off 러너 4~6/10' 오진의 원인. 새 진단은 이 상수를 쓴다.
ADAPTER_ALL_OFF: dict[str, Any] = {
    "grasp_roll_offset_rad": 0.0,
    "trim_ki": 0.0,
    "freeze_vision_dist_m": 0.0,
    "close_hold_q_rad": None,
    "gripper_open_boost_rad": 0.0,
    "approach_guard_z_m": 0.0,
    "target_smooth_alpha": 1.0,
    "max_arm_target_delta_rad": 0.0,
    "grasp_obs_remap_enabled": False,
    "grasp_obs_recenter_enabled": False,
    "grasp_roll_window_rad": 0.0,
    "open_hold_q_rad": None,
    "release_latch_enabled": False,
    "estimator_resight_guard": False,
    "floor_anti_windup_goal_z_m": None,
    "carry_max_z_m": 0.0,
    "carry_parallax_correction": False,
    "grasp_min_z_m": 0.0,
    "post_release_slew_rad": 0.0,
    "post_place_auto_ready": False,
    "recovery_enabled": False,
}

PLAN_A_OFF_OVERRIDES: dict[str, Any] = {
    "trim_ki": 0.0,
    "freeze_vision_dist_m": 0.0,
    "close_hold_q_rad": None,
    "grip_open_boost_rad": 0.0,
    "gripper_open_boost_rad": 0.0,
}

# 정책 캐시 (다중 시드/매트릭스 실행 속도 향상)
_POLICY_CACHE: dict[tuple[str, str], tuple[dict, Any]] = {}


def load_run_bundle(run: str | Path = "A_sym_v8", which: str = "best") -> tuple[dict, Any]:
    run_path = Path(run)
    run_dir = run_path if run_path.is_dir() else (ROOT / "runs" / str(run))
    key = (str(run_dir.resolve()), which)
    if key not in _POLICY_CACHE:
        cfg = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8"))
        model = load_policy(run_dir / f"policy_{which}.zip", cfg["training"]["algorithm"])
        _POLICY_CACHE[key] = (cfg, model)
    cfg, model = _POLICY_CACHE[key]
    return copy.deepcopy(cfg), model


def build_servo_preset(faults: dict[str, Any], call_hz: float):
    """faults['servo_preset'] → 실물 동정 서보 모델 (W7 tools/servo_models.py, 수치 단일 출처 real/config/servo_fit.yaml).
    call_hz: apply 호출 주기 (PC 경로 = 1/dt, Jetson 틱 경로 = control_hz). 키가 없으면 None (기존 ServoModel 경로)."""
    if not faults.get("servo_preset"):
        return None
    from tools.servo_models import make_servo_model
    return make_servo_model(str(faults["servo_preset"]), n=len(JOINT_NAMES), call_hz=float(call_hz),
                            dynamics=bool(faults.get("servo_dynamics", True)),
                            joint_delays=bool(faults.get("servo_joint_delays", True)))


def build_fault_components(faults: Optional[dict[str, Any]] = None, servo_call_hz: Optional[float] = None
                           ) -> tuple[ServoModel, GripperModel, CameraModel]:
    """servo_call_hz 를 주면 servo_preset 을 그 주기로 만든다. 없으면(기본) 기존 ServoModel (run_episode 는 로봇 dt 를
    안 뒤 build_servo_preset 으로 교체한다)."""
    f = copy.deepcopy(PRESETS["ideal"])
    if faults:
        f.update(faults)
    preset_servo = build_servo_preset(f, servo_call_hz) if servo_call_hz is not None else None
    if preset_servo is not None:
        servo = preset_servo
    else:
        servo = ServoModel(
            deadband_rad=f.get("deadband_rad", 0.0),
            gravity_sag_rad=f.get("gravity_sag_rad", 0.0),
            lag_steps=int(f.get("lag_steps", 0)),
            joint_delay_steps=int(f.get("joint_delay_steps", 0)),
            joint_quantization_rad=float(f.get("joint_quantization_rad", 0.0)),
        )
    gripper = GripperModel(
        close_time_s=f.get("close_time_s", None),
        offset_rad=float(f.get("gripper_offset_rad", 0.0)),
    )
    bias_max_override = f.get("bias_max_m", None)
    if bias_max_override is None and "bias_max_mm" in f and f["bias_max_mm"] is not None:
        bias_max_override = float(f["bias_max_mm"]) / 1000.0
    camera = CameraModel(
        occlusion=f.get("occlusion", "none"),
        bias_start_m=f.get("bias_start_m", None),
        loss_dist_m=f.get("loss_dist_m", None),
        bias_max_m=bias_max_override,
        bias_dir=f.get("bias_dir", None),
        bias_xy_m=tuple(f.get("bias_xy_m", (0.0, 0.0))),
        bias_yaw_rad=float(f.get("bias_yaw_rad", 0.0)),
        noise_xy_m=float(f.get("noise_xy_m", 0.0)),
        noise_yaw_rad=float(f.get("noise_yaw_rad", 0.0)),
        delay_steps=int(f.get("delay_steps", 0)),
        dropout_prob=float(f.get("dropout_prob", 0.0)),
        fold_yaw=bool(f.get("fold_yaw", True)),
        xy_offset_m=tuple(f.get("xy_offset_m", (0.0, 0.0))),
        workspace_xy=f.get("workspace_xy", None),
        max_jump_m=f.get("max_jump_m", None),
        smoothing_alpha=float(f.get("smoothing_alpha", 1.0)),
        occlusion_max_z_m=f.get("occlusion_max_z_m", None),
        occlusion_yaml_path=f.get("occlusion_yaml_path", None),
        lifted_parallax_calib=f.get("lifted_parallax_calib", None),
        lifted_parallax_ref_h=float(f.get("lifted_parallax_ref_h", 0.025)),
        inhand_height_bias_xy_m=tuple(f.get("inhand_height_bias_xy_m", (0.0, 0.0))),
        inhand_height_bias_z_m=tuple(f.get("inhand_height_bias_z_m", (0.015, 0.025))),
        inhand_lift_min_m=float(f.get("inhand_lift_min_m", 0.003)),
    )
    return servo, gripper, camera


def build_adapter_cfg(faults: Optional[dict[str, Any]] = None,
                      adapter_cfg: Optional[dict[str, Any]] = None,
                      run_cfg: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """real.yaml 의 runner 섹션을 기본으로 하여 plan_a 플래그 및 adapter_cfg 오버라이드 반영.
    run_cfg(정책 run_config)를 주면 실물 main() 과 같이 runner.by_approach.<approach> 블록을 먼저 고른다
    (policy_runner.select_runner_cfg — 실물·시뮬 공용 단일 경로). 프리셋(adapter_cfg)은 그 위에 덮는다."""
    base = copy.deepcopy(load_real_config()["runner"])
    if run_cfg is not None:
        _import_real_adapter()
        from policy_runner import select_runner_cfg  # noqa: E402
        base = select_runner_cfg(base, run_cfg)
    else:
        base.pop("by_approach", None)
    # CameraModel only injects 2D height parallax when lifted_parallax_calib is set.
    # Avoid applying inverse parallax to true 3D sim coordinates unless explicitly overridden.
    if (faults or {}).get("lifted_parallax_calib") is None:
        if adapter_cfg is None or "carry_parallax_correction" not in adapter_cfg:
            base["carry_parallax_correction"] = False
    plan_a = bool((faults or {}).get("plan_a", False))
    if adapter_cfg is None:
        if not plan_a:
            base.update(PLAN_A_OFF_OVERRIDES)
        return base
    out = deep_update(base, adapter_cfg)
    return out


def _import_real_adapter():
    real_dir = str(ROOT / "real")
    if real_dir not in sys.path:
        sys.path.insert(0, real_dir)
    from policy_runner import RealRunnerAdapter  # noqa: E402
    return RealRunnerAdapter


TRACE_HEADER = [
    "t", *[f"q_{n}" for n in JOINT_NAMES], "cube_visible", "cube_x", "cube_y",
    "cube_yaw", "est_x", "est_y", "est_z", "grasped_est",
    "a_dx", "a_dy", "a_dz", "a_dyaw", "a_grip", *[f"tgt_{n}" for n in JOINT_NAMES],
    "ik_error", "vision_frozen", "hold_close", "trim_lift", "trim_elbow",
]

TRACE_HEADER_EXTENDED = [
    *TRACE_HEADER,
    "trim_pan", "trim_wflex", "trim_wroll", "recovery_state", "recovery_count",
    "policy_a_grip", "release_latched", "hold_open", "release_state", "release_open_confirmed",
]


def run_episode(
    run: str | Path = "A_sym_v8",
    faults: Optional[dict[str, Any]] = None,
    adapter_cfg: Optional[dict[str, Any]] = None,
    start: Optional[Sequence[float]] = None,
    seed: int = 0,
    trace_path: Optional[str | Path] = None,
    max_steps: Optional[int] = None,
    which: str = "best",
    use_recovery: bool = False,
    extended_trace: Optional[bool] = None,
) -> dict[str, Any]:
    """결함 주입 시뮬레이션 1회 실행 후 고정 지표 딕셔너리 반환."""
    RealRunnerAdapter = _import_real_adapter()
    from policy_runner import runner_ready_pose  # noqa: E402
    cfg, model = load_run_bundle(run, which=which)
    f_dict = copy.deepcopy(PRESETS["ideal"])
    if faults:
        f_dict.update(faults)

    servo, gripper, camera = build_fault_components(f_dict)
    jetson = build_jetson_model(f_dict)
    rn_cfg = build_adapter_cfg(f_dict, adapter_cfg, run_cfg=cfg)

    robot = RealisticSimRobot(config=cfg, servo=servo, gripper=gripper, camera=camera, jetson=jetson)
    # W7 실물 동정 서보 (servo_preset 키가 있을 때만): 호출 주기 = Jetson 틱 또는 PC 주기(로봇 dt)
    preset_servo = build_servo_preset(f_dict, jetson.control_hz if jetson is not None else 1.0 / robot.dt)
    if preset_servo is not None:
        robot.servo = preset_servo
    options = None
    if start is not None:
        sx, sy = float(start[0]), float(start[1])
        syaw = float(start[2]) if len(start) >= 3 else 0.0
        options = {"cube_xy": [sx, sy], "cube_yaw": syaw}
    robot.reset(seed=seed, options=options)

    q_ready = runner_ready_pose(cfg, robot.kin, rn_cfg)
    if abs(float(rn_cfg.get("grasp_roll_offset_rad", 0.0) or 0.0)) > 1e-9:
        robot.data.qpos[robot.kin.qadr] = q_ready
        robot.data.qvel[robot.kin.dadr] = 0.0
        robot.cmd = q_ready.copy()
        robot.data.ctrl[robot.act] = q_ready
        mujoco.mj_forward(robot.model, robot.data)
        robot.servo.reset(robot.cmd)
        if robot.jetson is not None:
            robot.jetson.reset(robot.joint_q())
        robot._q_hist.clear()
        robot._q_hist.append(robot.joint_q().copy())
    core = PolicyCore(cfg, robot.kin, model)
    adapter = RealRunnerAdapter(core, robot.kin, q_ready, rn_cfg)
    if use_recovery:
        from real.recovery import RecoveryWrapper  # 지연 import (Wave 1 모듈 독립성 유지)
        runner_obj: Any = RecoveryWrapper(adapter, rn_cfg)
    else:
        runner_obj = adapter
    runner_obj.reset()

    rng = np.random.default_rng(int(seed) + 10007)
    n_limit = robot.max_steps if max_steps is None else int(max_steps)

    write_extended = bool(use_recovery) if extended_trace is None else bool(extended_trace)
    trace_file = None
    trace_writer = None
    if trace_path is not None:
        tp = Path(trace_path)
        tp.parent.mkdir(parents=True, exist_ok=True)
        trace_file = tp.open("w", newline="", encoding="utf-8")
        trace_writer = csv.writer(trace_file)
        trace_writer.writerow(TRACE_HEADER_EXTENDED if write_extended else TRACE_HEADER)

    start_xy = robot.cube_pos()[:2].copy()
    cube_push_mm = 0.0
    ever_grasped = False
    visible_count = 0
    total_steps = 0

    first_close_t: Optional[float] = None
    first_close_lost_vision: Optional[bool] = None
    first_close_empty: Optional[bool] = None
    first_grasp_success = False
    n_close_attempts = 0
    prev_closed_cmd = False
    attempt_active = False
    attempt_grasped = False
    pending_empty_retry = False
    retry_count = 0

    stall_time_s = 0.0
    cur_stall_s = 0.0
    max_stall_s = 0.0
    grasp_detect = float(cfg["robot"]["grasp_detect_rad"])

    recovery_count = 0
    recovery_triggers: list[str] = []

    info: dict[str, Any] = robot._info(False, False, "running")
    try:
        for _ in range(n_limit):
            t = float(robot.data.time)
            q_before = robot.joint_measure()
            q_meas_pol = q_before.copy()
            # raw_to_policy_q / policy_to_raw_q 경로를 그대로 밟아 실물과 동일한 클램프·점프 제한 적용
            q_raw_in = q_meas_pol.copy()
            q_raw_in[GRIPPER_INDEX] += adapter.grip_off
            q_pol_in = adapter.raw_to_policy_q(q_raw_in)

            gp = robot.kin.fk(q_pol_in)["grasp_point"]
            cube_pos = robot.cube_pos()
            cxy, cyaw = camera.measure(cube_pos[:2], robot.cube_yaw(), gp, rng=rng, cube_z=float(cube_pos[2]))
            if cxy is not None:
                visible_count += 1

            q_cmd_pol, q_target_pol, action, step_info, meta = runner_obj.step(t, q_pol_in, cxy, cyaw)
            if use_recovery:
                rc = int(meta.get("recovery_count", 0))
                trig = meta.get("recovery_trigger")
                if rc > recovery_count:
                    recovery_count = rc
                    if trig is not None:
                        recovery_triggers.append(str(trig))
                elif trig is not None and len(recovery_triggers) < recovery_count:
                    recovery_triggers.append(str(trig))
            q_cmd_raw = adapter.policy_to_raw_q(q_cmd_pol, q_meas_pol=q_pol_in)

            closed_cmd = bool(action[4] > 0.0)
            if closed_cmd and not prev_closed_cmd:
                n_close_attempts += 1
                attempt_active = True
                attempt_grasped = False
                if first_close_t is None:
                    first_close_t = t
                    first_close_lost_vision = (cxy is None)
                if pending_empty_retry:
                    retry_count += 1
                    pending_empty_retry = False

            if trace_writer is not None:
                e = step_info["cube_est"]
                qt = meta["q_trim"]
                row = [
                    round(t, 3), *np.round(q_pol_in, 4), int(cxy is not None),
                    *(np.round(cxy, 4) if cxy is not None else ["", ""]),
                    round(float(cyaw), 4) if cyaw is not None else "",
                    *np.round(e, 4), int(step_info["grasped_est"]), *np.round(action, 3),
                    *np.round(q_target_pol, 4), round(float(step_info["ik_error"]) * 1000.0, 2),
                    int(meta["vision_frozen"]), int(meta["hold_close"]),
                    round(float(qt[1]), 4), round(float(qt[2]), 4),
                ]
                if write_extended:
                    t0 = round(float(qt[0]), 4) if len(qt) > 0 else 0.0
                    t3 = round(float(qt[3]), 4) if len(qt) > 3 else 0.0
                    t4 = round(float(qt[4]), 4) if len(qt) > 4 else 0.0
                    row.extend([
                        t0, t3, t4,
                        str(meta.get("recovery_state", "POLICY")),
                        int(meta.get("recovery_count", 0)),
                        meta.get("policy_a_grip", float(action[4])),
                        int(bool(meta.get("release_latched", False))),
                        int(bool(meta.get("hold_open", False))),
                        meta.get("release_state", "recovery"),
                        int(bool(meta.get("release_open_confirmed", False))),
                    ])
                trace_writer.writerow(row)

            _, _, term, trunc, info = robot.step_q(
                q_cmd_raw,
                grip_closed_cmd=closed_cmd,
                action_for_log=action,
                is_raw=True,
                adapter_grip_offset=adapter.grip_off,
            )
            total_steps += 1
            q_after = robot.joint_measure()

            # 파지 전 큐브 최대 밀림 추적
            both_contact = bool(info.get("both_fingers_contact", False))
            if both_contact:
                ever_grasped = True
                attempt_grasped = True
                if n_close_attempts == 1:
                    first_grasp_success = True
            if not ever_grasped:
                disp_mm = float(np.linalg.norm(robot.cube_pos()[:2] - start_xy) * 1000.0)
                if disp_mm > cube_push_mm:
                    cube_push_mm = disp_mm

            # 빈 닫힘 후 재시도 판정
            if attempt_active:
                if (not closed_cmd) or (q_after[GRIPPER_INDEX] <= grasp_detect and not both_contact):
                    if not attempt_grasped and q_after[GRIPPER_INDEX] <= grasp_detect:
                        if n_close_attempts == 1 and first_close_empty is None:
                            first_close_empty = True
                        pending_empty_retry = True
                if not closed_cmd:
                    attempt_active = False
            if n_close_attempts == 1 and first_close_empty is None and both_contact:
                first_close_empty = False

            # 정지(stall) 판정: 정책/어댑터가 팔 이동을 지시했는데 실제 관절 이동 < 1 mrad
            arm_req = float(np.max(np.abs(q_cmd_pol[:5] - q_pol_in[:5])))
            arm_moved = float(np.max(np.abs(q_after[:5] - q_before[:5])))
            if arm_req > 0.005 and arm_moved < 1e-3:
                stall_time_s += robot.dt
                cur_stall_s += robot.dt
                if cur_stall_s > max_stall_s:
                    max_stall_s = cur_stall_s
            else:
                cur_stall_s = 0.0

            prev_closed_cmd = closed_cmd
            if term or trunc:
                break
    finally:
        if trace_file is not None:
            trace_file.close()
        robot.close()

    if n_close_attempts >= 1 and first_close_empty is None:
        first_close_empty = not first_grasp_success

    success = bool(info["is_success"])
    jet_stats = jetson.stats(float(info["sim_time"])) if jetson is not None else {}
    return {
        **jet_stats,
        "success": success,
        "end_reason": str(info["end_reason"]),
        "first_close_t": round(first_close_t, 3) if first_close_t is not None else None,
        "n_close_attempts": int(n_close_attempts),
        "first_grasp_success": bool(first_grasp_success),
        "cube_push_mm": round(cube_push_mm, 2),
        "stall_time_s": round(stall_time_s, 3),
        "max_stall_s": round(max_stall_s, 3),
        "retry_count": int(retry_count),
        "visible_fraction": round(visible_count / max(total_steps, 1), 4),
        "time_to_success_s": round(float(info["sim_time"]), 3) if success else None,
        "first_close_lost_vision": first_close_lost_vision,
        "first_close_empty": first_close_empty,
        "max_stage": int(info["max_stage"]),
        "drops": int(info["drops"]),
        "sim_time_s": round(float(info["sim_time"]), 3),
        "final_margin_mm": round(float(info.get("goal_margin_m", 0.0)) * 1000.0, 2),
        "seed": int(seed),
        "start_xy": [round(float(v), 4) for v in start_xy],
        "recovery_count": int(recovery_count) if use_recovery else 0,
        "recovery_triggers": list(recovery_triggers) if use_recovery else [],
    }


def check_parity(run: str | Path = "A_sym_v8", seed: int = 3, steps: int = 200) -> dict[str, float]:
    """V2 검증: ideal preset 경로의 obs·관절 목표·step_q 물리가 PickPlaceEnv.step 경로와 일치하는지 확인."""
    RealRunnerAdapter = _import_real_adapter()
    cfg, model = load_run_bundle(run)
    env = PickPlaceEnv(config=cfg)
    servo, gripper, camera = build_fault_components(PRESETS["ideal"])
    robot = RealisticSimRobot(config=cfg, servo=servo, gripper=gripper, camera=camera)

    obs_env, _ = env.reset(seed=seed)
    obs_rob, _ = robot.reset(seed=seed)
    q_ready = ready_pose(cfg, robot.kin)
    core = PolicyCore(cfg, robot.kin, model)
    rn_cfg = build_adapter_cfg(PRESETS["ideal"], None)
    adapter = RealRunnerAdapter(core, robot.kin, q_ready, rn_cfg)
    adapter.reset()

    max_obs_adapter = 0.0
    max_q_adapter = 0.0
    max_obs_stepq = float(np.max(np.abs(obs_rob - obs_env)))
    max_joint_stepq = 0.0
    for _ in range(steps):
        act_env, _ = model.predict(obs_env, deterministic=True)
        q_env_tgt, _ = env.action_to_joint_target(act_env, env.joint_q())

        # 1) check_runner_parity 와 같은 방식: env 의 (q, meas_xy, meas_yaw) 입력으로 adapter.step 경로 확인
        t = float(env.data.time)
        q_env_now = env.joint_q()
        c_env = env._obs_cache
        q_cmd, q_target, _, step_info, _ = adapter.step(t, q_env_now, c_env["meas_xy"], c_env["meas_yaw"])
        max_obs_adapter = max(max_obs_adapter, float(np.max(np.abs(step_info["obs"] - obs_env))))
        max_q_adapter = max(max_q_adapter, float(np.max(np.abs(q_target - q_env_tgt))))

        # 2) RealisticSimRobot.step_q 가 env.step 과 동일한 물리 궤적을 밟는지 확인
        obs_env, _, term_e, trunc_e, _ = env.step(act_env)
        obs_rob, _, term_r, trunc_r, _ = robot.step_q(
            q_env_tgt,
            grip_closed_cmd=bool(act_env[4] > 0.0),
            action_for_log=act_env,
        )
        max_obs_stepq = max(max_obs_stepq, float(np.max(np.abs(obs_rob - obs_env))))
        max_joint_stepq = max(max_joint_stepq, float(np.max(np.abs(robot.joint_q() - env.joint_q()))))
        if term_e or trunc_e or term_r or trunc_r:
            break

    env.close()
    robot.close()
    return {
        "max_obs_diff": max_obs_adapter,
        "max_q_diff": max_q_adapter,
        "max_stepq_obs_diff": max_obs_stepq,
        "max_stepq_joint_diff": max_joint_stepq,
    }


if __name__ == "__main__":
    p = check_parity()
    print("V2 parity:", p)
    res = run_episode(run="A_sym_v8", faults=PRESETS["ideal"], start=(0.303, 0.0, 0.05), seed=0)
    print("V1 sample (seed=0):", res)
