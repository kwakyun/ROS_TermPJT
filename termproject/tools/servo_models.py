"""실물형 서보 모델 ServoModelV2 와 프리셋 (docs/26 A1d, W7).

모델 (관절 j, 매 호출):
  - mode="snap"  : 기존 `tools/sim_faults.ServoModel` 과 같은 계산(대칭 불감대 → 넘으면 명령으로 딱 붙음).
                   대칭·하중 0 설정의 비트 동일성은 tests/test_servo_model.py 가 고정한다.
  - mode="play"  : 실측 동정 모델(유격 띠, play operator). 서보 위치는 띠
                       [cmd + lo_j(q), cmd + hi_j(q)],  lo_j = band_lo_j + k_j·τg_j(q),  hi_j = band_hi_j + k_j·τg_j(q)
                   안에 있으면 움직이지 않고, 밖이면 가장 가까운 띠 끝으로 (step_lim 이하로) 움직인다.
                   M1 방향성 유격 = (band_lo, band_hi) 상수, k = 0.
                   M2 하중 처짐   = band_lo = −w, band_hi = +w, k = 1/K_p (τg 는 MuJoCo 중력 일반화력, 정지 가정).
                   lo = hi = 0 이면 이상 서보(명령 그대로)이다. play 는 호출 주기와 무관하다(snap 은 step 크기에 의존).

피팅값의 단일 진실 공급원은 `real/config/servo_fit.yaml` 이다(이 파일에 수치를 하드코딩하지 않는다).
재피팅: `python -m tools.servo_identify --refit <새 로그...>`.

인터페이스 (W8 sim_faults·W10 env 연결용):
  make_servo_model(preset: str, n: int = 6, call_hz: float = 20.0, fit_path=None, dynamics=True) -> ServoModelV2
  obj.reset(q) ; obj.apply(cmd, step_lim=None, tau_g=None) -> ctrl
  ServoModel 과 같은 속성(joint_delay_steps, joint_quantization_rad, lag_steps, gravity_sag_rad)을 가져
  RealisticSimRobot(servo=...) 에 그대로 넣을 수 있다.
"""
from __future__ import annotations

import copy
import os
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SERVO_FIT_DEFAULT_PATH = ROOT / "real" / "config" / "servo_fit.yaml"
SERVO_FIT_ENV = "SERVO_FIT_PATH"   # 경로 seam: 설정되면 기본 servo_fit.yaml 대신 이 파일 (현장 재피팅 평가, tools/lab_decide)


def servo_fit_path() -> Path:
    """기본 servo_fit 경로 (호출 시점 해석): 환경변수 SERVO_FIT_PATH 가 있으면 그 경로, 없으면 real/config/servo_fit.yaml."""
    env = os.environ.get(SERVO_FIT_ENV)
    return Path(env) if env else SERVO_FIT_DEFAULT_PATH


SERVO_FIT_PATH = servo_fit_path()   # import 시점 값 (하위 호환; 경로 판단은 servo_fit_path() 를 쓸 것)
ROBOT_XML_PATH = ROOT / "models" / "robot.xml"

# 미측정 관절(pan, wrist_flex) 감도 프리셋: wrist_roll 반폭의 배수 (docs/26 §2 관문)
PRESET_UNMEASURED_SCALE: dict[str, float] = {
    "real_fit": 0.5,
    "real_fit_pan0": 0.0,
    "real_fit_pan_hi": 1.0,
}


class GravityModel:
    """MuJoCo 로봇 모델의 관절 중력 일반화력 τg(q) [N·m] (qvel = 0, qacc = 0, 접촉 없음).
    부호: 중력이 관절을 미는 방향(= −qfrc_bias). P 제어 처짐은 +k·τg 방향이다."""

    def __init__(self, xml_path: str | Path | None = None, n: int = 6) -> None:
        import mujoco  # 지연 import: snap 모드만 쓰는 경로는 mujoco 없이도 동작
        self._mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(xml_path or ROBOT_XML_PATH))
        self.data = mujoco.MjData(self.model)
        self.n = int(n)
        self._res = np.zeros(self.model.nv)

    def __call__(self, q: Sequence[float]) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        self.data.qpos[: self.n] = q[: self.n]
        self.data.qvel[:] = 0.0
        self._mj.mj_fwdPosition(self.model, self.data)
        self._mj.mj_rne(self.model, self.data, 0, self._res)
        return -self._res[: self.n].copy()

    def batch(self, Q: np.ndarray) -> np.ndarray:
        return np.stack([self(q) for q in np.asarray(Q, dtype=float)])


@dataclass
class ServoModelV2:
    """방향성·하중 의존 서보 모델. 필드 기본값 + mode='snap' = 기존 ServoModel 과 비트 동일."""
    mode: str = "snap"
    deadband_rad: float | Sequence[float] = 0.0          # snap 전용 (기존 의미)
    band_lo_rad: float | Sequence[float] = 0.0           # play: 띠 하단 오프셋 (cmd 기준) [rad]
    band_hi_rad: float | Sequence[float] = 0.0           # play: 띠 상단 오프셋 [rad]
    grav_k_rad_per_nm: float | Sequence[float] = 0.0     # play: 처짐 계수 1/K_p [rad/(N·m)]
    resp_tau_s: float | Sequence[float] = 0.0            # 서보 1차 응답 시정수 [s] (0 = 없음, 기존과 같음)
    call_dt_s: float = 0.05                              # apply 호출 주기 [s] (resp_tau_s 이산화용)
    gravity_sag_rad: float | Sequence[float] = 0.0
    lag_steps: int = 0
    joint_delay_steps: int = 0
    joint_quantization_rad: float = 0.0
    gravity_fn: Optional[Callable[[np.ndarray], np.ndarray]] = field(default=None, repr=False)
    name: str = ""
    lag_steps_by_joint: Optional[Sequence[int]] = None  # None preserves the legacy shared-delay path

    def __post_init__(self) -> None:
        if self.mode not in ("snap", "play"):
            raise ValueError(f"ServoModelV2.mode must be snap|play, got {self.mode!r}")
        self._cmd_queue: deque[np.ndarray] = deque()
        self._last_ctrl: Optional[np.ndarray] = None
        self._resp: Optional[np.ndarray] = None
        self._delay_origin: Optional[np.ndarray] = None
        if self.lag_steps_by_joint is not None:
            delays = np.asarray(self.lag_steps_by_joint, dtype=float)
            if (delays.ndim != 1 or not delays.size or not np.all(np.isfinite(delays))
                    or np.any(delays < 0) or np.any(delays != np.floor(delays))):
                raise ValueError("lag_steps_by_joint must be a nonempty vector of nonnegative integers")
            self.lag_steps_by_joint = tuple(int(v) for v in delays)

    def reset(self, q_init: np.ndarray) -> None:
        self._cmd_queue.clear()
        self._last_ctrl = np.asarray(q_init, dtype=float).copy()
        self._resp = self._last_ctrl.copy()
        self._delay_origin = self._last_ctrl.copy()

    def _as_vec(self, val: float | Sequence[float], n: int = 6) -> np.ndarray:
        arr = np.asarray(val, dtype=float)
        if arr.ndim == 0:
            return np.full(n, float(arr), dtype=float)
        if arr.shape != (n,):
            raise ValueError(f"Expected scalar or length-{n} vector, got {arr.shape}")
        return arr

    def band(self, n: int, q: Optional[np.ndarray] = None, tau_g: Optional[np.ndarray] = None
             ) -> tuple[np.ndarray, np.ndarray]:
        """현재 자세의 띠 (lo, hi) [rad]. tau_g 를 주면 그 값을, 아니면 gravity_fn(q) 를 쓴다."""
        lo = self._as_vec(self.band_lo_rad, n).copy()
        hi = self._as_vec(self.band_hi_rad, n).copy()
        k = self._as_vec(self.grav_k_rad_per_nm, n)
        if np.any(k != 0.0):
            if tau_g is None:
                if self.gravity_fn is None:
                    raise ValueError("grav_k_rad_per_nm != 0 needs gravity_fn or tau_g")
                tau_g = self.gravity_fn(np.asarray(q, dtype=float))
            off = k * np.asarray(tau_g, dtype=float)[:n]
            lo += off
            hi += off
        return lo, hi

    def apply(self, cmd: np.ndarray, step_lim: Optional[np.ndarray] = None,
              tau_g: Optional[np.ndarray] = None) -> np.ndarray:
        """ramped 목표 cmd 에 지연·불감대(또는 유격 띠)·중력 처짐을 적용한 실제 액추에이터 ctrl 반환."""
        cmd = np.asarray(cmd, dtype=float).copy()
        if self._last_ctrl is None:
            self._last_ctrl = cmd.copy()
        if self._delay_origin is None:
            self._delay_origin = self._last_ctrl.copy()

        # 1) 명령 전달 지연 (기존 ServoModel 과 같은 큐)
        if self.lag_steps_by_joint is not None:
            if len(self.lag_steps_by_joint) != len(cmd):
                raise ValueError("lag_steps_by_joint length must match the command vector")
            self._cmd_queue.append(cmd)
            while len(self._cmd_queue) > max(self.lag_steps_by_joint) + 1:
                self._cmd_queue.popleft()
            delayed = np.array([
                self._cmd_queue[-1 - delay][j] if delay < len(self._cmd_queue)
                else self._delay_origin[j]
                for j, delay in enumerate(self.lag_steps_by_joint)
            ])
        elif self.lag_steps > 0:
            self._cmd_queue.append(cmd)
            if len(self._cmd_queue) <= self.lag_steps:
                delayed = self._last_ctrl.copy()
            else:
                delayed = self._cmd_queue.popleft()
        else:
            delayed = cmd

        if self.mode == "snap":
            # 2) 기존 ServoModel 계산 그대로 (비트 동일)
            db = self._as_vec(self.deadband_rad, len(cmd))
            out = self._last_ctrl.copy()
            moved = np.abs(delayed - self._last_ctrl) >= db
            delta = delayed - self._last_ctrl
            if step_lim is not None:
                delta = np.clip(delta, -step_lim, step_lim)
            out[moved] = self._last_ctrl[moved] + delta[moved]
        else:
            # 2') play operator: 띠 안이면 유지, 밖이면 가까운 띠 끝으로
            lo, hi = self.band(len(cmd), q=self._last_ctrl, tau_g=tau_g)
            goal = np.minimum(np.maximum(self._last_ctrl, delayed + lo), delayed + hi)
            delta = goal - self._last_ctrl
            if step_lim is not None:
                delta = np.clip(delta, -step_lim, step_lim)
            out = self._last_ctrl + delta
        self._last_ctrl = out.copy()

        # 2'') 선택적 서보 1차 응답 (실측 τ; MuJoCo 위치 액추에이터는 수 ms 로 거의 즉시라 실물 응답을 여기서 준다)
        tau = self._as_vec(self.resp_tau_s, len(cmd))
        if np.any(tau > 0.0):
            if self._resp is None:
                self._resp = out.copy()
            a = np.where(tau > 0.0, 1.0 - np.exp(-float(self.call_dt_s) / np.maximum(tau, 1e-12)), 1.0)
            self._resp = self._resp + (out - self._resp) * a
            out = self._resp.copy()

        # 3) 선택적 고정 처짐 (기존 의미)
        sag = self._as_vec(self.gravity_sag_rad, len(cmd))
        return out - sag


# ========================================================================= 피팅값 → 프리셋
def load_servo_fit(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else servo_fit_path()
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def preset_params(preset: str, n: int = 6, fit: Optional[dict] = None,
                  fit_path: str | Path | None = None) -> dict[str, Any]:
    """servo_fit.yaml 의 채택 모델 → 프리셋 파라미터 dict (ServoModelV2 키, lag_s 포함).
    미측정 관절(measured=false, gripper 제외)은 반폭 = scale × wrist_roll 반폭, 대칭 띠.
    scale > 0 이면 처짐 계수 k 는 측정 관절 공통값(shared_k) 을 쓰고, scale = 0 이면 그 관절은 이상 서보다."""
    if preset not in PRESET_UNMEASURED_SCALE:
        raise KeyError(f"unknown servo preset {preset!r}; known: {sorted(PRESET_UNMEASURED_SCALE)} (+ 'ideal')")
    fit = copy.deepcopy(fit) if fit is not None else load_servo_fit(fit_path)
    names = list(fit["joints"])
    if len(names) != n:
        raise ValueError(f"servo_fit joints {len(names)} != n {n}")
    adopted = fit["adopted"]
    prm = fit["models"][adopted]["params"]
    lo = np.asarray(prm["band_lo_rad"], dtype=float).copy()
    hi = np.asarray(prm["band_hi_rad"], dtype=float).copy()
    k = np.asarray(prm["grav_k_rad_per_nm"], dtype=float).copy()
    measured = list(fit["measured"])
    scale = PRESET_UNMEASURED_SCALE[preset]
    ref = names.index(fit["unmeasured_reference_joint"])
    ref_w = 0.5 * float(hi[ref] - lo[ref])
    shared_k = float(fit["models"][adopted].get("shared_k_rad_per_nm", 0.0))
    for j, name in enumerate(names):
        if measured[j] or name == "gripper":
            continue
        lo[j], hi[j] = -scale * ref_w, scale * ref_w
        k[j] = shared_k if scale > 0.0 else 0.0
    tau = np.asarray(prm.get("resp_tau_s_by_joint", [0.0] * n), dtype=float).copy()
    tau_ref = float(prm.get("resp_tau_s", 0.0))
    for j, name in enumerate(names):
        if not measured[j] and name != "gripper":
            tau[j] = tau_ref                # 미측정 관절 응답 = 측정 관절(lift·elbow) 대표값
    gi = names.index("gripper")
    lo[gi] = hi[gi] = k[gi] = tau[gi] = 0.0  # 그리퍼는 GripperModel 소유 (단일 소유자)
    delays = list(prm.get("lag_s_by_joint", [float(prm.get("lag_s", 0.0))] * n))
    if len(delays) != n or not np.all(np.isfinite(delays)) or np.any(np.asarray(delays) < 0):
        raise ValueError("servo_fit lag_s_by_joint must match joints and contain finite nonnegative delays")
    delays[gi] = 0.0  # GripperModel owns gripper timing, including command delay.
    return {"mode": "play", "band_lo_rad": lo.tolist(), "band_hi_rad": hi.tolist(),
            "grav_k_rad_per_nm": k.tolist(), "lag_s": float(prm.get("lag_s", 0.0)), "resp_tau_s": tau.tolist(),
            "lag_s_by_joint": delays,
            "gravity_model": fit.get("gravity_model", "models/robot.xml"), "name": preset}


def make_servo_model(preset: str, n: int = 6, call_hz: float = 20.0,
                     fit_path: str | Path | None = None, dynamics: bool = True,
                     joint_delays: bool = True) -> ServoModelV2:
    """프리셋 이름 → ServoModelV2. 'ideal' = 불감대 0 (snap, 기존 ServoModel() 과 비트 동일).
    call_hz: apply 를 부르는 주기 (PC 경로 20, Jetson 틱 경로 control_hz). lag_s × call_hz → lag_steps.
    dynamics=False 면 전달 지연·1차 응답을 끈다. 기본값은 피팅된 관절별 지연이며,
    joint_delays=False 는 과거 공통 지연 모델의 결과를 명시적으로 재현할 때만 사용한다."""
    if preset == "ideal":
        return ServoModelV2(name="ideal")
    p = preset_params(preset, n=n, fit_path=fit_path)
    gpath = Path(p["gravity_model"])
    gpath = gpath if gpath.is_absolute() else ROOT / gpath
    k = np.asarray(p["grav_k_rad_per_nm"], dtype=float)
    gfn = GravityModel(gpath, n=n) if np.any(k != 0.0) else None
    lag = int(round(p["lag_s"] * float(call_hz))) if dynamics else 0
    tau = p["resp_tau_s"] if dynamics else 0.0
    delays = ([int(round(float(v) * float(call_hz))) for v in p["lag_s_by_joint"]]
              if dynamics and joint_delays else None)
    return ServoModelV2(mode="play", band_lo_rad=p["band_lo_rad"], band_hi_rad=p["band_hi_rad"],
                        grav_k_rad_per_nm=p["grav_k_rad_per_nm"], lag_steps=lag, resp_tau_s=tau,
                        lag_steps_by_joint=delays,
                        call_dt_s=1.0 / float(call_hz), gravity_fn=gfn, name=preset)


SERVO_PRESETS = ("ideal", *PRESET_UNMEASURED_SCALE.keys())
