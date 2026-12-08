"""Small Feetech servo interface adapted from the vendor driver."""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import yaml


@dataclass
class JointConfig:
    """Physical Arm Lite joint and communication settings."""

    joint_names: List[str]
    servo_id: Dict[str, int]
    sign: Dict[str, int]
    zero_offset_rad: Dict[str, float]
    limit_rad: Dict[str, Tuple[float, float]]
    max_vel_rad_s: Dict[str, float]
    device: str
    baudrate: int
    publish_hz: float
    control_hz: float
    heartbeat_hz: float
    ticks_per_rev: int
    center_tick: int
    servo_type: str
    write_speed: int = 550
    write_acceleration: int = 12
    # per_joint: 관절별 clip (기존) | uniform: ramp_uniform_joints 를 같은 비율로 축소(경로 방향 보존)
    ramp_mode: str = "per_joint"
    ramp_uniform_joints: Tuple[str, ...] = ()
    # 서보 불감대 보상 (W6). 기본 off → 서보에 쓰는 값 = 램프 명령 그대로 (기존 동작과 비트 동일).
    deadband_comp: "DeadbandCompConfig" = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.deadband_comp is None:
            self.deadband_comp = DeadbandCompConfig(db_rad=[0.0] * len(self.joint_names))


RAMP_MODES = ("per_joint", "uniform")

# ---------------------------------------------------------------------------------------------
# 서보 불감대 보상 (W6, docs/24 Phase 7 / W5 deadband 절 남은 길 (나))
#   이 함수들이 불감대 보상의 **단일 소유자**다. PC 러너 trim(real/policy_runner.py)과 같은 문제를 겨냥하므로
#   보상을 켜면 러너 trim 은 끈다 (agent/plan24/results/W6.md trim_decision).
#   시뮬(tools/sim_faults.py)은 이 모듈을 그대로 import 해서 Jetson 과 같은 위치(램프 뒤, 서보 앞)에 넣는다.
#   e = 램프 명령 - 최근 측정. 측정은 publish_hz(20 Hz) 로만 새로 들어오므로 meas_fresh 로 새 값인지 알린다.
#
#   off         : 출력 = 램프 명령.
#   inverse     : (A) 역보상. |e| > eps 이면 출력 = 명령 + sign(e)·db_j, |e| < release 이거나
#                 측정이 명령을 지나치면(부호 반전) 해제. 방향 제한 없음(대칭).
#   dither      : (B) 2-틱 디더. |e| > eps 이면 한 틱은 명령 + sign(e)·db_j, 다음 틱은 명령 (반복).
#   directional : (A') inverse 에 "램프 명령의 마지막 이동 방향 = sign(e)" 조건을 더한 것 (반대쪽 한계 순환 차단).
#   stall       : (C) 정지 확인 역보상. 새 측정에서 관절이 직전 새 측정 대비 move_eps 이상 움직이지 않았고,
#                 직전 새 측정 시점의 명령(= 서보가 한 측정 주기 이상 받고 있던 명령) 기준 |e_s| > eps 이며
#                 sign(e_s) = 램프 이동 방향인 표본이 stall_samples 번 이어질 때만 건다 (방금 바뀐 명령과 아직
#                 반응 전인 측정을 비교해 생기는 거짓 정지 차단). 해제는 부호 반전 /
#                 |e| < release / 보상 중에도 관절이 안 움직인 새 측정이 max_blocked_samples 번 이어짐(막힘: 접촉 등.
#                 이 경우 명령이 db/2 이상 바뀔 때까지 잠금 = 접촉에 계속 밀어붙이지 않음). 실제 불감대가 없으면 서보는 명령을 따라 움직이므로 정지 표본이 생기지 않아
#                 보상이 걸리지 않는다 → 불감대 추정이 틀려도(특히 0) 손해가 없다.
#   adaptive    : (C2) 적응 역-유격(backlash inverse). 출력 = 명령 + motion_dir·db_hat_j. db_hat_j 는 새 측정에서
#                 측정이 "한 측정 주기 전 명령(sample_cmd)"보다도 이동 방향으로 eps 넘게 뒤처지면 learn_up·뒤처짐만큼 늘고
#                 (불감대가 없으면 서보는 50 ms 전 명령을 이미 지났어야 함), 측정이 "현재 명령"을 이동 방향으로 eps 넘게
#                 앞서면 learn_down·앞선 양만큼 준다. 0 ≤ db_hat ≤ db_rad(상한).
#                 motion_dir 은 명령이 극값에서 rev_eps 넘게 되돌아갈 때만 바뀐다(미세 반전마다 2·db 뜀 방지).
#                 실제 불감대가 없으면 멈춤 표본이 없어 db_hat = 0 으로 남는다.
# ---------------------------------------------------------------------------------------------
DEADBAND_COMP_MODES = ("off", "inverse", "dither", "directional", "stall", "adaptive")


@dataclass
class DeadbandCompConfig:
    """불감대 보상 설정 (joints.yaml `deadband_comp`). db_rad 는 joint_names 순서."""

    mode: str = "off"
    db_rad: List[float] = None  # type: ignore[assignment]
    eps_rad: float = 0.004
    release_rad: float = 0.002
    move_eps_rad: float = 0.002        # stall: 새 측정 사이 이동이 이보다 작으면 '정지' (STS 1 tick ≈ 0.0015 rad)
    stall_samples: int = 1             # stall: 정지 표본 연속 횟수
    max_blocked_samples: int = 4       # stall: 보상 중 '안 움직인' 새 측정 연속 허용 횟수 (20 Hz 에서 0.2 s)
    learn_up: float = 0.5              # adaptive: 모자란 정지 잔차 반영 비율
    learn_down: float = 0.5            # adaptive: 지나침 반영 비율
    rev_eps_rad: float = 0.002         # adaptive: 이동 방향 반전 히스테리시스
    db_init_frac: float = 0.0          # adaptive: db_hat 초기값 = db_rad × 이 비율 (1 = 실측값으로 시작해 줄여 감)

    def __post_init__(self) -> None:
        if self.mode not in DEADBAND_COMP_MODES:
            raise ValueError(f"deadband_comp.mode must be one of {DEADBAND_COMP_MODES}, got {self.mode!r}")
        if self.db_rad is None:
            self.db_rad = []
        self.db_rad = [float(v) for v in self.db_rad]
        if any((not math.isfinite(v)) or v < 0.0 for v in self.db_rad):
            raise ValueError("deadband_comp.db_rad must be finite and >= 0")
        if not 0.0 <= self.db_init_frac <= 1.0:
            raise ValueError("deadband_comp.db_init_frac must be in [0, 1]")
        if not (self.eps_rad >= 0.0 and self.release_rad >= 0.0 and self.move_eps_rad >= 0.0):
            raise ValueError("deadband_comp eps_rad/release_rad/move_eps_rad must be >= 0")
        if self.stall_samples < 1 or self.max_blocked_samples < 1:
            raise ValueError("deadband_comp stall_samples/max_blocked_samples must be >= 1")


@dataclass(frozen=True)
class DeadbandCompState:
    """보상기 상태 (불변 객체; compute_deadband_comp 가 새 상태를 돌려준다)."""

    engaged: Tuple[int, ...]       # 관절별 -1/0/+1 (보상 중인 방향)
    phase: Tuple[int, ...]         # dither: 1 이면 직전 틱에 너머 명령을 보냄
    motion_dir: Tuple[int, ...]    # 램프 명령의 마지막 이동 방향
    last_cmd: Optional[Tuple[float, ...]] = None
    stall_count: Tuple[int, ...] = ()       # stall: 연속 정지 표본 수
    blocked_count: Tuple[int, ...] = ()     # stall: 보상 중 안 움직인 새 측정 연속 수
    lock_cmd: Tuple[Optional[float], ...] = ()   # stall: 막힘 잠금 시점의 명령 (None = 잠금 없음)
    last_meas: Optional[Tuple[float, ...]] = None  # stall: 직전 새 측정
    sample_cmd: Optional[Tuple[float, ...]] = None  # stall: 직전 새 측정 시점에 서보가 받고 있던 명령
    db_hat: Tuple[float, ...] = ()          # adaptive: 관절별 학습된 불감대(유격) [rad]
    cmd_extreme: Optional[Tuple[float, ...]] = None  # adaptive: 현재 이동 방향의 명령 극값


def new_deadband_comp_state(n: int, comp: Optional[DeadbandCompConfig] = None) -> DeadbandCompState:
    """초기 상태. 토크 ON·목표 리셋 때 새로 만든다. comp 를 주면 adaptive db_hat 을 db_rad × db_init_frac 로 시작."""
    z = tuple(0 for _ in range(n))
    if comp is not None and comp.mode == "adaptive" and len(comp.db_rad) == n:
        db0 = tuple(float(v) * float(comp.db_init_frac) for v in comp.db_rad)
    else:
        db0 = tuple(0.0 for _ in range(n))
    return DeadbandCompState(engaged=z, phase=z, motion_dir=z, last_cmd=None, stall_count=z,
                             blocked_count=z, lock_cmd=tuple(None for _ in range(n)), last_meas=None,
                             db_hat=db0, cmd_extreme=None)


def _sgn(x: float) -> int:
    return 1 if x > 0.0 else (-1 if x < 0.0 else 0)


def compute_deadband_comp(
    commanded: Sequence[float],
    measured: Sequence[float],
    state: DeadbandCompState,
    comp: DeadbandCompConfig,
    limits: Optional[Sequence[Tuple[float, float]]] = None,
    meas_fresh: bool = True,
) -> Tuple[List[float], DeadbandCompState]:
    """램프 명령(commanded)과 최근 측정(measured)으로 서보에 쓸 값과 다음 상태를 돌려준다 (순수 함수).

    db_j = 0 인 관절(예: 그리퍼)은 항상 통과. limits 를 주면 출력은 관절 한계 안으로 자른다.
    meas_fresh: 직전 호출 뒤 새로 읽은 측정이면 True (stall 모드의 정지 판정은 새 측정에서만 한다).
    """
    n = len(commanded)
    if len(measured) != n or len(state.engaged) != n:
        raise ValueError("commanded, measured and state lengths must match")
    cmd = [float(v) for v in commanded]
    if comp.mode == "off":
        return cmd, state
    if len(comp.db_rad) != n:
        raise ValueError("deadband_comp.db_rad length must match joints")

    engaged = list(state.engaged)
    phase = list(state.phase)
    motion = list(state.motion_dir)
    stall = list(state.stall_count) or [0] * n
    blocked = list(state.blocked_count) or [0] * n
    lock = list(state.lock_cmd) or [None] * n
    meas = [float(v) for v in measured]
    db_hat = list(state.db_hat) or [0.0] * n
    extreme = list(state.cmd_extreme) if state.cmd_extreme is not None else list(cmd)
    if comp.mode == "adaptive":
        # 방향 판정: 극값에서 rev_eps 넘게 되돌아갈 때만 반전 (motion 0 이면 첫 이동 방향)
        for j in range(n):
            if motion[j] >= 0 and cmd[j] >= extreme[j] or motion[j] <= 0 and cmd[j] <= extreme[j]:
                if motion[j] == 0 and abs(cmd[j] - extreme[j]) > comp.rev_eps_rad:
                    motion[j] = _sgn(cmd[j] - extreme[j])
                if motion[j] != 0:
                    extreme[j] = cmd[j]
            elif abs(cmd[j] - extreme[j]) > comp.rev_eps_rad:
                motion[j] = -motion[j]
                extreme[j] = cmd[j]
    elif state.last_cmd is not None:
        for j in range(n):
            d = _sgn(cmd[j] - state.last_cmd[j])
            if d != 0:
                motion[j] = d

    out = list(cmd)
    for j in range(n):
        db = comp.db_rad[j]
        if db <= 0.0:
            engaged[j] = 0
            phase[j] = 0
            continue
        e = cmd[j] - meas[j]
        s = _sgn(e)
        if comp.mode == "dither":
            engaged[j] = 0
            if phase[j] == 0 and abs(e) > comp.eps_rad:
                out[j] = cmd[j] + s * db
                phase[j] = 1
            else:
                phase[j] = 0
            continue
        if comp.mode == "adaptive":
            if meas_fresh and state.sample_cmd is not None and motion[j] != 0:
                lag = (state.sample_cmd[j] - meas[j]) * motion[j]   # + = 50 ms 전 명령보다도 뒤처짐
                lead = (meas[j] - cmd[j]) * motion[j]               # + = 현재 명령을 앞섬 (과보상)
                if lag > comp.eps_rad:
                    db_hat[j] += comp.learn_up * lag
                elif lead > comp.eps_rad:
                    db_hat[j] -= comp.learn_down * lead
                db_hat[j] = min(max(db_hat[j], 0.0), db)
            out[j] = cmd[j] + motion[j] * db_hat[j]
            engaged[j] = 1 if db_hat[j] > 0.0 else 0
            continue
        if comp.mode == "stall":
            if lock[j] is not None and abs(cmd[j] - lock[j]) > 0.5 * db:
                lock[j] = None
            if engaged[j] != 0 and (abs(e) < comp.release_rad or s != engaged[j]):
                engaged[j] = 0
            if meas_fresh:
                moved = state.last_meas is None or abs(meas[j] - state.last_meas[j]) > comp.move_eps_rad
                if engaged[j] == 0:
                    e_s = (state.sample_cmd[j] - meas[j]) if state.sample_cmd is not None else 0.0
                    if (not moved) and abs(e_s) > comp.eps_rad and _sgn(e_s) == motion[j] == s                             and lock[j] is None:
                        stall[j] += 1
                    else:
                        stall[j] = 0
                    if stall[j] >= comp.stall_samples:
                        engaged[j] = s
                        blocked[j] = 0
                        stall[j] = 0
                elif moved:
                    blocked[j] = 0
                else:
                    blocked[j] += 1
                    if blocked[j] > comp.max_blocked_samples:
                        engaged[j] = 0
                        lock[j] = cmd[j]
            out[j] = cmd[j] + engaged[j] * db
            continue
        # inverse / directional: 히스테리시스 (걸기 eps, 풀기 release 또는 부호 반전)
        if engaged[j] != 0 and (abs(e) < comp.release_rad or s != engaged[j]):
            engaged[j] = 0
        if engaged[j] == 0 and abs(e) > comp.eps_rad:
            if comp.mode == "inverse" or s == motion[j]:
                engaged[j] = s
        out[j] = cmd[j] + engaged[j] * db

    if limits is not None:
        out = [min(max(v, lo), hi) for v, (lo, hi) in zip(out, limits)]
    last_meas = tuple(meas) if meas_fresh else state.last_meas
    if meas_fresh:
        sample_cmd = state.last_cmd if state.last_cmd is not None else tuple(cmd)
    else:
        sample_cmd = state.sample_cmd
    return out, DeadbandCompState(
        engaged=tuple(engaged), phase=tuple(phase), motion_dir=tuple(motion), last_cmd=tuple(cmd),
        stall_count=tuple(stall), blocked_count=tuple(blocked), lock_cmd=tuple(lock), last_meas=last_meas,
        sample_cmd=sample_cmd, db_hat=tuple(db_hat), cmd_extreme=tuple(extreme),
    )


def deadband_comp_active(state: DeadbandCompState) -> bool:
    """보상이 걸려 있으면(서보에 쓴 값 ≠ 램프 명령) True → arm_io 가 heartbeat 를 기다리지 않고 매 틱 쓴다."""
    return any(state.engaged) or any(state.phase)


def load_deadband_comp(raw: Optional[dict], joint_names: Sequence[str]) -> DeadbandCompConfig:
    """joints.yaml `deadband_comp` 블록 → DeadbandCompConfig (키 없음 = off)."""
    raw = raw or {}
    db_map = raw.get("db_rad") or {}
    unknown = [k for k in db_map if k not in joint_names]
    if unknown:
        raise ValueError(f"deadband_comp.db_rad has unknown joints: {unknown}")
    return DeadbandCompConfig(
        mode="off" if raw.get("mode") in (None, False, "") else str(raw.get("mode")),  # YAML off → False
        db_rad=[float(db_map.get(n, 0.0)) for n in joint_names],
        eps_rad=float(raw.get("eps_rad", 0.004)),
        release_rad=float(raw.get("release_rad", 0.002)),
        move_eps_rad=float(raw.get("move_eps_rad", 0.002)),
        stall_samples=int(raw.get("stall_samples", 1)),
        max_blocked_samples=int(raw.get("max_blocked_samples", 4)),
        learn_up=float(raw.get("learn_up", 0.5)),
        learn_down=float(raw.get("learn_down", 0.5)),
        rev_eps_rad=float(raw.get("rev_eps_rad", 0.002)),
        db_init_frac=float(raw.get("db_init_frac", 0.0)),
    )


def load_joint_config(path: str) -> JointConfig:
    """Load joint and serial settings from joints.yaml."""
    with open(path, "r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}

    names = list(raw["joint_names"])
    feetech = raw.get("feetech") or {}
    servo_type = str(feetech.get("model", "sts")).lower()
    if "sts" in servo_type or "3215" in servo_type:
        servo_type = "sts"

    raw_write_speed = feetech.get("write_speed", 550)
    write_speed = max(
        50, min(4095, int(550 if raw_write_speed is None else raw_write_speed))
    )
    raw_write_accel = feetech.get("write_acceleration", 12)
    write_acceleration = max(
        0, min(254, int(12 if raw_write_accel is None else raw_write_accel))
    )

    ramp_mode = str(raw.get("ramp_mode", "per_joint") or "per_joint")
    if ramp_mode not in RAMP_MODES:
        raise ValueError(f"ramp_mode must be one of {RAMP_MODES}, got {ramp_mode!r}")
    raw_group = raw.get("ramp_uniform_joints")
    ramp_uniform_joints = tuple(names[:4] if raw_group is None else (str(n) for n in raw_group))
    unknown = [n for n in ramp_uniform_joints if n not in names]
    if unknown:
        raise ValueError(f"ramp_uniform_joints has unknown joints: {unknown}")

    return JointConfig(
        joint_names=names,
        servo_id={name: int(raw["servo_id"][name]) for name in names},
        sign={
            name: int((raw.get("sign") or {}).get(name, 1))
            for name in names
        },
        zero_offset_rad={
            name: float((raw.get("zero_offset_rad") or {}).get(name, 0.0))
            for name in names
        },
        limit_rad={
            name: (
                float((raw.get("limit_rad") or {})[name][0]),
                float((raw.get("limit_rad") or {})[name][1]),
            )
            for name in names
        },
        max_vel_rad_s={
            name: float((raw.get("max_vel_rad_s") or {}).get(name, 0.3))
            for name in names
        },
        device=str(raw.get("device", "/dev/ttyACM0")),
        baudrate=int(raw.get("baudrate", 1000000)),
        publish_hz=float(raw.get("publish_hz", 20.0)),
        control_hz=float(raw.get("control_hz", 30.0)),
        heartbeat_hz=float(raw.get("heartbeat_hz", 10.0)),
        ticks_per_rev=int(feetech.get("ticks_per_rev", 4096)),
        center_tick=int(feetech.get("center_tick", 2048)),
        servo_type=servo_type,
        write_speed=write_speed,
        write_acceleration=write_acceleration,
        ramp_mode=ramp_mode,
        ramp_uniform_joints=ramp_uniform_joints,
        deadband_comp=load_deadband_comp(raw.get("deadband_comp"), names),
    )


def validate_target(
    name: str,
    position: float,
    limits: Dict[str, Tuple[float, float]],
    tol: float,
) -> Tuple[str, float]:
    """Return (status, value); status is 'ok', 'clamped' or 'reject'."""
    lower, upper = limits[name]
    if not math.isfinite(position):
        return "reject", position
    if lower <= position <= upper:
        return "ok", position
    if lower - tol <= position <= upper + tol:
        return "clamped", min(max(position, lower), upper)
    return "reject", position


def compute_ramp_step(
    commanded: List[float],
    target: List[float],
    config: JointConfig,
) -> Tuple[List[float], bool]:
    """Compute one velocity-limited ramp step toward target."""
    if len(commanded) != len(config.joint_names) or len(target) != len(
        config.joint_names
    ):
        raise ValueError("commanded and target lengths must match joint_names")
    dt = 1.0 / config.control_hz
    differences = [goal - cur for goal, cur in zip(target, commanded)]
    max_steps = [config.max_vel_rad_s[name] * dt for name in config.joint_names]
    if config.ramp_mode == "uniform" and config.ramp_uniform_joints:
        # 팔 관절 묶음은 가장 많이 넘친 관절 비율로 함께 줄여 관절 사이 비율(=제어점 경로 방향)을 유지한다.
        group = [config.joint_names.index(n) for n in config.ramp_uniform_joints]
        scale = max(
            (abs(differences[i]) / max_steps[i] for i in group if max_steps[i] > 0.0),
            default=0.0,
        )
        if scale > 1.0:
            for i in group:
                differences[i] /= scale
    next_command: List[float] = []
    for index in range(len(config.joint_names)):
        max_step = max_steps[index]
        step = max(-max_step, min(max_step, differences[index]))
        next_command.append(commanded[index] + step)
    reached = all(
        abs(goal - cmd) <= 1.0e-9
        for goal, cmd in zip(target, next_command)
    )
    return next_command, reached


class FeetechBus:
    """Own the serial connection and convert radians to servo ticks."""

    def __init__(self, config: JointConfig) -> None:
        self.config = config
        try:
            from vassar_feetech_servo_sdk import ServoController
        except ImportError as exc:
            raise RuntimeError(
                "vassar_feetech_servo_sdk가 없습니다. "
                "'pip install vassar-feetech-servo-sdk'를 실행하세요."
            ) from exc

        self._controller = ServoController(
            servo_ids=[
                config.servo_id[name] for name in config.joint_names
            ],
            servo_type=config.servo_type,
            port=config.device,
            baudrate=config.baudrate,
        )
        try:
            self._controller.connect()
        except Exception:
            # connect() 도중 포트가 열린 뒤 예외가 나도 정리를 시도한다.
            try:
                self._controller.disconnect()
            except Exception:
                pass
            self._controller = None
            raise

    def close(self) -> None:
        """Close the SDK connection."""
        if self._controller is not None:
            self._controller.disconnect()
            self._controller = None

    def rad_to_tick(self, name: str, radians: float) -> int:
        """Convert one ROS joint angle to a servo encoder tick."""
        shifted = (
            (radians - self.config.zero_offset_rad[name])
            * self.config.sign[name]
        )
        return int(
            round(
                self.config.center_tick
                + shifted
                * self.config.ticks_per_rev
                / (2.0 * math.pi)
            )
        )

    def tick_to_rad(self, name: str, tick: int) -> float:
        """Convert one servo encoder tick to a ROS joint angle."""
        shifted = (
            (tick - self.config.center_tick)
            * (2.0 * math.pi)
            / self.config.ticks_per_rev
        )
        return (
            shifted * self.config.sign[name]
            + self.config.zero_offset_rad[name]
        )

    def read_positions(self) -> List[float]:
        """Read all servo positions in joint_names order."""
        ticks = self._controller.read_all_positions()
        positions = []
        for name in self.config.joint_names:
            servo_id = self.config.servo_id[name]
            if servo_id not in ticks:
                raise RuntimeError(f"servo id {servo_id}의 응답이 없습니다.")
            positions.append(
                self.tick_to_rad(name, int(ticks[servo_id]))
            )
        return positions

    def write_positions(
        self,
        positions: List[float],
        speed: int,
        acceleration: int,
    ) -> None:
        """Write one complete target vector to all servos."""
        command = {
            self.config.servo_id[name]: self.rad_to_tick(name, radians)
            for name, radians in zip(self.config.joint_names, positions)
        }
        result = self._controller.write_position(
            command,
            speed=speed,
            acceleration=acceleration,
        )
        if isinstance(result, dict):
            failures = [
                servo_id for servo_id, ok in result.items() if not ok
            ]
            if failures:
                raise RuntimeError(f"servo write 실패: ids={failures}")

    def enable_torque_at_current_pose(
        self, speed: int, acceleration: int
    ) -> List[float]:
        """Stage fresh measured goals on every servo before enabling torque."""
        positions = self.read_positions()
        packet = self._controller.packet_handler
        command = {
            self.config.servo_id[name]: self.rad_to_tick(name, position)
            for name, position in zip(self.config.joint_names, positions)
        }
        try:
            for servo_id, target in command.items():
                mode, comm, error = packet.read1ByteTxRx(servo_id, 33)
                if comm != 0 or error != 0 or mode != 0:
                    raise RuntimeError(f"servo {servo_id}: position mode 확인 실패")
                torque, comm, error = packet.read1ByteTxRx(servo_id, 40)
                if comm != 0 or error != 0 or torque != 0:
                    raise RuntimeError(f"servo {servo_id}: torque OFF 확인 실패")
                if not 0 <= target <= 4095:
                    raise ValueError(f"servo {servo_id}: 현재 자세 tick 범위 오류")

            # SDK write_position() enables torque before writing the goals.
            # Its low-level WritePosEx() only writes goal/speed/acceleration.
            for servo_id, target in command.items():
                comm, error = packet.WritePosEx(
                    servo_id, target, speed, acceleration
                )
                if comm != 0 or error != 0:
                    raise RuntimeError(f"servo {servo_id}: 현재 자세 목표 기록 실패")

            # Every servo now has its current pose as the stored target.
            for servo_id in command:
                comm, error = packet.write1ByteTxRx(servo_id, 40, 1)
                if comm != 0 or error != 0:
                    raise RuntimeError(f"servo {servo_id}: torque ON 실패")
        except Exception:
            try:
                self.disable_torque()
            except Exception:
                pass
            raise
        return positions

    def disable_torque(self) -> None:
        """Release every servo torque."""
        self._controller.disable_all_servos()
