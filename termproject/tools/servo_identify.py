"""실물 로그 기반 서보 모델 동정 (docs/26 A1: A1a 데이터셋 → A1b 중력 토크 → A1c 피팅·홀드아웃 → servo_fit.yaml).

재생 경로 (12/07 실측 당시 실물 경로와 같은 순서):
  PC 송신 명령 u (로그 tgt + trim, 측정 ±max_target_jump, 관절 한계 clip; 20 Hz)
  → 전달 지연 D (관절별 피팅, 송신·측정 지연 합)
  → Jetson 램프 (로그 당시 control_hz, max_vel_rad_s; 램프 상태 = 직전 쓰기값)
  → 서보 띠 모델 (tools/servo_models.ServoModelV2 와 같은 계산; step_lim = 램프 1틱)
  → 서보 1차 응답 τ (관절별 피팅) → 20 Hz 측정 q 예측 (개루프, 측정을 되먹이지 않음).

비교 모델: ideal(띠 0), day2(snap 대칭 [0.015,0.030,0.040,0.015,0.015]), M1 방향성 유격(lo, hi), M2 하중 처짐(k=1/K_p, w=τ_s/K_p).
모든 모델은 같은 D·τ 격자에서 피팅한다(공정 비교).

실행:
  python -m tools.servo_identify                       # 기본 데이터셋으로 피팅 → reports/servo_fit/, real/config/servo_fit.yaml
  python -m tools.servo_identify --refit logs/real/servo_step_<새>.csv logs/real/<새 주행>.csv
  python -m tools.servo_identify --selftest
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.servo_models import (GravityModel, ServoModelV2, SERVO_FIT_DEFAULT_PATH,  # noqa: E402
                                PRESET_UNMEASURED_SCALE)

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ARM = 5
REPORT_DIR = ROOT / "reports" / "servo_fit"
LOG_DIR = ROOT / "logs" / "real"
DAY2_DB = [0.015, 0.030, 0.040, 0.015, 0.015, 0.0]       # tools/sim_faults joint_db_day2 (W6 servo_model)
MEAS_TICK_RAD = 2.0 * np.pi / 4096.0                       # STS3215 엔코더 1 tick
MOVE_THRESH = 0.0015                                       # 표본 간 이동 판정 (≈ 1 tick)

# 로그 당시 Jetson 경로 (git 383f48b/fe61ca4 joints.yaml·arm_io.py). 11/30 은 ROS_PNU 경로라 저장소에 없음 → 같은 값 가정.
JETSON_1207 = {"control_hz": 30.0, "max_vel_rad_s": [0.35, 0.35, 0.35, 0.45, 0.55, 0.60],
               "write_speed": 3000, "write_acc": 30, "max_target_jump_rad": 0.35,
               "source": "git 383f48b joints.yaml control_hz 30, arm_io WRITE_SPEED 3000 / WRITE_ACCELERATION 30"}
JETSON_1130 = dict(JETSON_1207, source="가정: 12/07 과 같음 (11/30 Jetson 코드는 저장소 밖)")

DEFAULT_STEP_LOGS = ["servo_step_20261207_210220.csv"]
DEFAULT_FIT_LOGS = ["20261130_214814_trial1.csv", "20261130_215457_trial2.csv",
                    "20261207_211216_trial2.csv", "20261207_211449_trial1.csv",
                    "20261207_213600_trial1.csv", "20261207_214253_trial1.csv",
                    "20261207_215300_trial1.csv"]
DEFAULT_HOLDOUT_LOGS = ["20261207_211051_trial1.csv",   # R1-A#1 (trim 끔, gp_z 38.2 mm 하강 정지) — 반드시 홀드아웃
                        "20261207_212325_trial1.csv",   # R1-B#2
                        "20261207_220050_trial1.csv"]   # R1-C#4 (파지·들기·운반)
R1A1_LOG = "20261207_211051_trial1.csv"
R1A1_PLATEAU_T = (5.0, 29.0)
# arm_io 한계 (joints.yaml limit_rad, 12/07 이후 불변) 와 메시지 거부 허용치
ARM_IO_LIMITS = np.array([[-1.91986, 1.91986], [-1.74533, 1.74533], [-1.69, 1.69], [-1.65806, 1.65806],
                          [-2.74385, 2.84121], [-0.174533, 1.74533]])
REJECT_TOL = {"20261207_220050_trial1.csv": 0.02}   # R1-C#4 부터 LIMIT_CLAMP_TOL_RAD 0.02 + 러너 한계 마진
# 동정용 자유공간 마스크 (free_space_mask)
Z_CONTACT = 0.020
BLOCK_RAD = 0.12
BLOCK_PRE_S, BLOCK_POST_S = 0.25, 1.0
MIN_CHUNK_S = 2.0
JOINT_EXCLUDE_BY_PREFIX = {"20261130": [4]}   # 11/30 wrist_roll: EEPROM 한계 9틱으로 명령 무시 (구 docs/22(→ docs/27 §1.2) A4)
DRIVE_ROWS_NOMINAL = 600.0                                 # 주행 로그 30 s × 20 Hz (구간 가중 = 행 수 / 600)
STEP_WEIGHT = 3.0                                          # docs/26 §8: 계단 시험 우선 가중 (주행 로그 3개 분량)
_STEP_WEIGHT: list[float] = [STEP_WEIGHT]                  # --step-weight (0 = 계단은 평가만, 피팅은 주행 로그만)
TOL_REL = 0.10                                             # 불확실성: 비용 ≤ (1+TOL) × 최소 인 격자 범위

# 피팅 격자
D_GRID = np.round(np.arange(0.0, 0.651, 0.025), 4)
TAU_GRID = np.array([0.02, 0.04, 0.07, 0.10, 0.15, 0.22, 0.30])
LO_GRID = np.round(np.arange(-0.05, 0.0501, 0.005), 4)
HI_GRID = np.round(np.arange(-0.05, 0.1201, 0.005), 4)
K_GRID = np.round(np.arange(0.0, 0.2001, 0.01), 4)
W_GRID = np.round(np.arange(0.0, 0.0601, 0.0025), 4)


# ========================================================================= A1a 데이터셋
@dataclass
class Segment:
    """관절 하나 또는 여러 관절의 재생 단위. t (N,), u (N,6) 송신 명령, q (N,6) 측정, active 관절 목록."""
    name: str
    role: str                  # step | fit | holdout | refit
    t: np.ndarray
    u: np.ndarray
    q: np.ndarray
    joints: list[int]
    jetson: dict
    r0: np.ndarray             # 램프 초기 상태 (직전 쓰기값)
    trim: Optional[np.ndarray] = None
    tgt: Optional[np.ndarray] = None
    tau_g: Optional[np.ndarray] = None   # (N,6) 측정 자세 중력 일반화력
    meta: dict = field(default_factory=dict)


def _f(v: str) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def jetson_for(name: str) -> dict:
    return JETSON_1130 if name.startswith("20261130") else JETSON_1207


def joint_ranges() -> np.ndarray:
    import mujoco
    from pickplace.env import DEFAULT_MODEL
    m = mujoco.MjModel.from_xml_path(str(DEFAULT_MODEL))
    jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES]
    return m.jnt_range[jid].copy()


def load_drive_log(path: Path, role: str, jetson: Optional[dict] = None, ranges: Optional[np.ndarray] = None
                   ) -> Segment:
    """주행 로그 → 송신 명령 재구성. real/policy_runner.py: 로그 tgt_* = q_target(trim 전),
    송신 q_cmd = q_target + q_trim(팔 0..4) → policy_to_raw_q: 관절 한계 clip, 측정 ±max_target_jump clip."""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    jet = jetson or jetson_for(path.name)
    t = np.array([_f(r["t"]) for r in rows])
    q = np.array([[_f(r[f"q_{n}"]) for n in JOINT_NAMES] for r in rows])
    tgt = np.array([[_f(r[f"tgt_{n}"]) for n in JOINT_NAMES] for r in rows])
    trim = np.zeros((len(rows), ARM))
    keys = {"trim_pan": 0, "trim_lift": 1, "trim_elbow": 2, "trim_wflex": 3, "trim_wroll": 4}
    for k, j in keys.items():
        if k in rows[0]:
            trim[:, j] = [_f(r.get(k)) for r in rows]
    u = tgt.copy()
    u[:, :ARM] += trim
    if ranges is not None:
        u = np.clip(u, ranges[:, 0], ranges[:, 1])
    jmp = float(jet["max_target_jump_rad"])
    u[:, :ARM] = np.clip(u[:, :ARM], q[:, :ARM] - jmp, q[:, :ARM] + jmp)
    # Jetson arm_io 메시지 전체 거부 재현 (구 docs/22(→ docs/27 §3) §5.3): 팔 관절 하나라도 joints.yaml 한계 + tol 밖이면 이전 목표 유지.
    # 모델 한계(wrist_flex 1.6580627) > arm_io 한계(1.65806) 라 한계 clip 된 명령은 R1-C#4 이전에는 거부됐다.
    tol = REJECT_TOL.get(path.name, jet.get("reject_tol", 0.0))
    rej = np.any((u[:, :ARM] < ARM_IO_LIMITS[:ARM, 0] - tol - 1e-12)
                 | (u[:, :ARM] > ARM_IO_LIMITS[:ARM, 1] + tol + 1e-12), axis=1)
    u_eff = u.copy()
    for i in range(len(u)):
        if rej[i]:
            u_eff[i] = u_eff[i - 1] if i > 0 else q[0]
    grasped = np.array([_f(r.get("grasped_est")) > 0.5 or _f(r.get("hold_close")) > 0.5 for r in rows])
    return Segment(name=path.name, role=role, t=t - t[0], u=u_eff, q=q, joints=list(range(ARM)), jetson=jet,
                   r0=q[0].copy(), trim=trim, tgt=tgt,
                   meta={"rows": len(rows), "has_trim_cols": "trim_lift" in rows[0], "rejected": rej,
                         "grasped": grasped, "reject_tol": tol})


def free_space_mask(s: Segment) -> tuple[np.ndarray, dict]:
    """서보 동정용 표본 마스크 (모델과 무관하게 미리 고정, 모든 모델에 같은 마스크).
    제외: 파지·닫힘 대기(큐브 하중·접촉), 측정 gp_z < Z_CONTACT (바닥·큐브 접촉 영역),
    막힘 max|u−q|(lift, elbow) > BLOCK_RAD (접촉으로 막힘: 계단 시험 최대 띠 0.08 rad + 램프 지연보다 큼),
    막힘 전 BLOCK_PRE_S, 후 BLOCK_POST_S 확장."""
    z = gp_z(s.q)
    contact = z < Z_CONTACT
    grasp = s.meta.get("grasped", np.zeros(len(s.t), bool))
    blocked = np.max(np.abs(s.u[:, 1:3] - s.q[:, 1:3]), axis=1) > BLOCK_RAD
    bad = contact | grasp | blocked
    ext = bad.copy()
    for i in np.where(bad)[0]:
        ext |= (s.t >= s.t[i] - BLOCK_PRE_S) & (s.t <= s.t[i] + BLOCK_POST_S)
    info = {"contact": int(contact.sum()), "grasped": int(grasp.sum()), "blocked": int(blocked.sum()),
            "excluded": int(ext.sum()), "rejected": int(np.sum(s.meta.get("rejected", 0)))}
    return ~ext, info


def split_chunks(s: Segment, mask: np.ndarray, min_s: float = MIN_CHUNK_S) -> list[Segment]:
    """마스크 참 연속 구간 → 재생 단위. 램프 초기 상태 = 직전 표본의 유효 명령(막힘 중 램프는 목표에 도달)."""
    out = []
    i, n = 0, len(s.t)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n and mask[j]:
            j += 1
        if s.t[j - 1] - s.t[i] >= min_s:
            sl = slice(i, j)
            r0 = (s.u[i - 1] if i > 0 else s.q[i]).copy()
            out.append(Segment(name=s.name if (i == 0 and j == n) else f"{s.name}@{s.t[i]:.2f}-{s.t[j - 1]:.2f}",
                               role=s.role, t=s.t[sl] - s.t[i], u=s.u[sl], q=s.q[sl], joints=s.joints,
                               jetson=s.jetson, r0=r0, trim=None if s.trim is None else s.trim[sl],
                               tgt=None if s.tgt is None else s.tgt[sl],
                               meta={"parent": s.name, "t0": float(s.t[i]), "rows": j - i}))
        i = j
    return out


def load_step_log(path: Path, role: str = "step", jetson: Optional[dict] = None) -> list[Segment]:
    """servo_step_test CSV → 관절별 연속 구간. settle 행 cmd = 기준 자세 q_base, step 행 cmd = q_before + delta.
    시험 관절 외 관절의 명령은 기록되지 않으므로 시험 관절만 평가한다(다른 관절은 측정 자세로 τg 계산에만 쓴다)."""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    jet = jetson or jetson_for(path.name)
    segs: list[Segment] = []
    order: list[str] = []
    for r in rows:
        if not order or order[-1] != r["joint"]:
            order.append(r["joint"])
    for jn in order:
        rr = [r for r in rows if r["joint"] == jn]
        j = JOINT_NAMES.index(jn)
        t = np.array([_f(r["t"]) for r in rr])
        q = np.array([[_f(r[f"q_{n}"]) for n in JOINT_NAMES] for r in rr])
        u = q.copy()                                     # 비시험 관절: 측정값으로 채움 (평가 안 함)
        u[:, j] = [_f(r["cmd_rad"]) for r in rr]
        r0 = q[0].copy()
        r0[j] = u[0, j]                                  # 직전 settle 명령 = 램프 상태
        segs.append(Segment(name=f"{path.name}:{jn}", role=role, t=t - t[0], u=u, q=q, joints=[j],
                            jetson=jet, r0=r0, meta={"rows": len(rr), "step_joint": jn}))
    return segs


def attach_gravity(segs: Sequence[Segment], gm: GravityModel) -> None:
    for s in segs:
        s.tau_g = gm.batch(s.q)


def dataset_table(segs: Sequence[Segment]) -> list[dict]:
    """A1a 요약 표: 회차·관절별 (표본 수, 명령 범위, 이동 표본 비율, |명령−측정| 평균, trim 사용, τg 범위)."""
    out = []
    for s in segs:
        dq = np.abs(np.diff(s.q, axis=0))
        for j in s.joints:
            out.append({
                "segment": s.name, "role": s.role, "joint": JOINT_NAMES[j], "n": len(s.t),
                "dur_s": round(float(s.t[-1]), 2), "jetson_hz": s.jetson["control_hz"],
                "u_min": round(float(s.u[:, j].min()), 4), "u_max": round(float(s.u[:, j].max()), 4),
                "q_min": round(float(s.q[:, j].min()), 4), "q_max": round(float(s.q[:, j].max()), 4),
                "moving_frac": round(float(np.mean(dq[:, j] >= MOVE_THRESH)), 3),
                "mean_abs_u_minus_q": round(float(np.mean(np.abs(s.u[:, j] - s.q[:, j]))), 4),
                "trim_nonzero_frac": (round(float(np.mean(np.abs(s.trim[:, j]) > 1e-6)), 3)
                                      if s.trim is not None and j < ARM else 0.0),
                "tau_g_min": round(float(s.tau_g[:, j].min()), 3) if s.tau_g is not None else None,
                "tau_g_max": round(float(s.tau_g[:, j].max()), 3) if s.tau_g is not None else None,
            })
    return out


def build_dataset(step_logs: Sequence[str], fit_logs: Sequence[str], holdout_logs: Sequence[str],
                  refit_logs: Sequence[str] = ()) -> list[Segment]:
    ranges = joint_ranges()
    segs: list[Segment] = []
    drives: list[Segment] = []
    for name in step_logs:
        segs += load_step_log(_resolve(name), "step")
    for name in fit_logs:
        drives.append(load_drive_log(_resolve(name), "fit", ranges=ranges))
    for name in holdout_logs:
        drives.append(load_drive_log(_resolve(name), "holdout", ranges=ranges))
    for name in refit_logs:
        p = _resolve(name)
        if p.name.startswith("servo_step"):
            segs += load_step_log(p, "step", jetson=current_jetson())
        else:
            drives.append(load_drive_log(p, "fit", jetson=current_jetson(), ranges=ranges))
    MASK_INFO.clear()
    # 11/30: wrist_roll EEPROM 각도 한계 9틱(구 docs/22(→ docs/27 §1.2) A4, 12/07 재기록 전) → 명령 무시, 그 관절은 동정에서 제외
    for d in drives:
        mask, info = free_space_mask(d)
        ch = split_chunks(d, mask)
        for c in ch:
            excl = JOINT_EXCLUDE_BY_PREFIX.get(d.name[:8], [])
            c.joints = [j for j in c.joints if j not in excl]
        info.update({"rows": len(d.t), "chunks": len(ch), "chunk_rows": int(sum(len(c.t) for c in ch)),
                     "role": d.role, "reject_tol": d.meta["reject_tol"]})
        MASK_INFO[d.name] = info
        segs += ch
    attach_gravity(segs, GravityModel(ROOT / "models" / "robot.xml"))
    return segs


MASK_INFO: dict[str, dict] = {}


JOINTS_CONFIG_PATH = ROOT / "jetson_ws" / "src" / "termproject_hw" / "config" / "joints.yaml"
_JOINTS_CONFIG: list[Path] = [JOINTS_CONFIG_PATH]   # --joints-config 로 바뀜 (재생에 쓰는 Jetson 설정의 단일 seam)


def joints_config_copy(src: Path, overrides: str) -> Path:
    """joints.yaml 사본(임시 파일)에 키만 덮어쓴다. 키: control_hz, write_speed, write_acceleration (feetech 아래)."""
    import tempfile
    jy = yaml.safe_load(Path(src).read_text(encoding="utf-8"))
    for kv in [x for x in overrides.split(",") if x]:
        k, v = kv.split("=", 1)
        if k == "control_hz":
            jy["control_hz"] = float(v)
        elif k in ("write_speed", "write_acceleration"):
            jy.setdefault("feetech", {})[k] = int(v)
        else:
            raise ValueError(f"unknown joints override key {k!r} (control_hz | write_speed | write_acceleration)")
    fd, path = tempfile.mkstemp(prefix="joints_replay_", suffix=".yaml")
    with open(fd, "w", encoding="utf-8") as f:
        yaml.safe_dump(jy, f, allow_unicode=True, sort_keys=False)
    return Path(path)


def current_jetson(joints_config: Optional[Path] = None) -> dict:
    """새(실습 당일) 로그용 Jetson 재생 설정: joints.yaml(기본 패키지 원본, --joints-config 로 로그 당시 사본)의
    control_hz·max_vel 과 feetech write_speed·write_acceleration. 재생이 쓰는 값은 control_hz·max_vel·max_target_jump 이고
    write_speed·가속도는 기록용이다(둘 다 램프 속도보다 빨라 묶이지 않으며 가속도 효과는 1차 τ 가 흡수)."""
    path = Path(joints_config or _JOINTS_CONFIG[0])
    jy = yaml.safe_load(path.read_text(encoding="utf-8"))
    rcfg = yaml.safe_load((ROOT / "real/config/real.yaml").read_text(encoding="utf-8"))
    fe = jy.get("feetech") or {}
    return {"control_hz": float(jy["control_hz"]),
            "max_vel_rad_s": [float(jy["max_vel_rad_s"][n]) for n in JOINT_NAMES],
            "write_speed": fe.get("write_speed"), "write_acc": fe.get("write_acceleration"),
            "max_target_jump_rad": float(rcfg["runner"]["max_target_jump_rad"]),
            "reject_tol": 0.02,
            "source": f"{path.name} / real.yaml (arm_io LIMIT_CLAMP_TOL_RAD 0.02)"}


def _resolve(name: str) -> Path:
    p = Path(name)
    if p.exists():
        return p
    if (LOG_DIR / name).exists():
        return LOG_DIR / name
    if (ROOT / name).exists():
        return ROOT / name
    raise FileNotFoundError(name)


# ========================================================================= 재생 시뮬레이터 (후보 P 개 벡터화)
SUB = 2      # Jetson 틱당 서보 1차 응답 적분 단계


def _tick_tables(s: Segment, d_values: np.ndarray):
    hz = float(s.jetson["control_hz"])
    dtj = 1.0 / hz
    n_ticks = int(np.floor(s.t[-1] / dtj)) + 2
    tick_t = dtj * np.arange(n_ticks)
    # 지연 D 별 틱 → 로그 행 인덱스 (-1 = 아직 명령 없음 → r0 유지)
    pd = float(s.meta.get("path_delay_s", 0.0))   # 계단 측정 경로 지연 (--step-path-delay, 서보 D 와 분리)
    idx = np.stack([np.searchsorted(s.t, tick_t - d - pd + 1e-9, side="right") - 1 for d in d_values])
    # 측정 자세 τg: 틱 시각 이전 마지막 행
    gidx = np.clip(np.searchsorted(s.t, tick_t + 1e-9, side="right") - 1, 0, len(s.t) - 1)
    # 표본 → 적분 단계 인덱스
    dts = dtj / SUB
    samp = np.clip(np.round(s.t / dts).astype(int), 0, n_ticks * SUB - 1)
    return dtj, n_ticks, idx, gidx, samp


def simulate_joint(s: Segment, j: int, D: np.ndarray, tau: np.ndarray, *, mode: str,
                   lo: Optional[np.ndarray] = None, hi: Optional[np.ndarray] = None,
                   k: Optional[np.ndarray] = None, db: Optional[np.ndarray] = None,
                   return_traj: bool = False):
    """관절 j 개루프 재생. 후보 P 개(D, tau, lo/hi/k 또는 db 길이 P)를 한 번에. 반환: SSE (P,) [, 예측 (N,P)]."""
    D = np.asarray(D, float)
    P = len(D)
    d_vals, d_sel = np.unique(D, return_inverse=True)
    dtj, n_ticks, idx, gidx, samp = _tick_tables(s, d_vals)
    vmax = float(s.jetson["max_vel_rad_s"][j]) * dtj
    a = 1.0 - np.exp(-(dtj / SUB) / np.asarray(tau, float))
    u = s.u[:, j]
    g = s.tau_g[:, j] if s.tau_g is not None else np.zeros(len(s.t))
    r = np.full(P, float(s.r0[j]))
    p = np.full(P, float(s.q[0, j]))
    qs = np.full(P, float(s.q[0, j]))
    lo = np.zeros(P) if lo is None else np.asarray(lo, float)
    hi = np.zeros(P) if hi is None else np.asarray(hi, float)
    k = np.zeros(P) if k is None else np.asarray(k, float)
    # 표본 → 단계 매핑 (단계별로 SSE 누적)
    order = np.argsort(samp, kind="stable")
    samp_sorted = samp[order]
    ptr = 0
    sse = np.zeros(P)
    traj = np.zeros((len(s.t), P)) if return_traj else None
    qmeas = s.q[:, j]
    step = 0
    for i in range(n_ticks):
        ii = idx[d_sel, i]
        tgt = np.where(ii >= 0, u[np.maximum(ii, 0)], s.r0[j])
        r = r + np.clip(tgt - r, -vmax, vmax)
        if mode == "snap":
            dlt = np.clip(r - p, -vmax, vmax)
            p = np.where(np.abs(r - p) >= db, p + dlt, p)
        else:
            off = k * g[gidx[i]]
            goal = np.minimum(np.maximum(p, r + lo + off), r + hi + off)
            p = p + np.clip(goal - p, -vmax, vmax)
        for _ in range(SUB):
            while ptr < len(samp_sorted) and samp_sorted[ptr] == step:
                kk = order[ptr]
                e = qs - qmeas[kk]
                sse += e * e
                if traj is not None:
                    traj[kk] = qs
                ptr += 1
            qs = qs + (p - qs) * a
            step += 1
    while ptr < len(samp_sorted):          # 끝 표본
        kk = order[ptr]
        e = qs - qmeas[kk]
        sse += e * e
        if traj is not None:
            traj[kk] = qs
        ptr += 1
    return (sse, traj) if return_traj else sse


# ========================================================================= A1c 피팅
MODELS = ("ideal", "day2", "M1", "M2")


def _candidates(model: str, j: int, D=D_GRID, TAU=TAU_GRID, LO=LO_GRID, HI=HI_GRID, K=K_GRID, W=W_GRID):
    """모델별 후보 격자 → dict of arrays (P,)."""
    if model == "ideal":
        Dg, Tg = np.meshgrid(D, TAU, indexing="ij")
        return {"D": Dg.ravel(), "tau": Tg.ravel()}
    if model == "day2":
        Dg, Tg = np.meshgrid(D, TAU, indexing="ij")
        return {"D": Dg.ravel(), "tau": Tg.ravel(), "db": np.full(Dg.size, DAY2_DB[j])}
    if model == "M1":
        Dg, Tg, Lg, Hg = np.meshgrid(D, TAU, LO, HI, indexing="ij")
        m = Hg >= Lg
        return {"D": Dg[m], "tau": Tg[m], "lo": Lg[m], "hi": Hg[m]}
    if model == "M2":
        Dg, Tg, Kg, Wg = np.meshgrid(D, TAU, K, W, indexing="ij")
        return {"D": Dg.ravel(), "tau": Tg.ravel(), "k": Kg.ravel(), "lo": -Wg.ravel(), "hi": Wg.ravel()}
    raise KeyError(model)


def _sim_kwargs(model: str, c: dict) -> dict:
    if model == "day2":
        return {"mode": "snap", "db": c["db"]}
    if model == "ideal":
        return {"mode": "play"}
    return {"mode": "play", "lo": c["lo"], "hi": c["hi"], "k": c.get("k")}


def cost_for(segs: Sequence[Segment], j: int, model: str, c: dict, roles=("step", "fit")) -> np.ndarray:
    """가중 평균 MSE (P,). 계단 구간 STEP_WEIGHT, 주행 로그 1."""
    tot = np.zeros(len(c["D"]))
    wsum = 0.0
    for s in segs:
        if s.role not in roles or j not in s.joints:
            continue
        w = _STEP_WEIGHT[0] if s.role == "step" else len(s.t) / DRIVE_ROWS_NOMINAL
        if w <= 0.0:
            continue
        sse = simulate_joint(s, j, c["D"], c["tau"], **_sim_kwargs(model, c))
        tot += w * sse / len(s.t)
        wsum += w
    return tot / max(wsum, 1e-12)


def _refine_grid(model: str, best: dict) -> dict:
    """1단계 최적점 주변 미세 격자."""
    def around(v, step, n=3, lo=None, hi=None):
        g = v + step * np.arange(-n, n + 1)
        if lo is not None:
            g = g[g >= lo - 1e-12]
        if hi is not None:
            g = g[g <= hi + 1e-12]
        return np.round(g, 5)
    D = around(best["D"], 0.0125, 2, 0.0)
    TAU = around(best["tau"], 0.01, 2, 0.01)
    if model in ("ideal", "day2"):
        return _candidates(model, best["j"], D=D, TAU=TAU)
    if model == "M1":
        return _candidates(model, best["j"], D=D, TAU=TAU, LO=around(best["lo"], 0.0025, 2),
                           HI=around(best["hi"], 0.0025, 2))
    return _candidates(model, best["j"], D=D, TAU=TAU, K=around(best["k"], 0.005, 2, 0.0),
                       W=around(best["hi"], 0.00125, 2, 0.0))


def fit_joint(segs: Sequence[Segment], j: int, model: str) -> dict:
    c = _candidates(model, j)
    cost = cost_for(segs, j, model, c)
    i = int(np.argmin(cost))
    best = {kk: float(v[i]) for kk, v in c.items()}
    best["j"] = j
    # 불확실성: 1단계 전체 격자에서 비용 ≤ (1+TOL)·최소 인 범위
    ok = cost <= (1.0 + TOL_REL) * cost[i]
    unc = {kk: [float(v[ok].min()), float(v[ok].max())] for kk, v in c.items() if kk not in ("db",)}
    profile = None
    if model == "M2":     # k 프로파일 (공유 k 결정용): k 별 최소 비용
        ks = np.unique(c["k"])
        profile = {"k": ks.tolist(), "cost": [float(cost[c["k"] == kv].min()) for kv in ks]}
    c2 = _refine_grid(model, best)
    cost2 = cost_for(segs, j, model, c2)
    i2 = int(np.argmin(cost2))
    if cost2[i2] <= cost[i]:
        best = {kk: float(v[i2]) for kk, v in c2.items()}
        best["j"] = j
        best_cost = float(cost2[i2])
    else:
        best_cost = float(cost[i])
    best.pop("db", None)
    return {"params": best, "cost": best_cost, "uncertainty": unc, "k_profile": profile}


# ========================================================================= 평가 (ServoModelV2 실제 클래스로 재생)
def model_from_params(model: str, P: dict[int, dict]) -> tuple[ServoModelV2, np.ndarray, np.ndarray]:
    """관절별 피팅값 → ServoModelV2 (전달 지연은 재생기가 관절별로 처리) + D, tau 벡터."""
    D = np.zeros(6)
    tau = np.full(6, 0.05)
    lo = np.zeros(6)
    hi = np.zeros(6)
    k = np.zeros(6)
    for j, p in P.items():
        D[j], tau[j] = p["D"], p["tau"]
        lo[j], hi[j], k[j] = p.get("lo", 0.0), p.get("hi", 0.0), p.get("k", 0.0)
    if model == "day2":
        sm = ServoModelV2(mode="snap", deadband_rad=list(DAY2_DB))
    else:
        sm = ServoModelV2(mode="play", band_lo_rad=lo.tolist(), band_hi_rad=hi.tolist(),
                          grav_k_rad_per_nm=k.tolist())
    return sm, D, tau


def replay_v2(s: Segment, sm: ServoModelV2, D: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """ServoModelV2.apply 로 전 관절 개루프 재생 → 예측 q (N,6). 비활성 관절은 측정값 그대로."""
    hz = float(s.jetson["control_hz"])
    dtj = 1.0 / hz
    n_ticks = int(np.floor(s.t[-1] / dtj)) + 2
    vmax = np.asarray(s.jetson["max_vel_rad_s"], float) * dtj
    a = 1.0 - np.exp(-(dtj / SUB) / tau)
    dts = dtj / SUB
    samp = np.clip(np.round(s.t / dts).astype(int), 0, n_ticks * SUB - 1)
    r = s.r0.astype(float).copy()
    sm.reset(s.q[0].copy())
    qs = s.q[0].astype(float).copy()
    pred = s.q.astype(float).copy()
    by_step: dict[int, list[int]] = {}
    for kk, st in enumerate(samp):
        by_step.setdefault(int(st), []).append(kk)
    step = 0
    for i in range(n_ticks):
        tt = i * dtj
        ii = np.searchsorted(s.t, tt - D - float(s.meta.get("path_delay_s", 0.0)) + 1e-9, side="right") - 1
        tgt = np.where(ii >= 0, s.u[np.maximum(ii, 0), np.arange(6)], s.r0)
        r = r + np.clip(tgt - r, -vmax, vmax)
        gi = int(np.clip(np.searchsorted(s.t, tt + 1e-9, side="right") - 1, 0, len(s.t) - 1))
        p = sm.apply(r, step_lim=vmax, tau_g=s.tau_g[gi] if s.tau_g is not None else None)
        for _ in range(SUB):
            for kk in by_step.get(step, []):
                pred[kk, s.joints] = qs[s.joints]
            qs = qs + (p - qs) * a
            step += 1
    for st, ks in by_step.items():
        if st >= step:
            for kk in ks:
                pred[kk, s.joints] = qs[s.joints]
    return pred


def metrics(s: Segment, pred: np.ndarray) -> dict:
    out = {}
    dm = np.abs(np.diff(s.q, axis=0)) >= MOVE_THRESH
    dp = np.abs(np.diff(pred, axis=0)) >= MOVE_THRESH
    for j in s.joints:
        e = pred[:, j] - s.q[:, j]
        out[JOINT_NAMES[j]] = {"rmse": float(np.sqrt(np.mean(e * e))), "sse": float(np.sum(e * e)), "n": int(len(e)),
                               "move_agree": float(np.mean(dm[:, j] == dp[:, j])), "n_diff": int(len(dm))}
    return out


_KIN = None


def gp_z(Q: np.ndarray) -> np.ndarray:
    global _KIN
    if _KIN is None:
        from pickplace.env import DEFAULT_MODEL
        from pickplace.kinematics import ArmKinematics
        _KIN = ArmKinematics(DEFAULT_MODEL)
    return np.array([_KIN.fk(q)["grasp_point"][2] for q in Q])


def r1a1_stop(s: Segment, pred: np.ndarray) -> dict:
    m = (s.t >= R1A1_PLATEAU_T[0]) & (s.t <= R1A1_PLATEAU_T[1])
    zm = float(np.median(gp_z(s.q[m])))
    zp = float(np.median(gp_z(pred[m])))
    zt = float(np.median(gp_z(s.u[m])))
    return {"meas_mm": round(1000 * zm, 2), "pred_mm": round(1000 * zp, 2), "cmd_mm": round(1000 * zt, 2),
            "err_mm": round(1000 * (zp - zm), 2)}


# ========================================================================= 파이프라인
def run_fit(segs: list[Segment], fit_joints: Sequence[int] = range(ARM)) -> dict:
    res: dict[str, dict[int, dict]] = {m: {} for m in MODELS}
    for j in fit_joints:
        for model in MODELS:
            r = fit_joint(segs, j, model)
            res[model][j] = r
            p = r["params"]
            print(f"[fit] {JOINT_NAMES[j]:13s} {model:5s} cost {r['cost']:.3e} "
                  + " ".join(f"{kk}={v:.4g}" for kk, v in p.items() if kk != "j"), flush=True)
    return res


def evaluate(segs: list[Segment], fits: dict) -> dict:
    ev: dict[str, Any] = {}
    for model in MODELS:
        P = {j: r["params"] for j, r in fits[model].items()}
        sm, D, tau = model_from_params(model, P)
        per_seg = {}
        for s in segs:
            pred = replay_v2(s, sm, D, tau)
            per_seg[s.name] = {"role": s.role, "metrics": metrics(s, pred)}
            if s.name == R1A1_LOG:
                per_seg[s.name]["r1a1_stop"] = r1a1_stop(s, pred)
        ev[model] = per_seg
    return ev


def pooled(ev: dict, model: str, role: str, joint: str) -> dict:
    """역할(role) 구간의 관절 RMSE (표본 가중: 전 구간 SSE 합 / 표본 수), 이동 일치율 (표본 가중)."""
    r = [v["metrics"][joint] for v in ev[model].values() if v["role"] == role and joint in v["metrics"]]
    if not r:
        return {"rmse": None, "move_agree": None, "n": 0}
    n = sum(x["n"] for x in r)
    nd = sum(x["n_diff"] for x in r)
    return {"rmse": float(np.sqrt(sum(x["sse"] for x in r) / n)),
            "move_agree": float(sum(x["move_agree"] * x["n_diff"] for x in r) / max(nd, 1)), "n": n}


def shared_k(fits: dict, joints=(1, 2)) -> float:
    """M2 k 프로파일을 관절별 최소 비용으로 정규화해 합한 최소점 (같은 STS3215 → 같은 K_p 가정 검정)."""
    prof = [fits["M2"][j]["k_profile"] for j in joints]
    ks = np.asarray(prof[0]["k"])
    tot = sum(np.asarray(p["cost"]) / min(p["cost"]) for p in prof)
    return float(ks[int(np.argmin(tot))])


def write_outputs(segs, fits, ev, adopted: str, out_yaml: Path, report_dir: Path, sources: dict) -> dict:
    report_dir.mkdir(parents=True, exist_ok=True)
    # A1a 표
    tbl = dataset_table(segs)
    with open(report_dir / "dataset.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tbl[0].keys()))
        w.writeheader()
        w.writerows(tbl)
    # 비교 표
    comp = {}
    for model in MODELS:
        comp[model] = {}
        for role in ("step", "fit", "holdout"):
            comp[model][role] = {JOINT_NAMES[j]: pooled(ev, model, role, JOINT_NAMES[j]) for j in range(ARM)}
    r1 = {m: ev[m].get(R1A1_LOG, {}).get("r1a1_stop") for m in MODELS}
    gate = {}
    for jn in ("shoulder_lift", "elbow_flex"):
        d2 = comp["day2"]["holdout"][jn]["rmse"]
        ad = comp[adopted]["holdout"][jn]["rmse"]
        gate[jn] = {"day2_rmse": d2, "adopted_rmse": ad, "reduction": (1.0 - ad / d2) if (d2 and ad is not None) else None}
    gate["r1a1_stop_err_mm"] = r1[adopted]["err_mm"] if r1[adopted] else None
    gate["pass_rmse"] = all(gate[jn]["reduction"] is not None and gate[jn]["reduction"] >= 0.30
                            for jn in ("shoulder_lift", "elbow_flex"))
    gate["pass_r1a1"] = gate["r1a1_stop_err_mm"] is not None and abs(gate["r1a1_stop_err_mm"]) <= 8.0

    def jvec(model, key, default=0.0):
        return [round(float(fits[model][j]["params"].get(key, default)), 5) if j in fits[model] else default
                for j in range(6)]

    sk = shared_k(fits) if "M2" in fits and 1 in fits["M2"] and 2 in fits["M2"] else 0.0
    models_out = {}
    for model in ("M1", "M2"):
        D = jvec(model, "D")
        models_out[model] = {
            "params": {"band_lo_rad": jvec(model, "lo"), "band_hi_rad": jvec(model, "hi"),
                       "grav_k_rad_per_nm": jvec(model, "k"), "lag_s_by_joint": D,
                       "lag_s": round(float(np.mean([D[j] for j in (1, 2)])), 4),
                       "resp_tau_s_by_joint": jvec(model, "tau", 0.05),
                       "resp_tau_s": round(float(np.mean([jvec(model, "tau", 0.05)[j] for j in (1, 2)])), 4)},
            "uncertainty": {JOINT_NAMES[j]: {kk: [round(a, 5), round(b, 5)] for kk, (a, b) in
                                             fits[model][j]["uncertainty"].items()} for j in fits[model]},
        }
    models_out["M2"]["shared_k_rad_per_nm"] = round(sk, 5)
    models_out["M1"]["shared_k_rad_per_nm"] = 0.0
    measured = [False] * 6
    for s in segs:
        if s.role == "step":
            measured[s.joints[0]] = True
    fit_yaml = {
        "schema": "servo_fit/v1",
        "fitted_on": _dt.date.today().isoformat(),
        "tool": "tools/servo_identify.py",
        "note": ("ServoModelV2 play 띠: q ∈ [cmd + lo + k·τg(q), cmd + hi + k·τg(q)]. "
                 "measured=false 관절은 프리셋에서 wrist_roll 반폭 × {0, 0.5, 1} 로 대체한다(tools/servo_models.preset_params)."),
        "joints": JOINT_NAMES,
        "measured": measured,
        "unmeasured_reference_joint": "wrist_roll",
        "unmeasured_scale": dict(PRESET_UNMEASURED_SCALE),
        "gravity_model": "models/robot.xml",
        "adopted": adopted,
        "models": models_out,
        "sources": sources,
        "gate": _round(gate),
        "step_rmse_rad": _round({m: {JOINT_NAMES[j]: comp[m]["step"][JOINT_NAMES[j]]["rmse"] for j in range(ARM)
                                     if comp[m]["step"][JOINT_NAMES[j]]["rmse"] is not None} for m in MODELS}),
    }
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text("# 자동 생성: python -m tools.servo_identify (손으로 고치지 말고 재피팅할 것)\n"
                        + yaml.safe_dump(fit_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")
    report = {"comparison": _round(comp), "r1a1_stop": r1, "gate": _round(gate), "mask": _round(MASK_INFO),
              "fits": {m: {JOINT_NAMES[j]: _round({"params": r["params"], "cost": r["cost"],
                                                   "uncertainty": r["uncertainty"]})
                           for j, r in fits[m].items()} for m in MODELS},
              "m2_k_profile": {JOINT_NAMES[j]: fits["M2"][j]["k_profile"] for j in fits["M2"]},
              "per_segment": _round({m: ev[m] for m in MODELS})}
    (report_dir / "fit_report.yaml").write_text(yaml.safe_dump(report, sort_keys=False, allow_unicode=True),
                                                encoding="utf-8")
    return report


def _round(x, nd=5):
    if isinstance(x, dict):
        return {k: _round(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, nd) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), nd)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x




def cross_validate(report_dir: Path, joints: Sequence[int] = (1, 2)) -> int:
    """주행 로그 10개(자유공간 구간이 있는 것)를 하나씩 빼고 나머지(계단 + 주행 9개)로 피팅 → 뺀 로그 예측.
    고정 홀드아웃(R1-A#1 비중이 큼)에 대한 의존을 줄이는 보조 증거."""
    all_logs = list(DEFAULT_FIT_LOGS) + list(DEFAULT_HOLDOUT_LOGS)
    base = build_dataset(DEFAULT_STEP_LOGS, all_logs, [])
    parents = sorted({s.meta.get("parent") for s in base if s.role != "step" and s.meta.get("parent")})
    acc = {m: {JOINT_NAMES[j]: [0.0, 0] for j in joints} for m in MODELS}
    rows = []
    for out in parents:
        segs = []
        for s in base:
            s2 = Segment(**{**s.__dict__})
            if s.meta.get("parent") == out:
                s2.role = "holdout"
            segs.append(s2)
        fits = {m: {j: fit_joint(segs, j, m) for j in joints} for m in MODELS}
        for m in MODELS:
            sm, D, tau = model_from_params(m, {j: fits[m][j]["params"] for j in joints})
            for s in segs:
                if s.role != "holdout":
                    continue
                met = metrics(s, replay_v2(s, sm, D, tau))
                for j in joints:
                    jn = JOINT_NAMES[j]
                    if jn in met:
                        acc[m][jn][0] += met[jn]["sse"]
                        acc[m][jn][1] += met[jn]["n"]
                        rows.append({"left_out": out, "segment": s.name, "model": m, "joint": jn,
                                     "rmse_mrad": round(1000 * met[jn]["rmse"], 3), "n": met[jn]["n"]})
        print(f"[cv] {out} done", flush=True)
    summary = {m: {jn: (round(1000 * np.sqrt(v[0] / v[1]), 3) if v[1] else None) for jn, v in acc[m].items()}
               for m in MODELS}
    summary["n_samples"] = {jn: acc["M1"][jn][1] for jn in acc["M1"]}
    summary["left_out_logs"] = parents
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "cv_lolo.yaml").write_text(yaml.safe_dump(_round({"summary_rmse_mrad": summary, "rows": rows}),
                                                            sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refit", nargs="*", default=None, help="새 로그(계단 servo_step_*.csv 또는 주행)를 피팅 집합에 추가")
    ap.add_argument("--refit-only", action="store_true",
                    help="12/07 기본 로그를 빼고 --refit 로그만으로 피팅 (Jetson 설정이 바뀐 실습 당일 권장; 관문 비교는 N/A)")
    ap.add_argument("--cv", action="store_true", help="주행 로그 1개씩 빼는 교차검증 (lift·elbow, ideal/day2/M1/M2)")
    ap.add_argument("--out", default=str(SERVO_FIT_DEFAULT_PATH), help="servo_fit.yaml 출력 경로 (환경변수 SERVO_FIT_PATH 와 무관)")
    ap.add_argument("--report-dir", default=str(REPORT_DIR))
    ap.add_argument("--adopt", choices=("auto", "M1", "M2"), default="auto")
    ap.add_argument("--joints", nargs="*", default=None, help="피팅 관절 (기본 팔 5관절)")
    ap.add_argument("--joints-config", default=str(JOINTS_CONFIG_PATH),
                    help="--refit 로그 재생용 Jetson joints.yaml (기본 패키지 원본). 로그를 찍을 때의 설정 사본을 줄 것")
    ap.add_argument("--joints-override", default=None,
                    help="재생 설정 덮어쓰기 control_hz=..,write_speed=..,write_acceleration=.. → --joints-config 사본을 "
                         "임시 파일로 만들어 쓴다 (예: 12/07 로그 = control_hz=30,write_speed=3000,write_acceleration=30)")
    ap.add_argument("--step-weight", type=float, default=STEP_WEIGHT,
                    help="계단 구간 피팅 가중 (기본 3). 0 = 피팅은 주행 로그만, 계단은 평가·measured 판정에만 쓴다")
    ap.add_argument("--step-path-delay", type=float, default=0.0,
                    help="계단 구간에만 더하는 측정 경로 지연 [s] (servo_step_test spin_once 큐 지연 분리, docs/25 §7-7)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    _STEP_WEIGHT[0] = float(args.step_weight)
    _JOINTS_CONFIG[0] = Path(args.joints_config)
    if args.joints_override:
        _JOINTS_CONFIG[0] = joints_config_copy(Path(args.joints_config), args.joints_override)
        print(f"[joints-config] {args.joints_config} + {args.joints_override} → {_JOINTS_CONFIG[0]}", flush=True)
    if args.selftest:
        return selftest()
    refit = list(args.refit or [])
    if args.cv:
        return cross_validate(Path(args.report_dir))
    if args.refit_only:
        if not refit:
            ap.error("--refit-only 는 --refit 로그가 필요합니다")
        step_l, fit_l, hold_l = [], [], []
    else:
        step_l, fit_l, hold_l = DEFAULT_STEP_LOGS, DEFAULT_FIT_LOGS, DEFAULT_HOLDOUT_LOGS
    segs = build_dataset(step_l, fit_l, hold_l, refit)
    for sg in segs:
        if sg.role == "step" and args.step_path_delay:
            sg.meta["path_delay_s"] = float(args.step_path_delay)
    req = [JOINT_NAMES.index(n) for n in args.joints] if args.joints else list(range(ARM))
    fj = [j for j in req if any(j in s.joints for s in segs if s.role in ("step", "fit"))]
    skipped = [JOINT_NAMES[j] for j in req if j not in fj]
    if skipped:   # 데이터 없는 관절: 피팅·채택 비용에서 빼고 measured=false 로 남긴다 (비용 0 → 0 나눗셈 방지)
        print(f"[fit] 데이터 없음 → 피팅 제외 (measured=false): {skipped}", flush=True)
    if not fj:
        ap.error("피팅할 관절 데이터가 없습니다")
    fits = run_fit(segs, fj)
    if args.adopt == "auto":
        cj = [j for j in fj if fits["ideal"][j]["cost"] > 0.0]
        c1 = sum(fits["M1"][j]["cost"] / fits["ideal"][j]["cost"] for j in cj)
        c2 = sum(fits["M2"][j]["cost"] / fits["ideal"][j]["cost"] for j in cj)
        adopted = "M2" if c2 <= c1 else "M1"
        print(f"[adopt] 피팅 구간 정규화 비용 합 M1 {c1:.3f} / M2 {c2:.3f} → {adopted}")
    else:
        adopted = args.adopt
    ev = evaluate(segs, fits)
    sources = {
        "step": list(step_l), "fit": list(fit_l), "holdout": list(hold_l),
        "refit": [str(Path(p).name) for p in refit],
        "refit_jetson": current_jetson() if refit else None,
        "fit_joints": [JOINT_NAMES[j] for j in fj],
        "jetson_at_log": {"20261207": JETSON_1207, "20261130": JETSON_1130},
        "replay": "u = tgt + trim (clip 한계, 측정±max_target_jump) → 지연 D → Jetson 램프 → ServoModelV2 → 1차 τ",
        "mask_rule": (f"제외: 파지·hold_close, gp_z < {Z_CONTACT} m, max|u-q|(lift,elbow) > {BLOCK_RAD} rad "
                      f"(-{BLOCK_PRE_S}/+{BLOCK_POST_S} s 확장), 구간 < {MIN_CHUNK_S} s. 모든 모델 같은 마스크"),
        "reject_rule": "팔 관절 명령이 joints.yaml 한계 + tol 밖이면 메시지 전체 거부 (tol 0, R1-C#4 0.02)",
        "step_weight": _STEP_WEIGHT[0], "step_path_delay_s": args.step_path_delay, "uncertainty_rule": f"비용 ≤ (1+{TOL_REL}) × 최소 인 1단계 격자 범위",
    }
    rep = write_outputs(segs, fits, ev, adopted, Path(args.out), Path(args.report_dir), sources)
    print(json.dumps({"gate": rep["gate"], "r1a1_stop": rep["r1a1_stop"]}, ensure_ascii=False, indent=1))
    for model in MODELS:
        row = []
        for role in ("fit", "holdout"):
            for jn in JOINT_NAMES[:ARM]:
                v = rep["comparison"][model][role][jn]["rmse"]
                row.append(f"{role[:4]}:{jn[:5]} {1000 * v:.1f}" if v is not None else "")
        print(f"[rmse mrad] {model:5s} " + " | ".join(row))
    return 0


# ========================================================================= 셀프테스트 (로그 불필요)
def _synthetic_segment(lo: float, hi: float, k: float, D: float, tau: float, g: float = 0.5) -> Segment:
    """합성 계단 구간: 알려진 띠 모델로 측정 생성 → 피팅이 되찾는지."""
    t = np.arange(0, 12, 0.05)
    u = np.zeros((len(t), 6))
    sched = [0.0, 0.03, 0.0, -0.03, 0.06, 0.02, -0.04, 0.0]
    for i, v in enumerate(sched):
        u[(t >= 1.5 * i), 1] = v
    q = np.zeros((len(t), 6))
    jet = dict(JETSON_1207)
    s = Segment(name="synthetic", role="step", t=t, u=u, q=q, joints=[1], jetson=jet, r0=np.zeros(6),
                tau_g=np.tile(np.array([0, g, 0, 0, 0, 0.0]), (len(t), 1)))
    _, traj = simulate_joint(s, 1, np.array([D]), np.array([tau]), mode="play", lo=np.array([lo]),
                             hi=np.array([hi]), k=np.array([k]), return_traj=True)
    s.q[:, 1] = np.round(traj[:, 0] / MEAS_TICK_RAD) * MEAS_TICK_RAD
    return s


def selftest() -> int:
    ok = True
    s = _synthetic_segment(lo=0.002, hi=0.040, k=0.0, D=0.15, tau=0.05)
    r = fit_joint([s], 1, "M1")
    p = r["params"]
    c1 = abs(p["lo"] - 0.002) <= 0.004 and abs(p["hi"] - 0.040) <= 0.004 and abs(p["D"] - 0.15) <= 0.05
    print(f"[selftest] M1 recover lo {p['lo']:.4f} hi {p['hi']:.4f} D {p['D']:.3f} -> {'OK' if c1 else 'FAIL'}")
    ok &= c1
    # 벡터 재생기와 ServoModelV2 재생기 일치
    s.tau_g = np.tile(np.array([0, 0.5, 0, 0, 0, 0.0]), (len(s.t), 1))
    _, tr = simulate_joint(s, 1, np.array([0.1]), np.array([0.05]), mode="play", lo=np.array([-0.01]),
                           hi=np.array([0.02]), k=np.array([0.04]), return_traj=True)
    sm, D, tau = model_from_params("M2", {1: {"D": 0.1, "tau": 0.05, "lo": -0.01, "hi": 0.02, "k": 0.04}})
    pred = replay_v2(s, sm, D, tau)
    c2 = float(np.max(np.abs(pred[:, 1] - tr[:, 0]))) < 1e-12
    print(f"[selftest] vectorized == ServoModelV2 replay (max diff {np.max(np.abs(pred[:, 1] - tr[:, 0])):.2e}) -> "
          f"{'OK' if c2 else 'FAIL'}")
    ok &= c2
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
