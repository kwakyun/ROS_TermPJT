"""T1 실습 측정 묶음 실행기 (PC, ROS 2): D4 → D1 → D2 → D5 를 정해진 순서·태그로 돌린다.

각 단계 = (Jetson arm_io 설정 변형, tools.servo_step_test 인자). CSV 이름에 실험·변형 태그가 들어간다:
  logs/real/servo_step_<exp>_<variant>_<YYYYmmdd_HHMMSS>.csv   (예: servo_step_D5_a30_20261210_101500.csv)
CSV 옆에 그때 쓴 joints 사본 <stem>.joints.yaml 을 남긴다 → 재생(d5_analyze, servo_identify --joints-config)이 그 설정을 쓴다.
변형 값의 단일 출처 = arm_io_variants.VARIANTS.

실행 (termproject/ 에서, ROS 환경 + policy_runner 꺼짐):
  python3 real/lab/t1_measure.py plan                 # 순서·명령·예상 소요 시간
  python3 real/lab/t1_measure.py run D4               # 단계 하나 (Jetson 변형 확인 프롬프트 → servo_step_test)
  python3 real/lab/t1_measure.py run D2reach -- --base-xyz 0.36 0.0 0.06   # servo_step_test 에 인자 추가
  python3 real/lab/t1_measure.py run D5-a30 --dry-run
D6 (경로 지연): 기본으로 모든 run 이 기록기(latency_<tag>.csv)와 probe(probe_<tag>.csv)를 함께 남긴다 (real/lab/path_latency.py).
"""
from __future__ import annotations

import argparse
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_io_variants import VARIANTS, variant_text  # noqa: E402

FULL_AMPS = (0.005, 0.01, 0.02, 0.03, 0.04, 0.06)
# D5: τ 는 띠(lift ~0.08, elbow ~0.04 rad)를 넘는 계단에서만 정해진다 → 0.03·0.06 을 2회 반복 (12/07 오프라인 검증, README)
D5_AMPS = (0.03, 0.06, 0.03, 0.06)
LIFT_ELBOW = ("shoulder_lift", "elbow_flex")
REACH_XYZ = (0.38, 0.0, 0.06)

# 시간 모델 (12/07 실측: servo_step_20261207_210220.csv 36 계단 83.3 s → 2.31 s/계단 = settle 0.8 + hold 1.5 + 루프 여유)
SEC_PER_STEP = 2.32
RAMP_FROM_REST_S = 10.0      # 휴지 자세 → 시험 자세 (실효 ~0.19 rad/s, servo_step_test 주석)
RAMP_NEAR_S = 3.0            # 이미 시험 자세 근처 (+ joint_states 대기 0.5~3 s)
RESTART_S = 45.0             # 팔 받치기 → arm_io Ctrl+C → ARM_IO_CONFIG 재시작 → 시작 로그 확인 → 손 떼기
OPERATOR_S = 20.0            # 단계마다 명령 입력·기록
# D6 경로 지연: 기록기·probe 는 모든 단계에 얹혀 팔 시간 0. 고정분 = 시계 차 2회(시작·끝 각 ~20 s) + Jetson 로그 scp 30 s
#   + 분석 60 s + 여유 → 3 분
D6_FIXED_S = 180.0


@dataclass
class Step:
    key: str
    exp: str
    variant: str
    joints: tuple
    amps: tuple
    note: str
    extra: list = field(default_factory=list)
    from_rest: bool = False

    @property
    def n_steps(self) -> int:
        return 2 * len(self.joints) * len(self.amps)

    def run_s(self) -> float:
        return self.n_steps * SEC_PER_STEP + (RAMP_FROM_REST_S if self.from_rest else RAMP_NEAR_S)


# 순서 = 실습 순서. 변형이 바뀌는 단계 앞에서만 arm_io 재시작.
STEPS: list[Step] = [
    Step("D4", "D4", "hz100", LIFT_ELBOW, D5_AMPS,
         "100 Hz 틱 통계(arm_io 로그 tick stats ≥3줄) + 100 Hz 에서의 τ. 휴지→시험자세 이동 포함 ≥38 s 동작",
         from_rest=True),
    Step("D1", "D1", "base", ("shoulder_pan", "wrist_flex", "wrist_roll"), FULL_AMPS,
         "pan·wrist_flex 첫 측정 + wrist_roll 재측정. 동시에 50 Hz 틱 통계(D4 비교, ≥8줄)"),
    Step("D2", "D2", "base", LIFT_ELBOW, FULL_AMPS, "lift·elbow 기본 자세 (D5 의 base 기준점 포함)"),
    Step("D2reach", "D2reach", "base", LIFT_ELBOW, FULL_AMPS,
         "lift·elbow 뻗은 자세 (거부되면 -- --base-xyz 0.36 0.0 0.06)",
         extra=["--base-xyz", *[str(v) for v in REACH_XYZ]]),
    Step("D5-a30", "D5", "a30", LIFT_ELBOW, D5_AMPS, "가속도 30"),
    Step("D5-s1500", "D5", "s1500", LIFT_ELBOW, D5_AMPS, "속도 1500"),
    Step("D5-a0", "D5", "a0", LIFT_ELBOW, D5_AMPS, "가속도 0 (가장 거칠 수 있어 마지막 변형)"),
    Step("D5-base", "D5", "base", LIFT_ELBOW, D5_AMPS, "기준 반복 (D2 와 비교 = 재현성·시간 드리프트)"),
]
STEP_BY_KEY = {s.key: s for s in STEPS}


LOG_ENV = "RCUTILS_CONSOLE_OUTPUT_FORMAT='[{severity}] [{time}] [{name}]: {message}'"


def jetson_cmd(variant: str) -> str:
    """arm_io 기동. 로그(메시지마다 'Accepted real-arm target' + 벽시계 시각)를 tee 로 남긴다 → D6 경로 지연 분해.
    tee -i: Ctrl+C 를 tee 가 무시 → arm_io 가 종료 정리(토크 해제)를 끝낼 때까지 파이프가 살아 있다."""
    cfg = "" if variant == "base" else f"ARM_IO_CONFIG=~/arm_io_lab/joints_{variant}.yaml "
    return (f"TEAM_ID=7 source ~/termproject_ws/jetson_env.sh && {LOG_ENV} {cfg}ros2 run termproject_hw arm_io 2>&1 "
            f"| tee -i ~/arm_io_lab/arm_io_{variant}_$(date +%Y%m%d_%H%M%S).log"
            + ("   # ARM_IO_CONFIG 없이" if variant == "base" else ""))


def expect_line(variant: str) -> str:
    from arm_io_variants import jetson_for_variant
    j = jetson_for_variant(variant)
    return (f"[arm_io] ... control_hz={j['control_hz']:.1f} write_speed={j['write_speed']} "
            f"write_acceleration={j['write_acc']}")


LAT = str(Path(__file__).resolve().parent / "path_latency.py")


def tool_args(step: Step, out_csv: Path, extra: list) -> list[str]:
    return ["--joints", *step.joints, "--amplitudes", *[str(a) for a in step.amps], "--yes", "--out", str(out_csv),
            *step.extra, *extra]


def step_cmd(step: Step, out_csv: Path, extra: list, probe_csv: Path | None = None) -> list[str]:
    """probe_csv 가 있으면 servo_step_test 를 path_latency probe 로 감싸 실행 (도구 코드 불변, 콜백 시각만 기록)."""
    if probe_csv is None:
        return [sys.executable, "-m", "tools.servo_step_test", *tool_args(step, out_csv, extra)]
    return [sys.executable, LAT, "probe", "--log", str(probe_csv), "--", *tool_args(step, out_csv, extra)]


def plan() -> float:
    total = 0.0
    prev = "base"          # 실습 시작 시 arm_io 는 현행 설정으로 떠 있다고 가정
    print(f"{'단계':9s} {'변형':6s} {'계단':>4s} {'측정 s':>7s} {'재시작':>6s} {'누계 분':>7s}  내용")
    for s in STEPS:
        restart = RESTART_S if s.variant != prev else 0.0
        dt = s.run_s() + restart + OPERATOR_S
        total += dt
        print(f"{s.key:9s} {s.variant:6s} {s.n_steps:4d} {s.run_s():7.0f} {restart:6.0f} {total / 60:7.1f}  {s.note}")
        prev = s.variant
    rollback = RESTART_S
    total += rollback
    print(f"{'롤백':9s} {'base':6s} {'':4s} {'':7s} {rollback:6.0f} {total / 60:7.1f}  변수 없이 arm_io 재시작 (D5-base 가 이미 base 면 생략 가능)")
    fixed = 5 * 60 + 2 * 60 + 2 * 60 + D6_FIXED_S   # 사본 배포 5분, 재피팅 2분, D5 분석 2분, D6 3분
    print(f"\n측정 합계 {total / 60:.1f} 분 + 고정(사본 배포 5, 재피팅 2, D5 분석 2, D6 시계·로그·분석 3) {fixed / 60:.0f} 분 "
          f"= {(total + fixed) / 60:.1f} 분 (예산 40 분)")
    print("가정: 12/07 실측 2.32 s/계단, 재시작 45 s, 단계당 조작 20 s, 첫 이동 10 s / 이후 3 s.")
    return total + fixed


def run(key: str, extra: list, dry: bool, yes: bool, latency: bool = True) -> int:
    s = STEP_BY_KEY[key]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"{s.exp}_{s.variant}_{stamp}"
    out_csv = ROOT / "logs" / "real" / f"servo_step_{tag}.csv"
    rec_csv = out_csv.with_name(f"latency_{tag}.csv")
    probe_csv = out_csv.with_name(f"probe_{tag}.csv") if latency else None
    cmd = step_cmd(s, out_csv, extra, probe_csv)
    print(f"[{s.key}] {s.note}")
    print(f"  Jetson J1 (변형 {s.variant}: {VARIANTS[s.variant][1]}): 팔을 받친 채 arm_io Ctrl+C 후")
    print(f"    {jetson_cmd(s.variant)}")
    print(f"  시작 로그 확인: {expect_line(s.variant)}")
    print(f"  PC: {' '.join(cmd[1:])}")
    print(f"  예상 {s.run_s():.0f} s ({s.n_steps} 계단)")
    joints_copy = out_csv.with_name(out_csv.stem + ".joints.yaml")
    print(f"  재생용 설정 사본: {joints_copy.relative_to(ROOT)}  (servo_identify --joints-config 에 그대로 준다)")
    if dry:
        return 0
    if not yes:
        ans = input("  Jetson 시작 로그의 세 값이 위와 같으면 y: ").strip().lower()
        if ans != "y":
            print("중단")
            return 1
    # 그때 Jetson 이 쓴 사본과 같은 내용 (같은 원본 + 같은 덮어쓰기; 원본 일치는 §7-1 에서 확인)
    joints_copy.parent.mkdir(parents=True, exist_ok=True)
    joints_copy.write_bytes(variant_text(s.variant).encode("utf-8"))
    if not latency:
        return subprocess.call(cmd, cwd=str(ROOT))
    # D6: 같은 PC 시계로 /joint_targets·/real/joint_states 를 모두 받는 기록기 (rclpy 큐 적체 없음)
    rec = subprocess.Popen([sys.executable, LAT, "record", "--out", str(rec_csv)], cwd=str(ROOT))
    time.sleep(1.5)
    try:
        rc = subprocess.call(cmd, cwd=str(ROOT))
    finally:
        rec.send_signal(signal.SIGINT)
        try:
            rec.wait(timeout=5)
        except subprocess.TimeoutExpired:
            rec.kill()
    print(f"  D6 기록: {rec_csv.relative_to(ROOT)}, {probe_csv.relative_to(ROOT)}")
    print(f"  분석: python3 real/lab/path_latency.py analyze --rec {rec_csv.relative_to(ROOT)} --probe "
          f"{probe_csv.relative_to(ROOT)} --step-csv {out_csv.relative_to(ROOT)} --joints {' '.join(s.joints)} "
          f"[--arm-log <scp 한 arm_io_{s.variant}_*.log> --offset logs/real/clock_offset_*.yaml]")
    return rc


def main() -> int:
    argv = sys.argv[1:]
    extra: list = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    r = sub.add_parser("run")
    r.add_argument("step", choices=list(STEP_BY_KEY))
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--yes", action="store_true", help="Jetson 설정 확인 프롬프트 생략")
    r.add_argument("--no-latency", action="store_true", help="D6 기록기·probe 끄기 (servo_step_test 단독 실행)")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        plan()
        return 0
    return run(a.step, extra, a.dry_run, a.yes, latency=not a.no_latency)


if __name__ == "__main__":
    raise SystemExit(main())
