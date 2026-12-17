"""검사 당일(12/21) 진행 도우미 — 화면 안내대로 Enter 만 누르면 점검부터 4회 시험까지 진행한다.

  bash eval_day.sh                         # 권장: 환경 로드 + 이 도구 실행 (termproject/ 에서)
  python3 -m tools.eval_day                # pc_env.sh 를 이미 source 한 터미널에서
  python3 -m tools.eval_day --resume       # 도중에 꺼졌을 때: 점검을 건너뛰고 바로 회차로
  python3 -m tools.eval_day --selftest     # 로봇 없이 판정 로직 자체 점검 (12/17 실물 CSV 재생)
  python3 -m tools.eval_day --rescore logs/real/<...>_trial*.csv   # 지난 회차 결과표 다시 만들기

순서: ① 사전 점검(자동) → ② 탐지기·러너 새로 기동 → ③ 토크 ON → ④ 준비 자세 + 카메라 정렬 확인
      → (선택, 리허설) 판독 오차 지도
      → ⑤ 회차 1~4 (ready → 큐브 배치 → start → 자동 판정) → ⑥ 종료(토크 OFF)
로봇을 움직이는 호출(토크·ready·start)은 사람이 Enter 를 눌렀을 때만 보낸다. 정책·러너·설정은 바꾸지 않는다.
시험 중 Ctrl+C 는 비상 정지(/pickplace/stop)다.
회차 종료는 러너 콘솔의 'trial N end:' 줄로만 판정한다(CSV 는 버퍼링돼 크기로 보면 시험 도중에 끝났다고 오판함).
기록: 결과표 logs/real/eval_*_results.md, 회차 CSV, 프레임 logs/yolo/real/<날짜>/eval_*, 화면 사본 logs/real/console/eval_day_*.log
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import re
import select
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REAL_YAML = ROOT / "real/config/real.yaml"
HOMOGRAPHY = ROOT / "real/config/homography.yaml"
LOG_DIR = ROOT / "logs/real"
CONSOLE_DIR = LOG_DIR / "console"          # 콘솔 로그(개인 경로 포함 가능) — .gitignore 대상
GOAL_XY = np.array([0.39, 0.0])
MAP_GOAL_LIMIT_MM = 2.0
SPAWN_X, SPAWN_Y, SPAWN_TOL = (0.270, 0.330), (-0.060, 0.060), 0.005
# 정책은 보정 오프셋이 더해진 좌표를 본다. 학습 시작 범위(run_config spawn, 규정 범위와 같음) 밖으로 보이면
# 동결 정책 성공률이 급락한다(시뮬 x=0.330 4/12, 0.338 0/12, 12/17 실물 x≥0.324 첫 파지 0/5 — docs/42 §4-3).
def obs_outside(raw_x: float, raw_y: float) -> bool:
    return not (SPAWN_X[0] <= raw_x <= SPAWN_X[1] and SPAWN_Y[0] <= raw_y <= SPAWN_Y[1])
EXPECTED_SHA256 = {
    "runs/A_front_p25_h1/policy_final.zip": "c7ba1be31041a08cddcd92e6cc79626f48e04821e4011f46e7e703c03e9b38a0",
    "real/models/cube_obb.pt": "26af25d603684a0306e4c6249941a348435ce26170870f42c15acffb93af379e",
}
EXPECTED_XY_OFFSET = [0.008, 0.0]           # 12/17 현장 보정 (docs/41 §5). 0.004 시험(5차 리허설 1/4, 가운데 빈 닫힘)은 되돌림 (docs/42 §4-7)
EXPECTED_INHAND_MODE = "none"               # runner.inhand_height_mode. comp 를 켜기로 확정하면 여기도 함께 바꾼다 (docs/46 §4)
LOG_OFFSET_1217 = [0.008, 0.0]              # 12/17 회차 5~10·리허설 1~3 CSV 가 기록될 때의 값 (selftest 재생용)
EXPECTED_RUNNER = {"grasp_min_z_m": 0.0, "approach_guard_z_m": 0.0, "trim_ki": 3.5,
                   "carry_max_z_m": 0.058, "post_place_auto_ready": True}
JETSON_HOST = os.environ.get("JETSON_HOST", "mon@192.168.5.6")
RUNNER_CMD = ["real/policy_runner.py", "--config", "real/config/real.yaml"]
DETECTOR_CMD = ["real/cube_detector.py", "--config", "real/config/real.yaml"]

# ---------------------------------------------------------------- 화면 출력
G, R, Y, B, N = "\033[32m", "\033[31m", "\033[33m", "\033[1m", "\033[0m"


def title(s: str) -> None:
    print(f"\n{B}━━━━ {s} ━━━━{N}", flush=True)


def ok(s: str) -> None:
    print(f"  {G}✔{N} {s}", flush=True)


def bad(s: str) -> None:
    print(f"  {R}✘ {s}{N}", flush=True)


def note(s: str) -> None:
    print(f"  {Y}→{N} {s}", flush=True)


class Quit(Exception):
    pass


def enter(prompt: str) -> None:
    """Enter 를 기다린다. q 입력 시 도구 종료."""
    ans = input(f"\n  {B}▶ {prompt}{N} [Enter=진행, q=종료] ").strip().lower()
    if ans == "q":
        raise Quit


def yes(prompt: str, default: bool = True) -> bool:
    d = "Y/n" if default else "y/N"
    ans = input(f"\n  {B}▶ {prompt}{N} [{d}] ").strip().lower()
    if ans == "q":
        raise Quit
    return default if not ans else ans.startswith("y")


def enter_pressed() -> bool:
    """비차단 Enter 확인 (실시간 표시 중)."""
    r, _, _ = select.select([sys.stdin], [], [], 0)
    if r:
        line = sys.stdin.readline().strip().lower()
        if line == "q":
            raise Quit
        return True
    return False


# ---------------------------------------------------------------- 설정·파일 점검 (ROS 불필요)
def load_real_cfg() -> dict:
    return yaml.safe_load(REAL_YAML.read_text(encoding="utf-8"))


def xy_offset(cfg: dict) -> np.ndarray:
    return np.asarray(cfg["detector"].get("xy_offset_m", [0.0, 0.0]), dtype=float)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_files() -> list[tuple[str, bool, str]]:
    """(항목, 통과, 설명) 목록. 정책·YOLO 해시, 동결 파일, xy_offset, 러너 실효값, r1 동기화."""
    from real.policy_runner import select_runner_cfg
    from tools.dod_checks_static import check_frozen_files, check_r1_sync

    out: list[tuple[str, bool, str]] = []
    for rel, exp in EXPECTED_SHA256.items():
        got = sha256(ROOT / rel)
        out.append((f"{Path(rel).name} 해시", got == exp, got[:12]))
    fz = check_frozen_files()
    out.append(("동결 파일(정책·YOLO·호모그래피·jetson_ws) git 변경 없음", fz.passed, fz.detail))
    cfg = load_real_cfg()
    off = list(map(float, xy_offset(cfg)))
    out.append(("real.yaml detector.xy_offset_m", off == EXPECTED_XY_OFFSET, str(off)))
    rn = cfg["runner"]
    run_cfg = yaml.safe_load((ROOT / "runs" / rn["run"] / "run_config.yaml").read_text(encoding="utf-8"))
    eff = select_runner_cfg(rn, run_cfg)
    approach = run_cfg["control"].get("approach")
    bad_keys = {k: eff.get(k) for k, v in EXPECTED_RUNNER.items() if eff.get(k) != v}
    out.append(("러너 실효값(front_tilt 블록)", not bad_keys and approach == "front_tilt" and rn.get("which") == "final",
                f"approach={approach}, which={rn.get('which')}" + (f", 다름: {bad_keys}" if bad_keys else "")))
    mode = str(eff.get("inhand_height_mode", "none") or "none")
    out.append(("러너 inhand_height_mode", mode == EXPECTED_INHAND_MODE, f"{mode} (기대 {EXPECTED_INHAND_MODE})"))
    r1 = check_r1_sync()
    out.append(("r1/*.yaml 동기화", r1.passed, r1.detail))
    return out


def check_clock() -> list[tuple[str, bool, str]]:
    out = []
    st = subprocess.run(["systemctl", "is-active", "systemd-timesyncd"], capture_output=True, text=True).stdout.strip()
    out.append(("WSL 시간 동기화 꺼짐(timesyncd inactive)", st != "active", st or "?"))
    m0, r0 = time.monotonic(), time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
    time.sleep(2.0)
    m1, r1 = time.monotonic(), time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
    ratio = (m1 - m0) / (r1 - r0)
    out.append(("WSL 시계 속도(monotonic/RAW 0.999~1.001)", 0.999 <= ratio <= 1.001, f"{ratio:.6f}"))
    return out


def check_jetson() -> tuple[bool, str]:
    try:
        p = subprocess.run(["ssh", "-o", "ConnectTimeout=5", "-o", "BatchMode=yes", JETSON_HOST,
                            'pgrep -af "[l]ib/termproject_hw/"'], capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired:
        return False, "SSH 응답 없음"
    names = {n for n in ("arm_io", "top_camera_publisher") if n in p.stdout}
    missing = {"arm_io", "top_camera_publisher"} - names
    return not missing, ("둘 다 실행 중" if not missing else f"없음: {', '.join(sorted(missing))}")


def pids(pattern: str) -> list[int]:
    p = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    return [int(x) for x in p.stdout.split() if int(x) != os.getpid()]


def stale_nodes(cfg_mtime: float, now: float | None = None) -> list[str]:
    """real.yaml 이 마지막으로 바뀐 뒤에 시작되지 않은(=옛 설정으로 도는) 탐지기·러너 이름.
    12/17 4차 리허설: --resume 으로 이어 해서 xy_offset 0.004 변경이 탐지기에 들어가지 않았다(18:41 기동, 19:26 변경)."""
    now = time.time() if now is None else now
    out = []
    for name, pat in (("탐지기", "real/cube_detector.py"), ("러너", "real/policy_runner.py")):
        for pid in pids(pat):
            r = subprocess.run(["ps", "-o", "etimes=", "-p", str(pid)], capture_output=True, text=True)
            if r.stdout.strip().isdigit() and now - int(r.stdout.strip()) < cfg_mtime - 2.0:
                out.append(name)
                break
    return out


# ---------------------------------------------------------------- 회차 CSV 판정 (순수 함수)
def summarize_trial(csv_path: Path, offset_xy) -> dict:
    """러너 CSV → 단계별 판정. 큐브 좌표는 보정 오프셋을 빼서 실제 좌표로 본다."""
    off = np.asarray(offset_xy, dtype=float)
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    f = lambda r, k: float(r[k])
    flag = lambda r, k: r[k].strip() in ("1", "1.0", "True", "true")
    res = {"csv": csv_path.name, "t_end": f(rows[-1], "t") if rows else 0.0, "start": None, "start_in_range": False,
           "lift": False, "latch_t": None, "open_t": None, "auto_ready": False, "final": None,
           "margin_mm": None, "hold_s": 0.0, "success": False, "obs_outside": False}
    if not rows:
        return res
    # 들기: 닫힘이 끝나(hold_close=0) 조가 큐브에 걸린 상태(빈 닫힘 ≈ -0.06, 실물 파지 ≈ 0.14~0.17)에서 추정 높이 ≥ 15 mm.
    #       닫힘 직후 추정기는 빈 닫힘이어도 파지로 가정하므로 grasped_est·est_z 만으로는 판단하지 않는다.
    max_z = max((f(r, "est_z") for r in rows if flag(r, "grasped_est") and not flag(r, "hold_close")
                 and 0.08 <= f(r, "q_gripper") <= 0.35), default=0.0)
    res["lift"] = max_z >= 0.015
    hold = best = 0.0
    prev_t = None
    released = hold_on = False
    last_vis = None
    for r in rows:
        t = f(r, "t")
        vis = flag(r, "cube_visible")
        if vis:
            xy = np.array([f(r, "cube_x"), f(r, "cube_y")]) - off
            yaw = f(r, "cube_yaw")
            if res["start"] is None:
                res["start"] = (float(xy[0]), float(xy[1]), math.degrees(yaw))
                res["obs_outside"] = obs_outside(f(r, "cube_x"), f(r, "cube_y"))
            last_vis = (xy, yaw)
        if res["latch_t"] is None and flag(r, "release_latched"):
            res["latch_t"] = t
        if res["open_t"] is None and flag(r, "release_open_confirmed"):
            res["open_t"] = t
            released = True
        if r["release_state"].strip() == "auto_ready":
            res["auto_ready"] = True
        if released:
            inside = vis and _margin(last_vis) > 0.0
            free = f(r, "q_gripper") >= 0.33 and f(r, "a_grip") <= 0.0 and not flag(r, "grasped_est")
            if inside and free:
                hold = hold + (t - prev_t) if prev_t is not None and hold_on else 0.0
                hold_on = True
                best = max(best, hold)
            else:
                hold, hold_on = 0.0, False
        else:
            hold_on = False
        prev_t = t
    if res["start"] is not None:
        x, y, _ = res["start"]
        res["start_in_range"] = (SPAWN_X[0] - SPAWN_TOL <= x <= SPAWN_X[1] + SPAWN_TOL
                                 and SPAWN_Y[0] - SPAWN_TOL <= y <= SPAWN_Y[1] + SPAWN_TOL)
    if last_vis is not None:
        res["final"] = (float(last_vis[0][0]), float(last_vis[0][1]))
        res["margin_mm"] = _margin(last_vis) * 1e3
    # 손 안 종료: 해제 없이 조가 큐브에 걸린 채(들기와 같은 q_gripper 범위) 끝남 → 최종 위치는 공중 위치라 안착 판정 대상이 아니다.
    last = rows[-1]
    res["in_hand"] = (res["open_t"] is None and flag(last, "grasped_est")
                      and 0.08 <= f(last, "q_gripper") <= 0.35)
    res["final_z_mm"] = f(last, "est_z") * 1e3
    res["hold_s"] = best
    res["success"] = bool(res["lift"] and res["open_t"] is not None and best >= 2.0)
    return res


def _margin(vis) -> float:
    from pickplace.observation import est_goal_margin

    return -1.0 if vis is None else est_goal_margin(vis[0], vis[1], GOAL_XY)


def stage_text(s: dict) -> str:
    """평가표의 '어디까지 수행했는가' 한 줄."""
    if s["success"]:
        return "완전 성공 (집기→들기→운반→놓기→해제→2초 유지)"
    if s["open_t"] is not None:
        return "놓기·해제까지 (2초 유지/목표 안 미충족)"
    if s["lift"]:
        return "집기·들기·운반까지 (놓기 미완)"
    return "접근·파지 시도 (들어 올림 없음)"


# ---------------------------------------------------------------- ROS 연결
class Ros:
    def __init__(self) -> None:
        import rclpy
        from rclpy.executors import MultiThreadedExecutor
        from sensor_msgs.msg import Image, JointState
        from std_msgs.msg import Float64MultiArray
        from std_srvs.srv import SetBool, Trigger

        self.rclpy, self.Image, self.Trigger, self.SetBool = rclpy, Image, Trigger, SetBool
        rclpy.init()
        self.node = rclpy.create_node("eval_day")
        self.cube: list[float] | None = None
        self._cube_lock = threading.Lock()
        self._cube_samples: list[list[float]] | None = None
        self.counts = {"/cube_obs": 0, "/real/joint_states": 0, "/top_cam": 0}
        self.node.create_subscription(Float64MultiArray, "/cube_obs", self._on_cube, 10)
        self.node.create_subscription(JointState, "/real/joint_states", lambda m: self._count("/real/joint_states"), 10)
        self.img = None
        self.ex = MultiThreadedExecutor(2)
        self.ex.add_node(self.node)
        threading.Thread(target=self.ex.spin, daemon=True).start()

    def _count(self, k: str) -> None:
        self.counts[k] += 1

    def _on_cube(self, m) -> None:
        cube = list(m.data)
        with self._cube_lock:
            if self._cube_samples is not None:
                self._cube_samples.append(cube)
        self.counts["/cube_obs"] += 1
        self.cube = cube

    def sample_cube(self, sec: float = 3.0) -> list[list[float]]:
        """수집을 시작한 뒤 구독 콜백에 들어오는 메시지만 모은다."""
        samples: list[list[float]] = []
        with self._cube_lock:
            self._cube_samples = samples
        try:
            time.sleep(sec)
        finally:
            with self._cube_lock:
                self._cube_samples = None
        return samples

    def rates(self, sec: float = 3.0, with_image: bool = True) -> dict[str, float]:
        from rclpy.qos import qos_profile_sensor_data

        sub = None
        if with_image:
            sub = self.node.create_subscription(self.Image, "/top_cam", self._on_img, qos_profile_sensor_data)
        c0 = dict(self.counts)
        time.sleep(sec)
        out = {k: (self.counts[k] - c0[k]) / sec for k in self.counts}
        if sub is not None:
            self.node.destroy_subscription(sub)
        return out

    def _on_img(self, m) -> None:
        self.counts["/top_cam"] += 1
        self.img = m

    def call(self, name: str, srv, req, timeout: float = 10.0):
        cli = self.node.create_client(srv, name)
        try:
            if not cli.wait_for_service(timeout_sec=3.0):
                return None
            fut = cli.call_async(req)
            t0 = time.monotonic()
            while not fut.done() and time.monotonic() - t0 < timeout:
                time.sleep(0.05)
            return fut.result() if fut.done() else None
        finally:
            self.node.destroy_client(cli)

    def trigger(self, name: str):
        return self.call(name, self.Trigger, self.Trigger.Request())

    def services_up(self) -> bool:
        names = {n for n, _ in self.node.get_service_names_and_types()}
        return {"/pickplace/ready", "/pickplace/start", "/pickplace/stop"} <= names

    def fresh_cube(self, max_age: float = 0.5):
        """[x, y, yaw, valid, stamp] 중 유효 검출만. (수신 시각 대신 카운터 증가로 신선도 판단)"""
        c0 = self.counts["/cube_obs"]
        time.sleep(max_age)
        if self.counts["/cube_obs"] == c0 or self.cube is None or self.cube[3] < 0.5:
            return None
        return self.cube


# ---------------------------------------------------------------- 단계들
def step_preflight(ros: Ros) -> bool:
    title("① 사전 점검 (자동)")
    allok = True
    for name, passed, detail in check_files() + check_clock():
        (ok if passed else bad)(f"{name}: {detail}")
        allok &= passed
    j_ok, j_msg = check_jetson()
    (ok if j_ok else bad)(f"Jetson 노드({JETSON_HOST}): {j_msg}")
    if not j_ok:
        note("Jetson 에서: TEAM_ID=7 source ~/termproject_ws/jetson_env.sh 후 빠진 노드만 setsid nohup 으로 기동 (docs/37 §3 Step 1-2)")
        note("arm_io 를 새로 띄우거나 끌 때는 반드시 팔을 손으로 받친다")
    allok &= j_ok
    rate = ros.rates(3.0)
    for k in ("/top_cam", "/real/joint_states"):
        r_ok = rate[k] >= 19.5
        (ok if r_ok else bad)(f"{k} {rate[k]:.1f} Hz (기준 ≥ 19.5)")
        allok &= r_ok
    if not allok:
        note("✘ 항목을 해결한 뒤 다시 실행하세요. 시간 동기화가 켜져 있으면: sudo systemctl disable --now systemd-timesyncd")
    return allok


def _start(cmd: list[str], name: str) -> tuple[subprocess.Popen, Path]:
    CONSOLE_DIR.mkdir(parents=True, exist_ok=True)
    log = CONSOLE_DIR / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.log"
    fh = log.open("w", encoding="utf-8")
    p = subprocess.Popen([sys.executable, "-u", *cmd], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    return p, log


def _stop_pids(pp: list[int]) -> None:
    for pid in pp:
        try:
            os.kill(pid, signal.SIGINT)
        except ProcessLookupError:
            pass
    t0 = time.time()
    while time.time() - t0 < 8 and any(Path(f"/proc/{p}").exists() for p in pp):
        time.sleep(0.2)
    for pid in pp:
        if Path(f"/proc/{pid}").exists():
            os.kill(pid, signal.SIGKILL)


def step_launch(ros: Ros) -> Path | None:
    title("② 탐지기·러너 새로 기동")
    note("러너를 꺼도 팔은 Jetson arm_io 가 현재 자세로 붙잡고 있다(토크 유지).")
    old = pids("real/policy_runner.py") + pids("real/cube_detector.py")
    if old:
        enter(f"이미 떠 있는 탐지기/러너(pid {old})를 끄고 새로 띄웁니다")
        _stop_pids(old)
    _, det_log = _start(DETECTOR_CMD, "detector")
    _, run_log = _start(RUNNER_CMD, "runner")
    note(f"콘솔 로그: {det_log.relative_to(ROOT)}, {run_log.relative_to(ROOT)}")
    t0 = time.time()
    while time.time() - t0 < 60:
        if ros.services_up() and ros.counts["/cube_obs"] > 0:
            break
        time.sleep(1.0)
    rate = ros.rates(3.0, with_image=False)
    first = run_log.read_text(encoding="utf-8", errors="replace")
    loaded = "trim_ki=3.50" in first and "approach=front_tilt" in first
    (ok if ros.services_up() else bad)("러너 서비스 /pickplace/{ready,start,stop}")
    (ok if loaded else bad)("러너 시작 로그 trim_ki=3.50, approach=front_tilt")
    (ok if rate["/cube_obs"] >= 19.5 else bad)(f"/cube_obs {rate['/cube_obs']:.1f} Hz (기준 ≥ 19.5)")
    if not (ros.services_up() and loaded and rate["/cube_obs"] >= 19.5):
        note(f"로그를 확인하세요: tail -n 30 {run_log.relative_to(ROOT)}")
        return None
    return run_log


def step_camera(ros: Ros, off: np.ndarray) -> bool:
    # 토크 OFF 휴식 자세의 팔은 판 가운데(목표 영역 포함)를 덮는다(12/17 2차 리허설: 목표 중심 점검 '큐브 미검출',
    # 보정점 6개 가림). 그래서 토크 ON 뒤 준비 자세에서 사진·yaw·목표 중심을 본다(회차 시작 화면과 같은 조건).
    title("④ 준비 자세 + 카메라 정렬 확인 (12/17 실패 원인)")
    note("작업판에 큐브 외 물건이 없게 합니다. 팔을 준비 자세로 올려 판을 비운 뒤 사진을 찍습니다.")
    while True:
        enter("팔을 준비 자세로 보냅니다 (팔 주변 비우기)")
        if _ready(ros):
            break
    measure_map = None
    while True:
        if not (_camera_overlay(ros) and _camera_yaw(ros)):
            continue
        if measure_map is None:
            measure_map = yes("리허설용 판독 오차 지도를 잴까요? (목표 중심 기준 ≤ 2 mm)", default=False)
        if not measure_map:
            _goal_center_check(ros, off)
            allow_trials = True
        else:
            allow_trials = _reading_error_map(ros, off)
            if allow_trials is None:
                continue
        note("확인이 끝나면 큐브를 판에서 치웁니다. 팔은 준비 자세를 유지합니다.")
        return allow_trials


def _camera_overlay(ros: Ros) -> bool:
    import cv2
    from cv_bridge import CvBridge

    while True:
        enter("카메라 사진을 찍어 보정점을 겹쳐 봅니다")
        ros.img = None
        ros.rates(1.5)
        if ros.img is None:
            bad("/top_cam 영상을 받지 못했습니다")
            continue
        img = CvBridge().imgmsg_to_cv2(ros.img, "bgr8")
        pts = yaml.safe_load(HOMOGRAPHY.read_text(encoding="utf-8"))["points_px"]
        for u, v in pts:
            cv2.circle(img, (int(round(u)), int(round(v))), 5, (0, 0, 255), 1)
            cv2.circle(img, (int(round(u)), int(round(v))), 1, (0, 0, 255), -1)
        CONSOLE_DIR.mkdir(parents=True, exist_ok=True)
        out = CONSOLE_DIR / f"camera_check_{datetime.now():%Y%m%d_%H%M%S}.png"
        cv2.imwrite(str(out), img)
        _open_image(out)
        note(f"사진: {out.relative_to(ROOT)} (자동으로 열리지 않으면 직접 여세요)")
        if yes("빨간 동그라미 24개가 모두 체커 칸의 꼭짓점(흑백 교차점)에 놓여 있나요?"):
            return True
        bad("카메라가 보정 때 자세에서 틀어졌습니다. 카메라를 손으로 조금씩 움직여 동그라미가 꼭짓점에 맞게 하세요.")
        note("homography.yaml 은 절대 수정하지 않습니다. 맞출 때까지 이 단계를 반복합니다.")


def _camera_yaw(ros: Ros) -> bool:
    while True:
        enter("큐브를 체커 줄과 나란히(돌리지 않고) 시작 영역 아무 데나 놓았으면")
        yaws = []
        for _ in range(6):
            c = ros.fresh_cube()
            if c is not None:
                yaws.append(math.degrees(c[2]))
        if not yaws:
            bad("큐브가 검출되지 않습니다. 위치를 확인하세요.")
            continue
        yaw = float(np.median(yaws))
        if abs(yaw) <= 5.0:
            ok(f"나란한 큐브가 yaw {yaw:+.1f}° 로 읽힘 (기준 ±5°)")
            return True
        bad(f"나란한 큐브가 yaw {yaw:+.1f}° 로 읽힘 → 카메라가 틀어짐. 사진 단계부터 다시 맞춥니다.")
        return False


def _goal_center_check(ros: Ros, off: np.ndarray) -> None:
    if yes("목표 중심 점검도 할까요? (큐브를 목표 중심 (0.390, 0.000)에 두고 위치 오차 확인)"):
        while True:
            enter("큐브를 목표 영역 중심(빨간 점에서 위로 두 칸 꼭짓점)에 놓았으면")
            xs = [c for c in (ros.fresh_cube() for _ in range(6)) if c is not None]
            if xs:
                break
            bad("큐브 미검출 (3 s 동안 유효 검출 0) — 팔·손이 목표 영역을 가리지 않는지, 큐브가 판 위에 있는지 확인")
            if not yes("다시 점검할까요?"):
                return
        x = float(np.median([c[0] for c in xs])) - off[0]
        y = float(np.median([c[1] for c in xs])) - off[1]
        err = math.hypot(x - GOAL_XY[0], y - GOAL_XY[1]) * 1e3
        (ok if err <= 3.0 else bad)(
            f"목표 중심 판독 ({x:.4f}, {y:+.4f}), 오차 {err:.1f} mm (기준 ≤ 3 mm, 검출 {len(xs)}/6)")


def reading_map_points(calibration: dict) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """목표 중심을 먼저 재고, 같은 Y에서 X별 오차를 비교할 수 있게 점을 고른다."""
    pixels = {tuple(np.round(xy, 6)): tuple(uv) for xy, uv in
              zip(calibration["points_base"], calibration["points_px"], strict=True)}
    # 가까운 쪽 −Y 꼭짓점은 보정점 목록에 없다. 실제 위치는 체커 격자로 정하고,
    # 역변환은 안내 이미지에서 그 꼭짓점에 표시할 픽셀을 구할 때만 쓴다.
    near_minus_y = (0.27, -0.06)
    if near_minus_y not in pixels:
        uvw = np.linalg.solve(np.asarray(calibration["H"]), [*near_minus_y, 1.0])
        pixels[near_minus_y] = tuple(uvw[:2] / uvw[2])
    ordered_xy = [(0.39, 0.0), near_minus_y, (0.27, 0.06),
                  (0.33, -0.06), (0.33, 0.0), (0.33, 0.06), (0.39, -0.06), (0.39, 0.06)]
    return [(xy, pixels[xy]) for xy in ordered_xy]


def reading_error(samples, actual_xy, off) -> tuple[np.ndarray, np.ndarray, int] | None:
    """유효 검출의 축별 중앙값에서 정책 오프셋을 빼고 판독−실제 오차를 구한다."""
    valid_xy = [c[:2] for c in samples if len(c) >= 4 and c[3] >= 0.5 and
                math.isfinite(c[3]) and all(map(math.isfinite, c[:2]))]
    if not valid_xy:
        return None
    observed = np.median(valid_xy, axis=0) - off
    return observed, (observed - actual_xy) * 1e3, len(valid_xy)


def reading_error_row(number: int, actual_xy, result, received: int) -> str:
    x, y = actual_xy
    if result is None:
        return f"| {number} | {x:.3f} | {y:+.3f} | — | — | — | — | — | 0/{received} |"
    (obs_x, obs_y), (dx, dy), valid = result
    return (f"| {number} | {x:.3f} | {y:+.3f} | {obs_x:.4f} | {obs_y:+.4f} | "
            f"{dx:+.2f} | {dy:+.2f} | {math.hypot(dx, dy):.2f} | {valid}/{received} |")


def _reading_map_guide(ros: Ros, points, stamp: str) -> None:
    import cv2
    from cv_bridge import CvBridge

    img = CvBridge().imgmsg_to_cv2(ros.img, "bgr8").copy()
    for number, (_, (u, v)) in enumerate(points, 1):
        px, py = round(u), round(v)
        cv2.circle(img, (px, py), 5, (0, 255, 255), 2)
        cv2.putText(img, str(number), (px + 7, py - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 255), 2, cv2.LINE_AA)
    out = CONSOLE_DIR / f"reading_map_{stamp}.png"
    if cv2.imwrite(str(out), img):
        _open_image(out)
        note(f"번호로 표시한 체커 꼭짓점 사진: {out.relative_to(ROOT)}")


def _measure_reading_point(ros: Ros, number: int, actual_xy, off):
    x, y = actual_xy
    location = {1: "목표 중심", 2: "4번에서 로봇 쪽으로 체커 1칸"}.get(number)
    label = f" · {location}" if location else ""
    while True:
        enter(f"{number}번 ({x:.3f}, {y:+.3f}) m{label} 위에 큐브 중심을 맞추고 손을 뺐으면")
        samples = ros.sample_cube()
        result = reading_error(samples, actual_xy, off)
        if result is not None:
            (obs_x, obs_y), (dx, dy), valid = result
            note(f"{number}번 판독 ({obs_x:.4f}, {obs_y:+.4f}) m · "
                 f"Δx {dx:+.2f}, Δy {dy:+.2f} mm · 거리 {math.hypot(dx, dy):.3f} mm · 검출 {valid}/{len(samples)}")
            if yes("큐브가 안내한 꼭짓점에 놓였으면 이 측정을 기록할까요? (n=재배치·재측정)"):
                return result, len(samples)
        else:
            bad(f"3 s 동안 유효 검출 0/{len(samples)} — 손·팔 가림과 큐브 위치를 확인하세요.")
            if not yes("이 점을 다시 잴까요?"):
                return None, len(samples)


def _reading_error_map(ros: Ros, off: np.ndarray) -> bool | None:
    """True면 시험으로 진행, False면 진단 지도 작성 후 종료, None이면 재정렬."""
    title("④ 리허설용 판독 오차 지도")
    points = reading_map_points(yaml.safe_load(HOMOGRAPHY.read_text(encoding="utf-8")))
    stamp = f"{datetime.now():%Y%m%d_%H%M%S_%f}"
    _reading_map_guide(ros, points, stamp)
    note("큐브를 체커 줄과 나란히 두고, 큐브 중심을 번호가 있는 실제 꼭짓점에 맞춥니다.")
    goal_xy = points[0][0]
    goal, received = _measure_reading_point(ros, 1, goal_xy, off)
    if goal is None:
        note("목표 중심 판독을 확인할 수 없습니다. 보정점 사진부터 다시 확인합니다.")
        return None
    _, delta, _ = goal
    err = math.hypot(*delta)
    within_limit = err <= MAP_GOAL_LIMIT_MM or math.isclose(err, MAP_GOAL_LIMIT_MM, rel_tol=0.0, abs_tol=1e-9)
    (ok if within_limit else bad)(
        f"목표 중심 기준 ≤ {MAP_GOAL_LIMIT_MM:g} mm {'통과' if within_limit else '초과'}")
    if not within_limit:
        if not yes("현재 정렬 상태에서 진단용 8점 지도만 저장하고 종료할까요? (Enter=재정렬)", default=False):
            note("큐브 중심과 카메라 보정점 정렬을 확인한 뒤 재측정합니다.")
            return None

    path = LOG_DIR / f"eval_{stamp}_reading_error_map.md"
    note(f"판독 오차 지도: {path.relative_to(ROOT)}")
    goal_status = "통과" if within_limit else "기준 초과 · 진단용"
    with path.open("x", encoding="utf-8") as report:
        report.write("# 판독 오차 지도\n\n"
                     f"- 목표 중심 거리 오차: {err:.3f} mm (기준 ≤ {MAP_GOAL_LIMIT_MM:g} mm) — {goal_status}\n"
                     f"- 제거한 detector.xy_offset_m: [{off[0]:.6f}, {off[1]:.6f}]\n"
                     "- 점마다 3 s 수집. Δ = 오프셋을 제거한 판독값 − 체커 실제 좌표.\n\n"
                     "| 점 | 실제 x (m) | 실제 y (m) | 판독 x (m) | 판독 y (m) | "
                     "Δx (mm) | Δy (mm) | 거리 오차 (mm) | 유효/수신 |\n"
                     "|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        report.write(reading_error_row(1, goal_xy, goal, received) + "\n")
        report.flush()
        for number, (actual_xy, _) in enumerate(points[1:], 2):
            result, received = _measure_reading_point(ros, number, actual_xy, off)
            report.write(reading_error_row(number, actual_xy, result, received) + "\n")
            report.flush()
    if not within_limit:
        note("진단용 지도를 저장했습니다. 목표 중심 기준 초과로 시험 회차 전에 종료합니다.")
    return within_limit


def _open_image(p: Path) -> None:
    try:
        w = subprocess.run(["wslpath", "-w", str(p)], capture_output=True, text=True).stdout.strip()
        subprocess.Popen(["explorer.exe", w], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


def step_torque(ros: Ros) -> bool:
    title("③ 토크 ON")
    note("팔 주변에 손·물건이 없게 합니다. 켜는 순간 팔은 현재 자세를 유지합니다.")
    enter("토크를 켭니다")
    for attempt in (1, 2):
        res = ros.call("/robot/set_torque", ros.SetBool, ros.SetBool.Request(data=True))
        if res is not None and res.success:
            ok(f"토크 ON ({res.message})")
            return True
        msg = "서비스 응답 없음" if res is None else res.message
        bad(f"토크 ON 실패 ({attempt}/2): {msg}")
        if attempt == 1:
            note("첫 켜기에서 'servo 5' 실패는 12/17에도 있었고 재시도로 해결됐습니다(docs/41 §6). 1회만 재시도합니다.")
            time.sleep(1.0)
    note("두 번 실패: wrist_roll(서보 5) 케이블·전원을 점검한 뒤 도구를 다시 실행하세요.")
    return False


def _ready(ros: Ros) -> bool:
    res = ros.trigger("/pickplace/ready")
    if res is None or not res.success:
        bad(f"/pickplace/ready 실패: {None if res is None else res.message}")
        return False
    m = re.search(r"T=([\d.]+)s", res.message)
    wait = (float(m.group(1)) if m else 6.0) + 1.0
    t0 = time.time()
    while time.time() - t0 < wait:
        print(f"\r  준비 자세로 이동 중… {wait - (time.time() - t0):4.1f} s ", end="", flush=True)
        time.sleep(0.2)
    print()
    ok("준비 자세 도착 (그리퍼 열림)")
    return True


def _live_placement(ros: Ros, off: np.ndarray) -> bool:
    print("  평가자가 큐브를 놓는 동안 실시간 판독을 보여 줍니다. 놓은 뒤 Enter (q=종료).", flush=True)
    seen = False
    while True:
        c = ros.fresh_cube(0.3)
        if c is None:
            line = f"{R}큐브 미검출{N}"
        else:
            x, y = c[0] - off[0], c[1] - off[1]
            inr = (SPAWN_X[0] - SPAWN_TOL <= x <= SPAWN_X[1] + SPAWN_TOL
                   and SPAWN_Y[0] - SPAWN_TOL <= y <= SPAWN_Y[1] + SPAWN_TOL)
            seen = True
            line = (f"x={x:.3f} y={y:+.3f} 표시yaw={math.degrees(c[2]):+5.1f}°  "
                    + (f"{G}시작 범위 안{N}" if inr else f"{Y}시작 범위 밖(X 0.27~0.33, Y ±0.06){N}")
                    + (f" {Y}· 정책 관측 ({c[0]:.3f}, {c[1]:+.3f})이 학습 범위 밖(성공률 낮음){N}"
                       if inr and obs_outside(c[0], c[1]) else ""))
        print(f"\r  {line}            ", end="", flush=True)
        if enter_pressed():
            print()
            if seen and c is not None:
                return True
            bad("큐브가 보이지 않습니다. 큐브 위치를 확인하세요.")


def runner_trial_info(log_text: str, csv_name: str) -> dict | None:
    """러너 콘솔에서 이 CSV 회차의 번호·종료 사유·복구 트리거를 찾는다 (종료 전이면 end=None)."""
    m = re.search(r"trial (\d+) started, log " + re.escape(csv_name), log_text)
    if not m:
        return None
    n = int(m.group(1))
    rest = log_text[m.end():]
    e = re.search(rf"trial {n} end: ([^\n]+)", rest)
    seg = rest[: e.start()] if e else rest
    trig = re.findall(r"recovery state: \S+ -> \S+ \(count=\d+, trigger=(\w+)\)", seg)
    return {"n": n, "end": e.group(1).strip() if e else None,
            "recovery": sorted({t for t in trig if t != "None"})}


def _read(p: Path | None) -> str:
    return "" if p is None or not p.exists() else p.read_text(encoding="utf-8", errors="replace")


def _start_frames(stamp: str) -> str | None:
    """시험 프레임 저장(5 Hz, 40 s) — 실패 원인을 눈으로 확인하기 위함. 로봇 명령 없음."""
    session = f"eval_{stamp}"
    CONSOLE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with (CONSOLE_DIR / f"frames_{stamp}.log").open("w", encoding="utf-8") as fh:
            subprocess.Popen([sys.executable, "real/lab/capture_frames.py", "--session", session, "--tag", "trial",
                              "--hz", "5", "--sec", "40"], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
    except OSError:
        return None
    return f"logs/yolo/real/{datetime.now():%Y%m%d}/{session}"


MIN_TRIAL_S = 31.0          # 러너 로그를 모를 때: 30 s 상한 + 여유가 지나기 전에는 절대 끝났다고 보지 않는다


def _run_trial(ros: Ros, runner_log: Path | None) -> Path | None:
    res = ros.trigger("/pickplace/start")
    if res is None or not res.success:
        bad(f"/pickplace/start 거부: {None if res is None else res.message}")
        return None
    m = re.search(r"log (\S+\.csv)", res.message)
    path = LOG_DIR / m.group(1) if m else None
    ok(res.message)
    stopped = {"v": False}

    def on_int(*_):
        stopped["v"] = True

    old = signal.signal(signal.SIGINT, on_int)
    try:
        t0 = time.time()
        last_size, still_since = -1, time.time()
        while True:
            elapsed = time.time() - t0
            if stopped["v"]:
                ros.trigger("/pickplace/stop")
                print()
                bad("비상 정지(/pickplace/stop) — 팔은 현재 자세 유지")
                break
            info = runner_trial_info(_read(runner_log), path.name) if path is not None else None
            if info is not None:
                if info["end"] is not None:
                    print()
                    break
            elif runner_log is None or elapsed > 3.0:
                # 러너 로그를 모르거나 이 회차 시작 줄이 없을 때: 31 s 이후 CSV 가 2 s 이상 안 자라면 종료
                size = path.stat().st_size if path and path.exists() else 0
                if size != last_size:
                    last_size, still_since = size, time.time()
                if elapsed >= MIN_TRIAL_S and time.time() - still_since > 2.0:
                    print()
                    break
            if elapsed > 60.0:
                print()
                bad("러너 종료 기록을 60 s 동안 찾지 못했습니다. 러너 콘솔을 확인하세요.")
                break
            print(f"\r  시험 진행 중… {elapsed:5.1f} s  (끝날 때까지 기다림, Ctrl+C = 비상 정지)", end="", flush=True)
            time.sleep(0.2)
    finally:
        signal.signal(signal.SIGINT, old)
    time.sleep(0.5)                     # 러너가 CSV 를 닫은 뒤 읽는다
    return path


def _fmt(v, spec: str) -> str:
    return "-" if v is None else format(v, spec)


def score(csv_path: Path, off, runner_text: str) -> dict:
    s = summarize_trial(csv_path, off)
    info = runner_trial_info(runner_text, csv_path.name) or {}
    s["runner_n"] = info.get("n")
    s["reason"] = info.get("end") or "-"
    s["recovery"] = info.get("recovery") or []
    s.setdefault("frames", "-")
    return s


def write_results(path: Path, rows: list[dict], off) -> None:
    head = ("| 순서 | 러너 회차 | 시작 (x, y, 표시 yaw) | 범위 | 들기 | 개방 확인 t | 최종 위치 | 여유 mm | 2초 유지 | 준비 복귀 "
            "| 복구 | 판정 | 종료 사유 | CSV | 프레임 |\n"
            "|:-:|:-:|---|:-:|:-:|:-:|---|--:|:-:|:-:|---|---|---|---|---|\n")
    body = ""
    for i, s in enumerate(rows, 1):
        st, fin = s["start"], s["final"]
        body += (f"| {i} | {_fmt(s['runner_n'], 'd')} | "
                 f"{'-' if st is None else f'({st[0]:.3f}, {st[1]:+.3f}, {st[2]:+.0f}°)'} | "
                 f"{('O' if s['start_in_range'] else 'X') + (' 관측밖' if s.get('obs_outside') else '')} | "
                 f"{'O' if s['lift'] else 'X'} | "
                 f"{_fmt(s['open_t'], '.1f')} | "
                 f"{'-' if fin is None else f'({fin[0]:.3f}, {fin[1]:+.3f})'}"
                 f"{' 손 안' if s.get('in_hand') else ''} | "
                 f"{'-' if s.get('in_hand') else _fmt(s['margin_mm'], '+.1f')} | {s['hold_s']:.1f} s | "
                 f"{'O' if 'ready reached' in s['reason'] else 'X'} | {', '.join(s['recovery']) or '-'} | "
                 f"{stage_text(s)} | {s['reason']} | {s['csv']} | {s['frames']} |\n")
    n_ok = sum(1 for s in rows if s["success"])
    path.write_text(f"# 검사 회차 기록 {datetime.now():%Y-%m-%d %H:%M}\n\n"
                    f"판정에 쓴 detector.xy_offset_m: [{off[0]:.3f}, {off[1]:.3f}] (CSV 좌표에서 빼서 실제 좌표로 봄)\n\n" + head + body
                    + f"\n성공(밑면 전체 목표 안 + 해제 + 2초 유지) {n_ok}/{len(rows)}\n", encoding="utf-8")


def show_result(s: dict, i: int) -> None:
    title(f"회차 {i} (러너 {_fmt(s['runner_n'], 'd')}) 결과: {stage_text(s)}")
    if s.get("obs_outside"):
        note("시작 위치가 정책 관측으로는 학습 범위 밖이었습니다(보정 오프셋 포함) — docs/42 §4-3")
    (ok if s["lift"] else bad)("들어 올림")
    (ok if s["open_t"] is not None else bad)(f"그리퍼 개방 확인 t={_fmt(s['open_t'], '.1f')} s")
    if s.get("in_hand") and s["final"] is not None:
        bad(f"최종 위치 ({s['final'][0]:.3f}, {s['final'][1]:+.3f}): 큐브를 손에 쥔 채 종료"
            f"(추정 높이 {s['final_z_mm']:.0f} mm) — 놓지 않아 안착 판정 대상 아님")
    elif s["margin_mm"] is not None:
        (ok if s["margin_mm"] > 0 else bad)(
            f"최종 위치 ({s['final'][0]:.3f}, {s['final'][1]:+.3f}), 목표 경계 여유 {s['margin_mm']:+.1f} mm")
    (ok if s["hold_s"] >= 2.0 else bad)(f"놓은 뒤 목표 안 유지 {s['hold_s']:.1f} s (기준 2.0 s)")
    if s["recovery"]:
        note(f"복구 동작 발생: {', '.join(s['recovery'])}")
    note(f"종료 사유: {s['reason']}  /  프레임: {s['frames']}")


def step_trials(ros: Ros, off: np.ndarray, runner_log: Path | None, n: int, frames: bool) -> list[dict]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out_md = LOG_DIR / f"eval_{datetime.now():%Y%m%d_%H%M%S}_results.md"
    if runner_log is None:
        note("러너 콘솔 로그를 모릅니다 → 회차마다 31 s 이상 기다린 뒤 결과를 판정합니다.")
    rows: list[dict] = []
    i = 0
    while True:
        i += 1
        title(f"⑤ 회차 {i}" + (f" / {n}" if i <= n else " (추가)"))
        enter("팔을 준비 자세로 보냅니다 (팔 주변 비우기)")
        if not _ready(ros):
            note("다시 시도하려면 Enter")
            i -= 1
            continue
        if not _live_placement(ros, off):
            continue
        enter(f"회차 {i} 시작 — 이후 30초 동안 아무것도 만지지 않습니다")
        fdir = _start_frames(f"{datetime.now():%H%M%S}") if frames else None
        path = _run_trial(ros, runner_log)
        if path is None or not path.exists():
            note("시작되지 않았습니다. 같은 회차를 처음부터 다시 진행합니다.")
            i -= 1
            continue
        s = score(path, off, _read(runner_log))
        s["frames"] = fdir or "-"
        rows.append(s)
        write_results(out_md, rows, off)
        show_result(s, i)
        note(f"기록: {out_md.relative_to(ROOT)}")
        if i >= n and not yes("추가 회차를 진행할까요?", default=False):
            break
    return rows


def rescore(csvs: list[str], off) -> Path:
    """사후 재판정: 지정 CSV 들을 콘솔 로그 전체와 대조해 결과표를 다시 쓴다 (ROS 불필요)."""
    text = "\n".join(_read(p) for p in sorted(CONSOLE_DIR.glob("runner_*.log")))
    rows = [score(Path(c), off, text) for c in csvs]
    out = LOG_DIR / f"eval_rescore_{datetime.now():%Y%m%d_%H%M%S}_results.md"
    write_results(out, rows, off)
    for i, s in enumerate(rows, 1):
        show_result(s, i)
    return out


def step_finish(ros: Ros) -> None:
    title("⑥ 종료")
    if yes("토크를 끌까요? (먼저 한 손으로 팔을 받치세요 — 토크가 풀리면 팔이 떨어집니다)", default=False):
        ros.trigger("/pickplace/stop")
        res = ros.call("/robot/set_torque", ros.SetBool, ros.SetBool.Request(data=False))
        (ok if res is not None and res.success else bad)("토크 OFF")
    if yes("PC 의 탐지기·러너를 끌까요?", default=False):
        _stop_pids(pids("real/policy_runner.py") + pids("real/cube_detector.py"))
        ok("탐지기·러너 종료")
    note("Jetson 노드는 docs/40 §0 순서대로 정리합니다.")


class Tee:
    """화면 출력을 그대로 보여 주면서 색 코드를 뺀 사본을 파일에 남긴다."""

    def __init__(self, stream, path: Path) -> None:
        self.stream, self.fh = stream, path.open("a", encoding="utf-8")

    def write(self, s: str) -> int:
        self.stream.write(s)
        self.fh.write(re.sub(r"\033\[[0-9;]*m", "", s).replace("\r", "\n"))
        self.fh.flush()
        return len(s)

    def flush(self) -> None:
        self.stream.flush()

    def isatty(self) -> bool:
        return self.stream.isatty()

    def fileno(self) -> int:
        return self.stream.fileno()


# ---------------------------------------------------------------- 자체 점검
def selftest() -> int:
    """로봇 없이: 설정 점검 + 12/17 실물 CSV 판정 + 러너 콘솔 파싱(종료 판정의 근거)."""
    fails = []
    for name, passed, detail in check_files():
        print(("PASS " if passed else "FAIL ") + f"{name}: {detail}")
        if not passed:
            fails.append(name)
    # 12/17 오후 회차 4 = 보정 전(미개방), 5 = 보정 후 미개방, 6~10 = 안착 성공(docs/41 §4-2)
    expect = {4: False, 5: False, 6: True, 7: True, 8: True, 9: True, 10: True}
    for n, want in expect.items():
        p = next(iter(sorted(LOG_DIR.glob(f"20261217_17*_trial{n}.csv"))), None)
        if p is None:
            print(f"SKIP trial{n}: CSV 없음")
            continue
        s = summarize_trial(p, [0.0, 0.0] if n <= 4 else LOG_OFFSET_1217)
        good = s["success"] == want and s["lift"] and (not want or (s["margin_mm"] or -1) > 5.0)
        print(("PASS " if good else "FAIL ") + f"trial{n}: {stage_text(s)}, margin={s['margin_mm']}, hold={s['hold_s']:.1f}s")
        if not good:
            fails.append(f"trial{n}")
    # 12/17 2차 리허설(18:30): 1 = 완전 성공, 2·4 = 큐브를 쥔 채 30 s 종료(손 안 → 안착 여유를 ✔로 보이면 안 됨)
    expect2 = {1: (True, False), 2: (False, True), 4: (False, True)}
    for n, (want, want_hand) in expect2.items():
        p = next(iter(sorted(LOG_DIR.glob(f"20261217_183*_trial{n}.csv"))), None)
        if p is None:
            print(f"SKIP 2차 trial{n}: CSV 없음")
            continue
        s = summarize_trial(p, LOG_OFFSET_1217)
        good = s["success"] == want and s["lift"] and s["in_hand"] == want_hand
        print(("PASS " if good else "FAIL ") + f"2차 trial{n}: {stage_text(s)}, in_hand={s['in_hand']}, "
              f"z={s['final_z_mm']:.0f}mm")
        if not good:
            fails.append(f"r2trial{n}")
    # 12/17 3차 리허설(18:42): 1 = 완전 성공(관측 안), 2·4 = 실제 x 0.329 → 관측 0.337 (학습 범위 밖)
    expect3 = {1: (True, False), 2: (False, True), 4: (False, True)}
    for n, (want, want_out) in expect3.items():
        p = next(iter(sorted(LOG_DIR.glob(f"20261217_184*_trial{n}.csv"))), None)
        if p is None:
            print(f"SKIP 3차 trial{n}: CSV 없음")
            continue
        s = summarize_trial(p, LOG_OFFSET_1217)
        good = s["success"] == want and s["obs_outside"] == want_out
        print(("PASS " if good else "FAIL ") + f"3차 trial{n}: {stage_text(s)}, obs_outside={s['obs_outside']}")
        if not good:
            fails.append(f"r3trial{n}")
    log = ("[INFO] trial 3 started, log a_trial3.csv\n[INFO] trial 3 end: place success & ready reached\n"
           "[INFO] trial 4 started, log b_trial4.csv\n"
           "[INFO] recovery state: POLICY -> OPEN (count=1, trigger=empty_close)\n"
           "[INFO] recovery state: WAIT_DETECT -> POLICY (count=1, trigger=None)\n")
    cases = [
        (runner_trial_info(log, "a_trial3.csv"), {"n": 3, "end": "place success & ready reached", "recovery": []}),
        (runner_trial_info(log, "b_trial4.csv"), {"n": 4, "end": None, "recovery": ["empty_close"]}),  # 진행 중 → 종료 아님
        (runner_trial_info(log + "[INFO] trial 4 end: time limit 30 s\n", "b_trial4.csv"),
         {"n": 4, "end": "time limit 30 s", "recovery": ["empty_close"]}),
        (runner_trial_info(log, "c_trial5.csv"), None),
    ]
    for k, (got, want) in enumerate(cases, 1):
        print(("PASS " if got == want else "FAIL ") + f"러너 콘솔 파싱 {k}: {got}")
        if got != want:
            fails.append(f"parse{k}")
    samples = [(0.330, -0.063, 0.0, 1.0), (0.341, -0.062, 0.0, 1.0),
               (0.342, -0.090, 0.0, 1.0), (0.0, 0.0, 0.0, 0.0),
               (float("nan"), 0.0, 0.0, 1.0), (0.0,)]
    actual = (0.33, -0.06)
    off = (0.008, -0.001)
    row = reading_error_row(4, actual, reading_error(samples, actual, off), len(samples))
    missing = reading_error_row(4, actual, reading_error(samples[3:], actual, off), 3)
    map_ok = (row == "| 4 | 0.330 | -0.060 | 0.3330 | -0.0620 | +3.00 | -2.00 | 3.61 | 3/6 |" and
              missing == "| 4 | 0.330 | -0.060 | — | — | — | — | — | 0/3 |")
    print(("PASS " if map_ok else "FAIL ") + f"판독 오차 지도 계산: {row}; 미검출 {missing}")
    if not map_ok:
        fails.append("reading_error_map")
    print("SELFTEST " + ("PASS" if not fails else f"FAIL {fails}"))
    return 0 if not fails else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--resume", action="store_true", help="점검·기동·카메라·토크를 건너뛰고 회차부터")
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--no-frames", action="store_true", help="회차 프레임 저장 끄기")
    ap.add_argument("--rescore", nargs="+", metavar="CSV", help="지난 회차 CSV 를 다시 판정해 결과표 작성 (ROS 불필요)")
    ap.add_argument("--offset", nargs=2, type=float, metavar=("DX", "DY"),
                    help="--rescore 때 그 CSV 를 기록할 당시의 xy_offset_m (기본: 지금 real.yaml 값). 12/17 리허설 1~3 은 0.008 0")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    off = xy_offset(load_real_cfg())
    if args.rescore:
        if args.offset:
            off = np.asarray(args.offset, dtype=float)
        out = rescore(args.rescore, off)
        print(f"\n결과표: {out.relative_to(ROOT)}")
        return 0

    CONSOLE_DIR.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(sys.stdout, CONSOLE_DIR / f"eval_day_{datetime.now():%Y%m%d_%H%M%S}.log")
    print(f"{B}검사 당일 진행 도우미{N} — 안내대로 Enter 를 누르면 됩니다. 언제든 q 로 종료, 시험 중 Ctrl+C 는 비상 정지.")
    ros = Ros()
    runner_log = None
    try:
        if not args.resume:
            if not step_preflight(ros):
                return 1
            runner_log = step_launch(ros)
            if runner_log is None:
                return 1
            if not step_torque(ros):
                return 1
            if not step_camera(ros, off):
                return 0
        else:
            if not ros.services_up():
                bad("러너가 떠 있지 않습니다. --resume 없이 처음부터 실행하세요.")
                return 1
            stale = stale_nodes(REAL_YAML.stat().st_mtime)
            if stale:
                bad(f"{'·'.join(stale)}가 real.yaml 을 바꾸기 전에 시작됐습니다 → 바뀐 설정이 적용되지 않은 상태입니다.")
                note("--resume 없이 `bash eval_day.sh` 로 다시 실행해 ② 단계에서 재기동하세요(팔은 토크 유지).")
                return 1
            ok_files = [c for c in check_files() if c[0].startswith("real.yaml detector.xy_offset_m")]
            for name, passed, detail in ok_files:
                (ok if passed else bad)(f"{name}: {detail}")
                if not passed:
                    return 1
            logs = sorted(CONSOLE_DIR.glob("runner_*.log"), key=lambda p: p.stat().st_mtime)
            runner_log = logs[-1] if logs else None
            if runner_log is not None:
                note(f"러너 콘솔 로그: {runner_log.relative_to(ROOT)}")
        step_trials(ros, off, runner_log, args.trials, frames=not args.no_frames)
        step_finish(ros)
    except (Quit, EOFError):
        print("\n종료합니다. 팔은 현재 자세를 유지합니다. 다시 이어서 하려면: bash eval_day.sh --resume")
    finally:
        ros.ex.shutdown()
        ros.node.destroy_node()
        ros.rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
