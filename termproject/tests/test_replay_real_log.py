"""tools.replay_real_log 재생 충실도 시험 (로봇·ROS 불필요, 동결 정책 읽기만).

R1 12/17 로그(완전 성공 #7 172015_trial7, 잡고 미개방 #5 171405_trial5) 앞 12 s 를 러너 경로
   (select_runner_cfg + runner_ready_pose)로 재생하면 액션 차 p95 ≤ 0.01, a_grip 차 p95 ≤ 0.01
R2 정책 바인딩: 로그 날짜 → run, --run 명시 우선, 등록 안 된 날짜는 SystemExit
R3 결함 재현 검출: by_approach 블록을 빼고(구 도구 경로) 재생하면 p95 > 0.01 이고 print_fidelity 가 경고(False)
R4 recovery_state != POLICY 행은 어댑터를 부르지 않고 건너뛴다

실행: python -m tests.test_replay_real_log
"""
from __future__ import annotations

import contextlib
import io
import sys

import yaml

from pickplace.env import ROOT
from tools.replay_real_log import (
    DEFAULT_WARN_P95, _load_trial_rows, _run_replay, load_stack, print_fidelity, replay_fidelity, resolve_run,
)

LOGS = ROOT / "logs" / "real"
SUCCESS = LOGS / "20261217_172015_trial7.csv"
NO_RELEASE = LOGS / "20261217_171405_trial5.csv"
CONFIG = ROOT / "real" / "config" / "real.yaml"
SECONDS = 12.0

_STACK: dict = {}


def _stack():
    if not _STACK:
        run = resolve_run(SUCCESS, None)
        _STACK["v"] = (run, *load_stack(CONFIG, run))
    return _STACK["v"]


def _fid(csv_path, rn_override=None, seconds=SECONDS):
    run, cfg, rn, kin, model, q_ready = _stack()
    rows = _load_trial_rows(csv_path)
    recs = _run_replay(rows, cfg, kin, model, q_ready, rn_override or rn, max_t=seconds)
    return replay_fidelity(recs, len(rows)), recs


def test_R1_fidelity_1217() -> None:
    run, _, rn, *_ = _stack()
    assert run == "A_front_p25_h1"
    assert rn.get("trim_mode") == "ref_model" and "by_approach" not in rn  # front_tilt 블록이 선택됨
    for path in (SUCCESS, NO_RELEASE):
        fid, _ = _fid(path)
        assert fid["n_policy_ticks"] >= int(SECONDS * 20) - 1, fid
        assert fid["action_diff_p95"] <= DEFAULT_WARN_P95, (path.name, fid)
        assert fid["a_grip_diff_p95"] <= DEFAULT_WARN_P95, (path.name, fid)
        print(f"  {path.stem}: action p95={fid['action_diff_p95']:.4f} max={fid['action_diff_max']:.4f} "
              f"a_grip p95={fid['a_grip_diff_p95']:.4f}")


def test_R2_binding() -> None:
    assert resolve_run(LOGS / "20261217_172015_trial7.csv", None) == "A_front_p25_h1"
    assert resolve_run(LOGS / "20261130_214814_trial1.csv", None) == "A_sym_v8"
    assert resolve_run(LOGS / "20261217_172015_trial7.csv", "A_sym_v8") == "A_sym_v8"
    try:
        resolve_run(LOGS / "20261211_145645_trial1.csv", None)
    except SystemExit as exc:
        assert "--run" in str(exc)
    else:
        raise AssertionError("unbound log date must raise SystemExit")


def test_R3_detects_missing_by_approach() -> None:
    run, cfg, rn, *_ = _stack()
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["runner"]
    rn_old = {k: v for k, v in raw.items() if k != "by_approach"}  # 구 도구: 접근 방식 블록 미적용
    fid, _ = _fid(SUCCESS, rn_override=rn_old)
    assert fid["action_diff_p95"] > DEFAULT_WARN_P95, fid
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        ok = print_fidelity(SUCCESS.stem, run, "front_tilt", fid, DEFAULT_WARN_P95)
    assert not ok and "WARNING" in err.getvalue()
    print(f"  without by_approach: action p95={fid['action_diff_p95']:.4f} (warned)")


def test_R4_skip_recovery_rows() -> None:
    run, cfg, rn, kin, model, q_ready = _stack()
    rows = _load_trial_rows(SUCCESS)[:40]
    for r in rows[10:20]:
        r["recovery_state"] = "RETREAT"
    recs = _run_replay(rows, cfg, kin, model, q_ready, rn)
    assert len(recs) == 30 and all(not (10 <= r["step"] < 20) for r in recs)


def main() -> int:
    tests = [test_R1_fidelity_1217, test_R2_binding, test_R3_detects_missing_by_approach, test_R4_skip_recovery_rows]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
