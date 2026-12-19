"""tools.eval_gate_x360 시험 (관문 평가 묶음의 순수 함수·설정 해석).

E1 구간 분류: 시작 x 3구간 경계, |y| center/side, yaw 90° 접기 diag/axis
E2 섹션 환경: 규정 섹션은 학습 설정의 spawn x 와 무관하게 [0.27, 0.33], 확장 섹션은 오버레이 x 만 바뀐다
E3 설정 동등성: 동결 _effective.exp 체인 load_config 결과 == 동결 run_config.yaml(_effective 제외)
E4 집계: 성공·빈 닫힘·잡고 미개방·안착 여유가 행 플래그 그대로 합산되고 격자는 seed 별/합계로 나뉜다
E5 동결 run 폴더 출력 거부

실행: python -m tests.test_eval_gate_x360
"""
from __future__ import annotations

import copy
import sys

import yaml

from pickplace.env import ROOT, deep_update, load_config
from tools.eval_gate_x360 import (REG_SPAWN_X, _count, dict_diff, main as gate_main, summarize_grid,
                                  with_spawn_x, x_bin, y_bin, yaw_class)

FROZEN_RC = yaml.safe_load((ROOT / "runs" / "A_front_p25_h1" / "run_config.yaml").read_text(encoding="utf-8"))


def test_E1_bins():
    assert x_bin(0.27) == "[0.27,0.30)" and x_bin(0.2999) == "[0.27,0.30)"
    assert x_bin(0.30) == "[0.30,0.33)" and x_bin(0.33) == "[0.33,0.36]" and x_bin(0.36) == "[0.33,0.36]"
    assert x_bin(0.37) == "out"
    assert y_bin(-0.029) == "center" and y_bin(0.03) == "side" and y_bin(-0.055) == "side"
    assert yaw_class(0) == "axis" and yaw_class(90) == "axis" and yaw_class(-178) == "axis"
    assert yaw_class(25) == "diag" and yaw_class(44) == "diag" and yaw_class(-44) == "diag" and yaw_class(135) == "diag"
    assert yaw_class(22.4) == "axis" and yaw_class(67.6) == "axis"


def test_E2_section_env():
    wide = copy.deepcopy(FROZEN_RC)
    wide["task"]["spawn"]["x"] = [0.27, 0.36]
    reg = with_spawn_x(wide, REG_SPAWN_X)
    assert reg["task"]["spawn"]["x"] == [0.27, 0.33] and wide["task"]["spawn"]["x"] == [0.27, 0.36]
    overlay = yaml.safe_load((ROOT / "config" / "exp_A_front_p25_scratch_x360.yaml").read_text(encoding="utf-8"))
    w = deep_update(copy.deepcopy(reg), overlay)
    diff = dict_diff(reg, w)
    assert diff == ["~ task.spawn.x: loaded=[0.27, 0.33] run_config=[0.27, 0.36]"], diff


def test_E3_frozen_equivalence():
    rc = copy.deepcopy(FROZEN_RC)
    chain = rc.pop("_effective")["exp"]
    assert dict_diff(load_config(*chain), rc) == []


def _row(**kw):
    base = {"success": False, "drops": 0, "end_reason": "x", "margin_mm": 0.0, "sim_time_s": 30.0,
            "closed": False, "lifted": False, "empty_close": False, "opened": False, "held_no_open": False,
            "released": False, "hold_2s": False, "dropped": False}
    base.update(kw)
    return base


def test_E4_counts():
    rows = [_row(success=True, end_reason="success", margin_mm=5.0, sim_time_s=14.0, closed=True, lifted=True,
                 opened=True, released=True, hold_2s=True, x=0.338, base_seed=0),
            _row(end_reason="grasp_fail", closed=True, empty_close=True, x=0.338, base_seed=1000),
            _row(end_reason="timeout_carrying", closed=True, lifted=True, held_no_open=True, x=0.338, base_seed=1000)]
    d = _count(rows)
    assert (d["n"], d["success"], d["empty_close"], d["held_no_open"], d["lifted"]) == (3, 1, 1, 1, 2)
    assert d["success_margin_mm_min"] == 5.0 and d["end_reasons"] == {"success": 1, "grasp_fail": 1, "timeout_carrying": 1}
    g = summarize_grid(rows)["0.338"]
    assert g["by_seed"]["0"]["success"] == 1 and g["by_seed"]["1000"]["n"] == 2 and g["total"]["n"] == 3


def test_E5_refuse_frozen_dir():
    try:
        gate_main(["--policy", "x.zip", "--exp", "config/exp_A_front_v1.yaml", "--out", "runs/A_front_p25_h1/eval_gate"])
    except SystemExit as e:
        assert "동결" in str(e)
        return
    raise AssertionError("동결 run 폴더 출력이 거부되지 않았다")


def main() -> int:
    tests = [test_E1_bins, test_E2_section_env, test_E3_frozen_equivalence, test_E4_counts, test_E5_refuse_frozen_dir]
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
