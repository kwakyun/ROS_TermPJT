"""ServoModelV2 (tools/servo_models.py) 단위 시험 (docs/26 A1d, W7).

실행: python -m tests.test_servo_model
- S1 snap 대칭·하중 0 = 기존 sim_faults.ServoModel 과 비트 동일 (무작위 명령열, step_lim 유/무, lag, sag)
- S2 play lo = hi = 0 = 이상 서보 (step_lim 안에서 명령 그대로)
- S3 play 띠 의미: 띠 안 유지, 밖이면 가까운 끝, 방향성 (elbow 실측형 [+0.002, +0.042])
- S4 하중 처짐: k·τg 만큼 띠가 이동, 호출 주기와 무관 (20 Hz vs 50 Hz 같은 정지점)
- S5 프리셋: servo_fit.yaml 에서 읽음, 미측정 관절 감도 0 / 0.5 / 1 × wrist_roll 반폭, 그리퍼 0, make_servo_model('ideal') 비트 동일
- S6 계단 재생 회귀: 저장된 step/refit 로그와 당시 Jetson 메타데이터로 집계 RMSE를 재현(빈 입력 거절)
- S7 RealisticSimRobot 덕 타이핑 속성
- S8~S10 관절별 지연·초기 상태·리셋·그리퍼 소유권·빈 검증 데이터 거절
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.servo_models import (PRESET_UNMEASURED_SCALE, SERVO_FIT_PATH, ServoModelV2,  # noqa: E402
                                load_servo_fit, make_servo_model, preset_params)

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def _legacy():
    from tools.sim_faults import ServoModel
    return ServoModel


def test_S1_snap_bit_identical() -> None:
    ServoModel = _legacy()
    rng = np.random.default_rng(0)
    cases = [dict(deadband_rad=[0.015, 0.03, 0.04, 0.015, 0.015, 0.0]), dict(deadband_rad=0.04),
             dict(deadband_rad=0.0), dict(deadband_rad=0.02, lag_steps=3, gravity_sag_rad=[0, 0.01, 0.02, 0, 0, 0])]
    worst = 0.0
    for kw in cases:
        for use_lim in (True, False):
            a, b = ServoModel(**kw), ServoModelV2(**kw)
            q0 = rng.normal(0, 0.3, 6)
            a.reset(q0)
            b.reset(q0)
            cmd = q0.copy()
            for _ in range(400):
                cmd = cmd + rng.normal(0, 0.02, 6)
                lim = np.full(6, 0.0175) if use_lim else None
                x, y = a.apply(cmd, step_lim=lim), b.apply(cmd, step_lim=lim)
                if not np.array_equal(x, y):
                    worst = max(worst, float(np.max(np.abs(x - y))))
    check("S1 snap 대칭·하중0 == ServoModel (비트 동일)", worst == 0.0, f"max diff {worst:.3e}")


def test_S2_play_zero_is_ideal() -> None:
    m = ServoModelV2(mode="play")
    m.reset(np.zeros(6))
    rng = np.random.default_rng(1)
    cmd = np.zeros(6)
    ok = True
    for _ in range(200):
        cmd = cmd + rng.uniform(-0.01, 0.01, 6)
        out = m.apply(cmd, step_lim=np.full(6, 0.0175))
        ok &= bool(np.allclose(out, cmd, atol=0, rtol=0))
    check("S2 play 띠 0 = 이상 서보", ok)


def test_S3_play_band_directional() -> None:
    lo = [0, 0, 0.002, 0, 0, 0]
    hi = [0, 0, 0.042, 0, 0, 0]
    m = ServoModelV2(mode="play", band_lo_rad=lo, band_hi_rad=hi)
    q0 = np.array([0, 0, -0.868, 0, 0, 0.0])
    m.reset(q0)
    # 실측 계단(12/07 elbow): 명령 −0.90982 에서 −0.86823 에 정지(띠 위끝 안), −0.04 계단 불이동, +0.005 계단 이동(+0.002 위)
    out = m.apply(q0 + np.array([0, 0, -0.0418, 0, 0, 0]))
    c1 = abs(out[2] - q0[2]) < 1e-12
    out = m.apply(q0 + np.array([0, 0, -0.040, 0, 0, 0]))
    c2 = abs(out[2] - q0[2]) < 1e-12
    out = m.apply(q0 + np.array([0, 0, 0.005, 0, 0, 0]))
    c3 = abs(out[2] - (q0[2] + 0.005 + 0.002)) < 1e-12
    out = m.apply(q0 + np.array([0, 0, -0.10, 0, 0, 0]))     # 크게 내리면 cmd + hi 로
    c4 = abs(out[2] - (q0[2] - 0.10 + 0.042)) < 1e-12
    check("S3 play 방향성 띠 (유지/불이동/이동+오프셋/위끝 추종)", c1 and c2 and c3 and c4, f"{c1} {c2} {c3} {c4}")


def test_S4_gravity_rate_independent() -> None:
    tg = np.array([0, 0.6, 0.33, 0, 0, 0])
    stops = []
    for hz in (20.0, 50.0):
        m = ServoModelV2(mode="play", band_lo_rad=[0, -0.03, -0.02, 0, 0, 0], band_hi_rad=[0, 0.03, 0.02, 0, 0, 0],
                         grav_k_rad_per_nm=[0, 0.065, 0.065, 0, 0, 0], gravity_fn=lambda q: tg)
        m.reset(np.zeros(6))
        lim = np.full(6, 0.35 / hz)
        cmd = np.zeros(6)
        for i in range(int(2 * hz)):                 # 1 s 동안 −0.2 rad 램프 후 정지
            cmd = np.array([0, -0.2, -0.2, 0, 0, 0]) * min(1.0, (i + 1) / hz)
            out = m.apply(cmd, step_lim=lim)
        stops.append(out.copy())
    exp_hi = np.array([0, -0.2 + 0.03 + 0.065 * 0.6, -0.2 + 0.02 + 0.065 * 0.33, 0, 0, 0])
    c1 = np.allclose(stops[0], stops[1], atol=1e-12)
    c2 = np.allclose(stops[0][1:3], exp_hi[1:3], atol=1e-12)
    m2 = ServoModelV2(mode="play", grav_k_rad_per_nm=[0, 0.065, 0, 0, 0, 0], gravity_fn=lambda q: tg)
    m2.reset(np.zeros(6))
    o = m2.apply(np.zeros(6), tau_g=np.array([0, 1.0, 0, 0, 0, 0]))   # tau_g 인자 우선
    c3 = abs(o[1] - 0.065) < 1e-12
    check("S4 하중 처짐 띠 이동·호출 주기 무관·tau_g 인자", c1 and c2 and c3, f"{stops[0][1:3]} vs {exp_hi[1:3]}")


def test_S5_presets() -> None:
    fit = load_servo_fit()
    names = fit["joints"]
    ri = names.index("wrist_roll")
    adopted = fit["adopted"]
    prm = fit["models"][adopted]["params"]
    ref_w = 0.5 * (prm["band_hi_rad"][ri] - prm["band_lo_rad"][ri])
    ok = True
    detail = []
    for preset, sc in PRESET_UNMEASURED_SCALE.items():
        p = preset_params(preset)
        for j, n in enumerate(names):
            if n == "gripper":
                ok &= p["band_lo_rad"][j] == 0.0 and p["band_hi_rad"][j] == 0.0
            elif not fit["measured"][j]:
                ok &= abs(p["band_hi_rad"][j] - sc * ref_w) < 1e-12 and abs(p["band_lo_rad"][j] + sc * ref_w) < 1e-12
            else:
                ok &= p["band_lo_rad"][j] == prm["band_lo_rad"][j] and p["band_hi_rad"][j] == prm["band_hi_rad"][j]
        detail.append(f"{preset}: pan ±{p['band_hi_rad'][0]:.4f}")
        sm = make_servo_model(preset, call_hz=20.0)
        ok &= sm.mode == "play" and sm.lag_steps == int(round(p["lag_s"] * 20.0))
    ideal = make_servo_model("ideal")
    ServoModel = _legacy()
    a = ServoModel()
    q = np.linspace(-0.3, 0.3, 6)
    a.reset(q)
    ideal.reset(q)
    c_ideal = all(np.array_equal(a.apply(q + 0.01 * i, np.full(6, 0.0175)), ideal.apply(q + 0.01 * i, np.full(6, 0.0175)))
                  for i in range(20))
    check("S5 프리셋 (servo_fit.yaml 단일 출처, 미측정 감도, ideal 비트 동일)", ok and c_ideal,
          "; ".join(detail) + f"; ideal {c_ideal}")


def test_S6_step_replay_regression() -> None:
    from tools.validate_servo_fit import fitted_replay_metrics, load_validation_segments
    fit = load_servo_fit()
    adopted = fit["adopted"]
    segs = load_validation_segments(fit)
    totals = fitted_replay_metrics(fit, segs)
    ok = {"shoulder_lift", "elbow_flex"}.issubset(totals)
    det = []
    for jn, models in totals.items():
        r_ad = models[adopted]["rmse_rad"]
        rec = fit.get("step_rmse_rad", {}).get(adopted, {}).get(jn)
        if rec is not None:
            ok &= abs(r_ad - rec) < 2e-5
        r_d2 = models["day2"]["rmse_rad"]
        det.append(f"{jn} {1000 * r_ad:.2f}/{1000 * r_d2:.2f} mrad")
        if jn in ("shoulder_lift", "elbow_flex"):
            ok &= r_ad < r_d2
    check("S6 계단 재생: 채택 모델 RMSE < day2 (lift, elbow)", ok,
          ", ".join(det) + f"; recorded segments={len(segs)}")


def test_S4b_response_filter() -> None:
    m = ServoModelV2(mode="play", resp_tau_s=[0, 0.1, 0, 0, 0, 0], call_dt_s=0.05)
    m.reset(np.zeros(6))
    o = m.apply(np.array([0, 1.0, 1.0, 0, 0, 0]))
    a = 1.0 - np.exp(-0.05 / 0.1)
    c1 = abs(o[1] - a) < 1e-12 and abs(o[2] - 1.0) < 1e-12
    s0 = make_servo_model("real_fit", dynamics=False)
    s1 = make_servo_model("real_fit", call_hz=50.0)
    c2 = s0.lag_steps == 0 and float(np.max(np.abs(np.asarray(s0.resp_tau_s, float)))) == 0.0 and abs(s1.call_dt_s - 0.02) < 1e-12
    check("S4b 1차 응답 필터·dynamics=False 분리·call_hz", c1 and c2, f"{c1} {c2}")


def test_S7_duck_typing() -> None:
    m = make_servo_model("ideal")
    ok = all(hasattr(m, a) for a in ("joint_delay_steps", "joint_quantization_rad", "lag_steps", "gravity_sag_rad",
                                     "reset", "apply"))
    check("S7 RealisticSimRobot 속성 호환", ok)


def test_S8_independent_delay_history_and_reset() -> None:
    delay = [0, 1, 3, 2, 0, 0]
    m = ServoModelV2(mode="play", lag_steps_by_joint=delay)
    m.reset(np.zeros(6))
    history = []
    ok = True
    for i in range(200):
        cmd = np.arange(6, dtype=float) + i + 1
        history.append(cmd.copy())
        got = m.apply(cmd)
        expected = np.array([history[i - d][j] if i >= d else 0. for j, d in enumerate(delay)])
        ok &= np.array_equal(got, expected)
        ok &= len(m._cmd_queue) <= max(delay) + 1
    m.reset(np.full(6, 0.7))
    got = m.apply(np.full(6, 0.8))
    ok &= np.array_equal(got, [.8, .7, .7, .7, .8, .8])
    for bad in ([-1], [0.5], [float("nan")], [], [[1]]):
        try:
            ServoModelV2(lag_steps_by_joint=bad)
            ok = False
        except ValueError:
            pass
    try:
        ServoModelV2(lag_steps_by_joint=[0]).apply(np.zeros(6))
        ok = False
    except ValueError:
        pass
    check("S8 independent delay history, initial state, bounded memory, reset and validation", ok)


def test_S9_factory_uses_fitted_joint_delays_and_gripper_owner() -> None:
    p = preset_params("real_fit")
    ok = True
    for hz in (20., 50., 100.):
        sm = make_servo_model("real_fit", call_hz=hz)
        expected = tuple(int(round(v * hz)) for v in p["lag_s_by_joint"])
        ok &= sm.lag_steps_by_joint == expected and expected[-1] == 0
        legacy = make_servo_model("real_fit", call_hz=hz, joint_delays=False)
        ok &= legacy.lag_steps_by_joint is None and legacy.lag_steps == int(round(p["lag_s"] * hz))
        off = make_servo_model("real_fit", call_hz=hz, dynamics=False)
        ok &= off.lag_steps_by_joint is None and off.lag_steps == 0
    check("S9 fitted per-joint delay at each call rate; gripper single owner; explicit legacy replay", ok)


def test_S10_empty_recorded_validation_cannot_pass() -> None:
    from tools.validate_servo_fit import load_validation_segments
    try:
        load_validation_segments({"sources": {"step": [], "refit": []}})
    except ValueError:
        check("S10 empty validation dataset rejected", True)
    else:
        check("S10 empty validation dataset rejected", False)


def main() -> int:
    print(f"servo_fit: {SERVO_FIT_PATH.relative_to(ROOT)}")
    for fn in (test_S1_snap_bit_identical, test_S2_play_zero_is_ideal, test_S3_play_band_directional,
               test_S4_gravity_rate_independent, test_S4b_response_filter, test_S5_presets, test_S6_step_replay_regression,
               test_S7_duck_typing, test_S8_independent_delay_history_and_reset,
               test_S9_factory_uses_fitted_joint_delays_and_gripper_owner, test_S10_empty_recorded_validation_cannot_pass):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            check(fn.__name__, False, f"{type(exc).__name__}: {exc}")
    print("ALL PASS" if not FAILS else f"FAILED: {FAILS}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
