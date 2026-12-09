"""tools/make_band_comp.py 시험: servo_fit → joints.yaml band 블록 → hardware_interface.load_joint_config 왕복.

Run: python tests/test_make_band_comp.py
"""
from __future__ import annotations

import copy
import hashlib
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.make_band_comp import HW_PKG_ROOT, JOINTS_YAML_PATH, make_joints_config  # noqa: E402
from tools.servo_models import SERVO_FIT_PATH, load_servo_fit  # noqa: E402
from tools.sim_faults import measured_band, measured_lead  # noqa: E402

if str(HW_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(HW_PKG_ROOT))
from termproject_hw.hardware_interface import DeadbandCompConfig, load_joint_config  # noqa: E402


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _close(a, b, tol=1e-12):
    return len(a) == len(b) and all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def _reorder(vals, src_names, dst_names):
    return [vals[src_names.index(n)] for n in dst_names]


def test_default_fit_matches_sim_rule_and_loader():
    """현재 servo_fit.yaml → 사본. DeadbandCompConfig = sim_faults.measured_band/lead(:tau) 와 같고 나머지 설정 불변."""
    h0 = _sha(JOINTS_YAML_PATH)
    fit = load_servo_fit()
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "joints_band.yaml"
        make_joints_config(out)
        jc = load_joint_config(str(out))
        base = load_joint_config(str(JOINTS_YAML_PATH))
    assert _sha(JOINTS_YAML_PATH) == h0, "source joints.yaml must not change"
    assert base.deadband_comp.mode == "off", "source joints.yaml default must stay off"
    c = jc.deadband_comp
    assert isinstance(c, DeadbandCompConfig) and c.mode == "band"
    lo, hi = measured_band("servo_fit")
    ld = measured_lead("servo_fit:tau")
    names = list(fit["joints"])
    exp = DeadbandCompConfig(mode="band", db_rad=list(base.deadband_comp.db_rad),
                             eps_rad=base.deadband_comp.eps_rad, release_rad=base.deadband_comp.release_rad,
                             move_eps_rad=base.deadband_comp.move_eps_rad,
                             stall_samples=base.deadband_comp.stall_samples,
                             max_blocked_samples=base.deadband_comp.max_blocked_samples,
                             learn_up=base.deadband_comp.learn_up, learn_down=base.deadband_comp.learn_down,
                             rev_eps_rad=0.005, db_init_frac=base.deadband_comp.db_init_frac,
                             band_lo_rad=_reorder(lo, names, jc.joint_names),
                             band_hi_rad=_reorder(hi, names, jc.joint_names), band_frac=1.0,
                             lead_s=_reorder(ld, names, jc.joint_names), tick_dt_s=1.0 / base.control_hz)
    assert c == exp, f"{c} != {exp}"
    # 규칙: 미측정·그리퍼 0, wrist_roll lead 0, 측정 관절은 채택 모델 값
    prm = fit["models"][fit["adopted"]]["params"]
    for n in jc.joint_names:
        j, k = names.index(n), jc.joint_names.index(n)
        if fit["measured"][j] and n != "gripper":
            assert c.band_lo_rad[k] == float(prm["band_lo_rad"][j]) and c.band_hi_rad[k] == float(prm["band_hi_rad"][j])
            want_lead = 0.0 if n == "wrist_roll" else float(prm["resp_tau_s_by_joint"][j])
            assert c.lead_s[k] == want_lead, (n, c.lead_s[k], want_lead)
        else:
            assert c.band_lo_rad[k] == 0.0 and c.band_hi_rad[k] == 0.0 and c.lead_s[k] == 0.0, n
    # band 이외 설정은 원본과 같다
    for f in ("joint_names", "servo_id", "sign", "zero_offset_rad", "limit_rad", "max_vel_rad_s", "device", "baudrate",
              "publish_hz", "control_hz", "heartbeat_hz", "write_speed", "write_acceleration", "ramp_mode",
              "tick_sync", "tick_sync_lead_ticks"):
        assert getattr(jc, f) == getattr(base, f), f


def test_values_follow_fit_file_not_hardcoded():
    """합성 servo_fit (pan·wrist_flex 측정, 다른 수치) → 사본이 그 파일 값을 따른다. control_hz·lead 옵션 반영."""
    fit = copy.deepcopy(load_servo_fit())
    fit["measured"] = [True, True, True, True, True, False]
    prm = fit["models"][fit["adopted"]]["params"]
    prm["band_lo_rad"] = [-0.011, 0.002, -0.003, -0.007, -0.009, -0.5]
    prm["band_hi_rad"] = [0.012, 0.061, 0.033, 0.006, 0.010, 0.5]
    prm["resp_tau_s_by_joint"] = [0.05, 0.09, 0.08, 0.06, 0.11, 0.2]
    prm["lag_s_by_joint"] = [0.01, 0.02, 0.03, 0.04, 0.05, 0.0]
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "fit.yaml"
        fp.write_text(yaml.safe_dump(fit, allow_unicode=True), encoding="utf-8")
        out = Path(td) / "j.yaml"
        s = make_joints_config(out, fit_path=fp, control_hz=100.0)
        c = load_joint_config(str(out)).deadband_comp
        assert s["unmeasured_critical"] == []
        assert _close(c.band_lo_rad, [-0.011, 0.002, -0.003, -0.007, -0.009, 0.0])   # 그리퍼 0
        assert _close(c.band_hi_rad, [0.012, 0.061, 0.033, 0.006, 0.010, 0.0])
        assert _close(c.lead_s, [0.05, 0.09, 0.08, 0.06, 0.0, 0.0])                   # tau, wrist_roll 0
        assert abs(c.tick_dt_s - 0.01) < 1e-12 and load_joint_config(str(out)).control_hz == 100.0
        make_joints_config(out, fit_path=fp, lead="lag_tau", band_frac=0.8, rev_eps_rad=0.004)
        c = load_joint_config(str(out)).deadband_comp
        assert _close(c.lead_s, [0.06, 0.11, 0.11, 0.10, 0.0, 0.0])
        assert c.band_frac == 0.8 and c.rev_eps_rad == 0.004
        make_joints_config(out, fit_path=fp, lead="none")
        assert _close(load_joint_config(str(out)).deadband_comp.lead_s, [0.0] * 6)


def test_guards():
    """원본 덮어쓰기 거부, 미측정 pan·wrist_flex 경고 플래그, ':' 경로 거부."""
    try:
        make_joints_config(JOINTS_YAML_PATH)
        raise AssertionError("must refuse to overwrite source joints.yaml")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as td:
        s = make_joints_config(Path(td) / "j.yaml")
    fit = load_servo_fit()
    exp_unmeasured = [n for n in ("shoulder_pan", "wrist_flex") if not fit["measured"][fit["joints"].index(n)]]
    assert s["unmeasured_critical"] == exp_unmeasured
    try:
        make_joints_config(Path(tempfile.gettempdir()) / "x.yaml", fit_path="C:/x/servo_fit.yaml")
        raise AssertionError("must refuse ':' in fit path")
    except ValueError:
        pass
    assert SERVO_FIT_PATH.exists()


def test_servo_fit_env_seam():
    """SERVO_FIT_PATH 환경변수 seam: 없으면 기본 경로(비트 동일), 있으면 load_servo_fit·measured_band 가 그 파일을 읽는다."""
    import os
    import tools.servo_models as sm
    old = os.environ.pop(sm.SERVO_FIT_ENV, None)
    try:
        assert sm.servo_fit_path() == sm.SERVO_FIT_DEFAULT_PATH
        assert sm.load_servo_fit() == sm.load_servo_fit(sm.SERVO_FIT_DEFAULT_PATH)
        fit = copy.deepcopy(sm.load_servo_fit())
        prm = fit["models"][fit["adopted"]]["params"]
        prm["band_hi_rad"][1] = 0.0123
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "fit.yaml"
            fp.write_text(yaml.safe_dump(fit, allow_unicode=True), encoding="utf-8")
            os.environ[sm.SERVO_FIT_ENV] = str(fp)
            assert sm.servo_fit_path() == fp
            assert measured_band("servo_fit")[1][1] == 0.0123
            assert sm.preset_params("real_fit")["band_hi_rad"][1] == 0.0123
    finally:
        os.environ.pop(sm.SERVO_FIT_ENV, None)
        if old is not None:
            os.environ[sm.SERVO_FIT_ENV] = old


def test_servo_identify_joints_override_copy():
    """servo_identify --joints-override: 원본 키만 덮어쓴 임시 사본, current_jetson 이 그 값을 읽는다."""
    from tools import servo_identify as si
    h0 = _sha(JOINTS_YAML_PATH)
    p = si.joints_config_copy(JOINTS_YAML_PATH, "control_hz=30,write_speed=3000,write_acceleration=30")
    try:
        j = si.current_jetson(p)
        assert j["control_hz"] == 30.0 and j["write_speed"] == 3000 and j["write_acc"] == 30
        base = si.current_jetson(JOINTS_YAML_PATH)
        assert j["max_vel_rad_s"] == base["max_vel_rad_s"]
        raw, src = yaml.safe_load(p.read_text(encoding="utf-8")), yaml.safe_load(JOINTS_YAML_PATH.read_text(encoding="utf-8"))
        src["control_hz"] = 30.0
        src["feetech"]["write_speed"], src["feetech"]["write_acceleration"] = 3000, 30
        assert raw == src, "only the overridden keys may differ"
    finally:
        p.unlink()
    assert _sha(JOINTS_YAML_PATH) == h0
    try:
        si.joints_config_copy(JOINTS_YAML_PATH, "max_vel=1")
        raise AssertionError("unknown override key must be rejected")
    except ValueError:
        pass


def main() -> int:
    tests = [test_default_fit_matches_sim_rule_and_loader, test_values_follow_fit_file_not_hardcoded, test_guards,
             test_servo_fit_env_seam, test_servo_identify_joints_override_copy]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"All {len(tests)} tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
