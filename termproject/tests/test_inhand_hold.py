"""손 안 추정 높이 일관화(runner.inhand_height_mode, W10 대안 A) 단위 시험.

H1 none(기본) = 키 없음과 비트 동일, hold/comp 여도 빈 손 시퀀스는 none 과 비트 동일
H2 hold + 쥔 상태 + 높은 z: 카메라 판독이 −X 10 mm 치우쳐도 추정 = FK 그립점 + 판 근처 오프셋
    (none 이면 같은 판독을 따라 −X 로 끌려감 → 시험이 실제로 차이를 감지하는지 확인)
H3 hold + 쥔 상태 + 낮은 z 복귀: 카메라 갱신 재개(정상 추정 경로)
H4 hold/comp + 놓은 뒤(닫힘 명령 해제): 판독을 그대로 씀
H5 real.yaml 기본값: front_tilt 블록에서 none
H6 comp: 높은 z 판독에 comp_xy 를 더해 편향 상쇄, 낮은 z(min_z 이하)·빈 손은 무변화, 잘못된 모드는 거부

실행: python -m tests.test_inhand_hold
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from pickplace.controller import PolicyCore
from pickplace.env import DEFAULT_MODEL
from pickplace.kinematics import GRIPPER_INDEX, ArmKinematics
from real.policy_runner import RealRunnerAdapter, runner_ready_pose, select_runner_cfg

ROOT = Path(__file__).resolve().parents[1]
RUN_CFG = ROOT / "runs" / "A_front_p25_h1" / "run_config.yaml"   # 읽기 전용
REAL_CFG = ROOT / "real" / "config" / "real.yaml"
BIAS = np.array([-0.010, 0.0])          # 운반 높이 손 안 판독 −X 편향 (12/17 실측 9~13 mm)
OFF0 = np.array([0.004, -0.002])        # 판 근처에서 잰 그립점 대비 큐브 오프셋


class FakePolicy:
    def __init__(self) -> None:
        self.a_grip = -1.0

    def predict(self, obs, deterministic=True):
        return np.array([0.0, 0.0, 0.0, 0.0, self.a_grip], dtype=float), None


def _load(p):
    return yaml.safe_load(Path(p).read_text(encoding="utf-8"))


def _make(rn_over=None, drop_keys=()):
    cfg = _load(RUN_CFG)
    rn = select_runner_cfg(_load(REAL_CFG)["runner"], cfg)
    for k in drop_keys:
        rn.pop(k, None)
    rn.update(rn_over or {})
    c = cfg["control"]
    kin = ArmKinematics(DEFAULT_MODEL, iterations=c["ik_iterations"], damping=c["ik_damping"],
                        orientation_weight=c["ik_orientation_weight"])
    pol = FakePolicy()
    core = PolicyCore(cfg, kin, pol)
    q_ready = runner_ready_pose(cfg, kin, rn)
    return RealRunnerAdapter(core, kin, q_ready, rn), core, kin, pol, q_ready


def _poses(kin, q_ready, g):
    """같은 자세 계열에서 제어점 z 가 낮은/높은 두 자세 (z 임계는 그 사이로 둔다)."""
    qa, qb = q_ready.copy(), q_ready.copy()
    qa[1] += 0.15
    qb[1] -= 0.15
    qa[GRIPPER_INDEX] = qb[GRIPPER_INDEX] = g
    za, zb = float(kin.fk(qa)["grasp_point"][2]), float(kin.fk(qb)["grasp_point"][2])
    lo, hi = (qa, qb) if za < zb else (qb, qa)
    return lo, hi, 0.5 * (za + zb)


NO_PLX = {"carry_parallax_correction": False}   # 시험 자세는 두 높이 모두 z > 15 mm → 재투영을 빼고 오프셋을 직접 비교


def _run(rn_over=None, drop_keys=(), grasp=True, release_at=None):
    """판 근처에서 파지 → 높은 z 운반(−X 편향 판독) → 판 근처 복귀. 틱별 (q_cmd, action, est, obs, meta) 반환."""
    adapter, core, kin, pol, q_ready = _make(rn_over, drop_keys)
    g_hold = float(core.grasp_detect) + 0.08
    lo, hi, z_mid = _poses(kin, q_ready, g_hold)
    if rn_over and rn_over.get("inhand_height_mode", "none") != "none" and "inhand_height_min_z_m" not in rn_over:
        adapter.inhand_height_min_z = z_mid          # 두 시험 자세 사이 (comp 는 z_mid→z_mid+10 mm 램프)
        adapter.inhand_height_full_z = z_mid + 0.010
    plan = [lo] * 4 + [hi] * 6 + [lo] * 4
    out = []
    for i, q in enumerate(plan):
        gp = kin.fk(q)["grasp_point"]
        high = q is hi
        cxy = gp[:2] + OFF0 + (BIAS if high else 0.0)
        pol.a_grip = 1.0 if grasp else -1.0
        if release_at is not None and i >= release_at:
            pol.a_grip = -1.0
        q_cmd, _q_t, action, info, meta = adapter.step(0.1 * i, q, cxy, 0.0)
        out.append({"i": i, "high": high, "gp": gp.copy(), "cxy": cxy.copy(), "q_cmd": np.asarray(q_cmd).copy(),
                    "action": np.asarray(action).copy(), "est": np.asarray(info["cube_est"]).copy(),
                    "obs": np.asarray(info["obs"]).copy(), "grasped": bool(info["grasped_est"]),
                    "hold": bool(meta.get("inhand_height", False))})
    return out, z_mid


def _same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        for k in ("q_cmd", "action", "est", "obs"):
            assert np.array_equal(x[k], y[k]), (x["i"], k, x[k], y[k])


KEYS = ("inhand_height_mode", "inhand_height_min_z_m", "inhand_height_full_z_m", "inhand_height_comp_xy_m")
HOLD = {"inhand_height_mode": "hold"}
COMP = {"inhand_height_mode": "comp", "inhand_height_comp_xy_m": [-BIAS[0], -BIAS[1]]}
NONE = {"inhand_height_mode": "none"}


def test_H1_off_is_bit_identical():
    base, _ = _run(drop_keys=KEYS)
    off, _ = _run({"inhand_height_mode": "none"})
    _same(base, off)
    assert not any(r["hold"] for r in off)
    # hold/comp 여도 빈 손(닫힘 명령 없음)이면 none 과 비트 동일
    e_off, _ = _run({"inhand_height_mode": "none"}, grasp=False)
    for mode in ("hold", "comp"):
        e_on, _ = _run({"inhand_height_mode": mode}, grasp=False)
        _same(e_off, e_on)
        assert not any(r["hold"] for r in e_on)


def test_H2_on_holds_fk_plus_offset_at_height():
    on, _ = _run({**HOLD, **NO_PLX})
    off, _ = _run({**NONE, **NO_PLX})
    high_on = [r for r in on if r["high"] and r["grasped"]]
    assert len(high_on) >= 5
    for r in high_on:
        assert r["hold"], r["i"]
        err = np.linalg.norm(r["est"][:2] - (r["gp"][:2] + OFF0))
        assert err < 1e-9, (r["i"], err)
    # 끔: 같은 판독을 따라 −X 로 끌려감 (마지막 높은 틱에서 편향의 절반 이상)
    last_off = [r for r in off if r["high"]][-1]
    dx = last_off["est"][0] - (last_off["gp"][0] + OFF0[0])
    assert dx < 0.5 * BIAS[0], dx


def test_H2b_parallax_on_holds_last_low_offset():
    """carry_parallax 켬(실설정): 높은 z 에서 재투영 입력이 없으므로 직전 낮은 틱의 (보정된) 오프셋이 그대로 유지."""
    on, _ = _run(HOLD)
    off0 = on[3]["est"][:2] - on[3]["gp"][:2]
    for r in on[4:10]:
        assert r["hold"] and np.linalg.norm((r["est"][:2] - r["gp"][:2]) - off0) < 1e-12, r["i"]


def test_H3_low_z_resumes_camera():
    on, _ = _run({**HOLD, **NO_PLX})
    tail = [r for r in on if (not r["high"]) and r["i"] >= 10]
    assert tail and all(r["grasped"] and not r["hold"] for r in tail)
    # 판 근처 판독 = gp + OFF0 이므로 추정도 그 값 (카메라 경로가 다시 쓰임)
    for r in tail:
        assert np.linalg.norm(r["est"][:2] - r["cxy"]) < 1e-9


def test_H4_after_release_uses_camera():
    for mode in (HOLD, COMP):
        on, _ = _run({**mode, **NO_PLX}, release_at=7)
        for r in on:
            if r["i"] >= 8:     # 7 에서 열기 명령 → 8 부터 닫힘 명령 해제
                assert not r["grasped"] and not r["hold"], r["i"]
                if r["high"]:   # 낮은 자세(z 55 mm)는 빈 손 접근 비전 고정(freeze_vision) 영역이라 높은 틱만 비교
                    assert np.array_equal(r["est"][:2], r["cxy"]), r["i"]
        assert sum(1 for r in on if r["i"] >= 8 and r["high"]) == 2


def test_H5_real_yaml_default_off():
    rn = select_runner_cfg(_load(REAL_CFG)["runner"], _load(RUN_CFG))
    assert rn["inhand_height_mode"] == "none"
    assert abs(float(rn["inhand_height_min_z_m"]) - 0.015) < 1e-12
    assert abs(float(rn["inhand_height_full_z_m"]) - 0.025) < 1e-12
    adapter = _make()[0]
    assert adapter.inhand_height_mode == "none"


def test_H6_comp_cancels_height_bias():
    on, _ = _run({**COMP, **NO_PLX})
    off, _ = _run({**NONE, **NO_PLX})
    # 높은 z(full_z 위): 보정된 판독 = gp + OFF0 → 추정도 그 값 (편향 상쇄)
    for r in on:
        if r["high"] and r["grasped"]:
            assert r["hold"], r["i"]
            assert np.linalg.norm(r["est"][:2] - (r["gp"][:2] + OFF0)) < 1e-9, r["i"]
    # 낮은 z(min_z 이하): none 과 같은 추정 (판 근처에서 처음 잰 오프셋은 그대로)
    for a, b in zip(on[:4], off[:4]):
        assert np.array_equal(a["est"], b["est"]) and not a["hold"]
    # 잘못된 모드·램프는 거부
    for bad in ({"inhand_height_mode": "on"}, {"inhand_height_mode": "comp", "inhand_height_full_z_m": 0.015}):
        try:
            _make(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("ALL PASS")
