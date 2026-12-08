"""[진단] 파지 후 운반 중 떨림(20 Hz 제어의 2스텝 주기 = 10 Hz 진동) 원인 분리 반사실 시험.

변형 (정책·환경 코드는 수정하지 않고 바깥에서만 바꿈)
  base      : 원래 그대로
  ema_all   : 정책 행동 전체에 1차 저역통과 a_f = α·a + (1-α)·a_prev  (α=0.5)
  ema_dz    : a_dz 만 저역통과
  cmd_base  : 행동 → 관절 목표 변환의 기준을 '측정 관절'이 아니라 '직전 명령(env.cmd)'으로 (제어기 쪽 가설)
  uniform   : control.joint_rate_limit=uniform (env.rate_limited_delta: 4관절 동일 비율 축소, 경로 방향 유지)
              ※ 'base' 는 run_config 그대로 — uniform 으로 학습한 run 이면 base 도 uniform 제어기
  uniform_cmd : uniform + cmd_base
지표 (운반 구간 = 들어올림 후 ~ 놓기 전, stage 2)
  zosc_mm   : gp_z 의 10 Hz 성분 진폭 (연속 스텝 차분의 표준편차/2 로 근사) [mm]
  adz_rev   : a_dz 증감 방향 반전 횟수/s
  lift_rev  : shoulder_lift 속도 증감 반전 횟수/s (관절 '덜컥' 지표)
  carry_s   : 운반 시간, success / end_reason
실행: python -m tools.jitter_counterfactual --run A_sym_horiz_p90 --which final --seeds 0 1 2 3 4 5 6 7 8 9
"""
from __future__ import annotations
import argparse
import copy
import numpy as np, yaml
from pickplace.env import ROOT, PickPlaceEnv
from pickplace.evaluate import load_policy


class CmdBaseEnv(PickPlaceEnv):
    def action_to_joint_target(self, action, q_meas):
        base = getattr(self, "cmd", None)
        return self.mapper(action, q_meas if base is None else base)


def with_rate_limit(cfg: dict, mode: str) -> dict:
    """설정 사본에 control.joint_rate_limit 지정 (uniform = 팔 4관절 같은 비율 축소, env.rate_limited_delta)."""
    out = copy.deepcopy(cfg)
    out.setdefault("control", {})["joint_rate_limit"] = mode
    return out


def run(model, cfg, seed, variant, alpha=0.5):
    cls = CmdBaseEnv if variant in ("cmd_base", "uniform_cmd") else PickPlaceEnv
    if variant in ("uniform", "uniform_cmd"):
        cfg = with_rate_limit(cfg, "uniform")
    env = cls(config=cfg)
    obs, info = env.reset(seed=seed)
    prev = None; rows = []; done = False
    while not done:
        a, _ = model.predict(obs, deterministic=True); a = np.asarray(a, float)
        if variant in ("ema_all", "ema_dz") and prev is not None:
            f = alpha * a + (1 - alpha) * prev
            if variant == "ema_all": a = f
            else: a[2] = f[2]
        prev = a.copy()
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
        q = env.joint_q()
        rows.append((env.data.time, info.get("stage", 0), a[2], env.kin.fk(q)["grasp_point"][2], q[1]))
    R = np.array(rows, float)
    m = R[:, 1] == 2
    if m.sum() < 6:
        return dict(ok=info["is_success"], why=info["end_reason"], carry=0.0, zosc=np.nan, adz=np.nan, lift=np.nan)
    dur = m.sum() * 0.05
    zosc = np.std(np.diff(R[m, 3])) / 2 * 1000
    adz = (np.diff(np.sign(np.diff(R[m, 2]))) != 0).sum() / dur
    dl = np.diff(R[m, 4]); lift = (np.diff(np.sign(np.diff(dl))) != 0).sum() / dur
    return dict(ok=info["is_success"], why=info["end_reason"], carry=dur, zosc=zosc, adz=adz, lift=lift)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="A_sym_horiz_p90"); ap.add_argument("--which", default="final")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(range(10)))
    ap.add_argument("--variants", nargs="*", default=["base", "ema_all", "ema_dz", "cmd_base"])
    a = ap.parse_args()
    rd = ROOT / "runs" / a.run
    cfg = yaml.safe_load((rd / "run_config.yaml").read_text(encoding="utf-8"))
    model = load_policy(rd / f"policy_{a.which}.zip", cfg["training"]["algorithm"])
    print(f"{'variant':9s} {'seed':>4s} {'ok':>5s} {'end':>18s} {'carry_s':>7s} {'zosc_mm':>8s} {'adz_rev/s':>9s} {'lift_rev/s':>10s}")
    for v in a.variants:
        res = []
        for s in a.seeds:
            r = run(model, cfg, s, v); res.append(r)
            print(f"{v:9s} {s:4d} {str(r['ok']):>5s} {r['why']:>18s} {r['carry']:7.2f} {r['zosc']:8.3f} {r['adz']:9.2f} {r['lift']:10.2f}")
        Z = np.array([[r['zosc'], r['adz'], r['lift'], r['carry']] for r in res], float)
        print(f"{v:9s} MEAN  success {sum(r['ok'] for r in res)}/{len(res)}  carry {np.nanmean(Z[:,3]):.2f}s  zosc {np.nanmean(Z[:,0]):.3f} mm  adz_rev {np.nanmean(Z[:,1]):.2f}/s  lift_rev {np.nanmean(Z[:,2]):.2f}/s\n")


if __name__ == "__main__":
    main()
