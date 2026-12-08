"""[진단] 문제 1 — 한 번에 잡아 들지 않고 끌다가 드는 문제의 시뮬 정량화.

110회(공식 10 + 추가 100, pickplace.evaluate 와 같은 시드)에서 '처음 들어올림으로 이어진 파지 시도' 기준으로:
  ① close_move_mm   : 닫기 명령 시작 ~ 양 손가락 접촉(잡힘) 사이 제어점(gp) 수평 이동 경로 길이 (닫으면서 움직임)
  ② drag_mm         : 잡힌 뒤(양 손가락 접촉) ~ 들어올림 사이, 큐브가 바닥에 닿은 채 이동한 수평 경로 길이 (끌림)
  ③ lift_delay_s    : 잡힘 → 들어올림(밑면 2 mm 이상) 지연
  ④ pre_push_mm     : 닫기 명령 직전까지 큐브가 시작 위치에서 밀린 거리 (접근 중 손가락 접촉)
     close_push_mm  : 닫기 명령 ~ 잡힘 사이 큐브 이동
  보조: close_act    : 닫는 동안 정책 |a_xyz| 평균(움직이면서 닫는 습관),  yaw_hand_grasp: 잡힘 순간 손 안 yaw(그리퍼 기준)
변형: per_joint / uniform(4관절 같은 비율 축소) × close_hold 없음/있음(실물 policy_runner close_hold 흉내, release_repro.CloseHoldMixin)
상관: 끌림 상위 25% 에피소드의 공통 조건(위치·yaw) + 순위상관(Spearman)

실행: python -m tools.drag_analysis [--quick]        산출물: reports/drag/
기준 궤적은 tools.release_repro 와 같은 캐시(agent/plan24/cache_w3/traces_*.pkl, git 비추적)를 쓴다.
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool

import numpy as np

from pickplace.env import ROOT, PickPlaceEnv
from tools.release_repro import _count, _init, baseline_traces, episode_seeds, load_run, write_csv

OUT = ROOT / "reports" / "drag"


def path_len(xy: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1))) if len(xy) > 1 else 0.0


def episode_metrics(summ: dict, rows: list[dict], dt: float) -> dict:
    base = dict(seed=summ["seed"], success=summ["success"], end_reason=summ["end_reason"],
                start_x=summ["start_x"], start_y=summ["start_y"], start_yaw_fold_deg=summ["start_yaw_fold_deg"],
                abs_yaw_fold_deg=abs(summ["start_yaw_fold_deg"]), close_hold_steps=summ.get("close_hold_steps", 0))
    nan = dict(close_move_mm=np.nan, drag_mm=np.nan, drag_disp_mm=np.nan, gp_drag_mm=np.nan, drag_axis_mm=np.nan, drag_perp_mm=np.nan, lift_delay_s=np.nan, pre_push_mm=np.nan,
               close_push_mm=np.nan, close_s=np.nan, close_act=np.nan, yaw_hand_grasp_deg=np.nan, t_grasp=np.nan,
               n_close_cmds=np.nan)
    L = next((i for i, r in enumerate(rows) if r["stage"] >= 2), None)
    if L is None:
        return {**base, **nan}
    ag = np.array([r["a_grip_applied"] for r in rows])
    c = next((i for i in range(L, -1, -1) if ag[i] > 0 and (i == 0 or ag[i - 1] <= 0)), 0)
    g = next((i for i in range(c, L + 1) if rows[i]["both"]), L)
    gp = np.array([[r["gp_x"], r["gp_y"]] for r in rows]); cube = np.array([[r["cube_x"], r["cube_y"]] for r in rows])
    c0 = max(c - 1, 0)
    seg = range(g, L + 1)
    dmask = np.array([rows[i]["both"] and rows[i]["floor"] for i in seg])
    cube_seg = cube[g:L + 1]
    drag = float(np.sum(np.linalg.norm(np.diff(cube_seg, axis=0), axis=1)[dmask[1:]])) if len(cube_seg) > 1 else 0.0
    start_xy = np.array([summ["start_x"], summ["start_y"]])
    acts = np.array([[r["a_dx"], r["a_dy"], r["a_dz"]] for r in rows[c:g + 1]])
    # 끌림 분해: 같은 구간(잡힘~들어올림, 바닥 접촉) 제어점 이동 vs 큐브 이동, 큐브 이동의 그리퍼 축 성분
    gp_drag = float(np.sum(np.linalg.norm(np.diff(gp[g:L + 1], axis=0), axis=1)[dmask[1:]])) if L > g else 0.0
    gy = rows[g]["grip_yaw"]; ax_ = np.array([np.cos(gy), np.sin(gy)]); pe_ = np.array([-ax_[1], ax_[0]])
    dc = cube[L] - cube[g]
    n_close = int(np.sum((ag[1:L + 1] > 0) & (ag[:L] <= 0)) + (ag[0] > 0))
    return {**base,
            "close_move_mm": path_len(gp[c0:g + 1]) * 1000,
            "drag_mm": drag * 1000,
            "drag_disp_mm": float(np.linalg.norm(cube[L] - cube[g])) * 1000,
            "gp_drag_mm": gp_drag * 1000,
            "drag_axis_mm": abs(float(dc @ ax_)) * 1000, "drag_perp_mm": abs(float(dc @ pe_)) * 1000,
            "lift_delay_s": (L - g) * dt,
            "pre_push_mm": float(np.linalg.norm(cube[c0] - start_xy)) * 1000,
            "close_push_mm": float(np.linalg.norm(cube[g] - cube[c0])) * 1000,
            "close_s": (g - c + 1) * dt,
            "close_act": float(np.mean(np.linalg.norm(acts, axis=1))) if len(acts) else np.nan,
            "yaw_hand_grasp_deg": rows[g]["yaw_hand_deg"], "t_grasp": rows[g]["t"], "n_close_cmds": n_close}


def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return np.nan
    rx = np.argsort(np.argsort(x[m])); ry = np.argsort(np.argsort(y[m]))
    return float(np.corrcoef(rx, ry)[0, 1])


METRICS = ["close_move_mm", "drag_mm", "drag_disp_mm", "gp_drag_mm", "drag_axis_mm", "drag_perp_mm", "lift_delay_s", "pre_push_mm", "close_push_mm", "close_s", "close_act"]


def describe(rows, k):
    v = np.array([r[k] for r in rows], float); v = v[np.isfinite(v)]
    if not len(v):
        return "—"
    return f"{v.mean():.2f} / {np.median(v):.2f} / {np.percentile(v, 90):.2f} / {v.max():.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="A_sym_horiz_p90"); ap.add_argument("--which", default="final")
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, _ = load_run(a.run, a.which)
    seeds = episode_seeds(cfg, a.quick)
    dt = PickPlaceEnv(config=cfg).dt
    variants = [("per_joint", False), ("uniform", False), ("per_joint", True), ("uniform", True)]
    res = {}
    with Pool(a.procs, initializer=_init, initargs=(a.run, a.which)) as pool:
        for mode, ch in variants:
            tag = f"{mode}{'+close_hold' if ch else ''}"
            tr = baseline_traces(pool, seeds, mode, ch, refresh=a.refresh)
            res[tag] = [episode_metrics(s, r, dt) for s, r in (tr[k] for k in seeds)]
            write_csv(OUT / f"episodes_{tag.replace('+', '_')}.csv", res[tag])
            print(f"{tag}: done", flush=True)

    md = [f"# 문제 1 — 끌림 시뮬 정량화 ({a.run} {a.which}{', quick' if a.quick else ''})\n",
          f"에피소드 {len(seeds)} (공식 10 + 추가 {len(seeds) - 10}). 지표는 '처음 들어올림으로 이어진 파지 시도' 기준. "
          "값 = 평균 / 중앙값 / p90 / 최대. 실물 12/07 `220050_trial1`: 파지 후 들기 전 끌림 13.8 mm, docs/23 joint_db_day2 Slide 18.7 mm.\n",
          "| 변형 | 성공 | 종료 원인 | ① close_move [mm] | ② drag [mm] | ② drag_disp [mm] | 같은 구간 gp 이동 [mm] | 큐브 변위 그리퍼 yaw축 성분 [mm] | 수직 성분 [mm] | ③ lift_delay [s] | ④ pre_push [mm] | close_push [mm] | close_s [s] | close_act |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    summ = {}
    for tag, R in res.items():
        ok = sum(r["success"] for r in R)
        md.append(f"| {tag} | {ok}/{len(R)} | {json.dumps(_count(R, 'end_reason'), ensure_ascii=False)} | "
                  + " | ".join(describe(R, k) for k in METRICS) + " |")
        summ[tag] = {"success": ok, "n": len(R), "end_reasons": _count(R, "end_reason"),
                     **{k: float(np.nanmean([r[k] for r in R])) for k in METRICS},
                     **{f"{k}_p90": float(np.nanpercentile([r[k] for r in R], 90)) for k in METRICS},
                     "drag_gt3mm": int(sum(1 for r in R if np.isfinite(r["drag_mm"]) and r["drag_mm"] > 3)),
                     "drag_gt10mm": int(sum(1 for r in R if np.isfinite(r["drag_mm"]) and r["drag_mm"] > 10))}
    md.append("")
    md.append("| 변형 | 끌림 > 3 mm 에피소드 | 끌림 > 10 mm | 닫기 명령 재시도(≥2회) |\n|---|---|---|---|")
    for tag, R in res.items():
        md.append(f"| {tag} | {summ[tag]['drag_gt3mm']} | {summ[tag]['drag_gt10mm']} | "
                  f"{sum(1 for r in R if np.isfinite(r['n_close_cmds']) and r['n_close_cmds'] >= 2)} |")
    md.append("")
    # 상관
    md.append("## 상관 (Spearman ρ) — 끌림·닫으면서 움직임과 시작 조건\n")
    md.append("| 변형 | 지표 | start_x | start_y | |start_yaw_fold| | |yaw_hand@grasp| | close_act | pre_push |\n|---|---|---|---|---|---|---|---|")
    for tag, R in res.items():
        for k in ("drag_mm", "close_move_mm", "lift_delay_s"):
            y = [r[k] for r in R]
            md.append(f"| {tag} | {k} | {spearman([r['start_x'] for r in R], y):+.2f} | {spearman([r['start_y'] for r in R], y):+.2f} | "
                      f"{spearman([r['abs_yaw_fold_deg'] for r in R], y):+.2f} | {spearman([abs(r['yaw_hand_grasp_deg']) for r in R], y):+.2f} | "
                      f"{spearman([r['close_act'] for r in R], y):+.2f} | {spearman([r['pre_push_mm'] for r in R], y):+.2f} |")
    md.append("")
    md.append("## 끌림 상위 25% vs 나머지 (per_joint)\n")
    R = [r for r in res["per_joint"] if np.isfinite(r["drag_mm"])]
    thr = np.percentile([r["drag_mm"] for r in R], 75)
    top = [r for r in R if r["drag_mm"] >= thr]; rest = [r for r in R if r["drag_mm"] < thr]
    md.append(f"상위 기준 drag ≥ {thr:.2f} mm (n={len(top)}) / 나머지 n={len(rest)}\n")
    md.append("| 조건 | 상위 25% 평균 | 나머지 평균 |\n|---|---|---|")
    for k in ("start_x", "start_y", "abs_yaw_fold_deg", "yaw_hand_grasp_deg", "close_act", "close_move_mm", "pre_push_mm", "lift_delay_s", "t_grasp"):
        f = lambda S: np.nanmean([abs(r[k]) if k == "yaw_hand_grasp_deg" else r[k] for r in S])  # noqa: E731
        md.append(f"| {k}{' (abs)' if k == 'yaw_hand_grasp_deg' else ''} | {f(top):.3f} | {f(rest):.3f} |")
    md.append(f"\n상위 25% seeds: {sorted(r['seed'] for r in top)}; 성공 {sum(r['success'] for r in top)}/{len(top)}\n")
    # 그림
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        for tag, mk in (("per_joint", "o"), ("uniform", "s"), ("per_joint+close_hold", "^")):
            Rt = res[tag]
            ax[0].scatter([r["abs_yaw_fold_deg"] for r in Rt], [r["drag_mm"] for r in Rt], marker=mk, s=16, label=tag, alpha=.7)
            ax[1].scatter([r["close_act"] for r in Rt], [r["close_move_mm"] for r in Rt], marker=mk, s=16, label=tag, alpha=.7)
            v = np.sort([r["drag_mm"] for r in Rt if np.isfinite(r["drag_mm"])])
            ax[2].plot(v, np.linspace(0, 1, len(v)), label=tag)
        ax[0].set_xlabel("|start yaw fold| [deg]"); ax[0].set_ylabel("drag [mm]")
        ax[1].set_xlabel("mean |a_xyz| while closing"); ax[1].set_ylabel("gp move while closing [mm]")
        ax[2].set_xlabel("drag [mm]"); ax[2].set_ylabel("CDF"); ax[2].axvline(3, c="k", ls="--", lw=.7)
        for x in ax:
            x.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(OUT / "drag_scatter.png", dpi=110); plt.close(fig)
    except Exception as e:  # pragma: no cover
        md.append(f"(그림 실패: {e})")
    name = "report_quick.md" if a.quick else "report.md"
    (OUT / name).write_text("\n".join(md), encoding="utf-8")
    (OUT / ("summary_quick.json" if a.quick else "summary.json")).write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n".join(md)); print(f"saved {OUT / name}")


if __name__ == "__main__":
    main()
