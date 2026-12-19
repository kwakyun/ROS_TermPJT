"""확장 재학습 채택 관문 평가 묶음 (docs/44 §실행 순서 4·5, §채택 관문).

동결본과 후보 run 을 **같은 절차·같은 시드·같은 물리 배치**로 평가한다. 정책 zip 과 학습 설정만 바꿔서 재사용한다.

  python -m tools.eval_gate_x360 --policy reports/scratch_x360/frozen_eval/policy_final.zip \
      --exp config/exp_A_front_v1.yaml config/exp_A_front_v1_r1.yaml config/exp_A_front_p25.yaml \
            config/exp_A_front_p25_stage1.yaml \
      --check-run-config runs/A_front_p25_h1/run_config.yaml --out reports/scratch_x360/frozen_eval --jobs 4
  python -m tools.eval_gate_x360 --policy runs/A_front_p25_scratch_x360_s7/policy_final.zip \
      --run-config runs/A_front_p25_scratch_x360_s7/run_config.yaml --out runs/A_front_p25_scratch_x360_s7/eval_gate

섹션(서로 합산하지 않는다):
  regulation : 규정 환경 spawn x [0.27, 0.33] 고정(후보의 학습 설정이 넓어도 평가 환경은 규정으로 되돌린다).
               official_seeds(0~9) + 과거 비교용 무작위 extra_seed_start+i (i<60, 즉 1000~1059).
               → `pickplace.evaluate --extra 60` 과 같은 시드 규약·같은 reset.
  wide       : 같은 설정에 --wide-env-exp(기본 config/exp_A_front_p25_scratch_x360.yaml, spawn x [0.270, 0.360])를
               덮은 환경. 시드 extra_seed_start+i (i<100, 1000~1099) → `pickplace.evaluate --env-exp <x360> --extra 100`
               의 extra 와 같은 규약(규정 10시드는 wide 에서 따로 돌리지 않는다).
  wide_bias  : wide 와 같은 시드·물리 배치, 카메라 측정에만 고정 편향 --obs-bias-xy(기본 +8 mm, 0) (eval_grid.GridEnv).
  grid       : 물리 x 격자 × y(−0.055/0/+0.055) × yaw(0/25/44/−44°) = 12 포즈, base seed 마다 per_pose(seed+i).
               정상과 고정 편향 두 벌. x·seed 별 값과 x 별 합계(seed 합산)를 남긴다.
  seedmode   : (진단, --seedmode-x 가 있을 때) seed 0 에서 fixed / per_pose / stream(첫 포즈만 seed 0,
               이후 reset(seed=None) 연속 RNG) 세 방식으로 같은 격자를 돌려 docs/44 의 seed 0 기준선 방식 판단에 쓴다.

행 플래그(closed/lifted/empty_close/opened/held_no_open/released/hold_2s/dropped)는 tools.eval_grid 정의를 그대로 쓴다.
구간: 시작 x [0.27,0.30) [0.30,0.33) [0.33,0.36] · |y| < 0.03 center / 그 외 side ·
      yaw 를 90° 로 접어 가장 가까운 축까지 ≥ 22.5° 면 diag, 아니면 axis.
"""
from __future__ import annotations

import os

for _env_key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

import argparse
import copy
import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import yaml

from pickplace.env import ROOT, deep_update, load_config
from pickplace.evaluate import load_policy, run_episode
from tools.eval_grid import (DEFAULT_Y, DEFAULT_YAW_DEG, FLAG_KEYS, FROZEN_RUNS, FlagRecorder, GridEnv,
                             grid_poses, pose_seed, run_pose)

REG_SPAWN_X = [0.27, 0.33]
DEFAULT_GRID_X = (0.270, 0.285, 0.300, 0.320, 0.330, 0.338, 0.345, 0.360)
DEFAULT_WIDE_EXP = "config/exp_A_front_p25_scratch_x360.yaml"
X_BINS = ((0.27, 0.30), (0.30, 0.33), (0.33, 0.36))
RANDOM_CHUNK = 10


# ---------------------------------------------------------------- 분류·집계 (순수 함수)
def x_bin(x: float) -> str:
    for i, (lo, hi) in enumerate(X_BINS):
        last = i == len(X_BINS) - 1
        if lo - 1e-9 <= x < hi or (last and abs(x - hi) <= 1e-9):
            return f"[{lo:.2f},{hi:.2f}{']' if last else ')'}"
    return "out"


def y_bin(y: float) -> str:
    return "center" if abs(y) < 0.03 else "side"


def yaw_class(yaw_deg: float) -> str:
    f = float(yaw_deg) % 90.0
    return "diag" if min(f, 90.0 - f) >= 22.5 else "axis"


def _count(rows: list[dict]) -> dict:
    n = len(rows)
    succ = [r for r in rows if r["success"]]
    d = {"n": n, "success": len(succ),
         "oneshot": sum(1 for r in succ if int(r["drops"]) == 0),
         **{k: sum(int(bool(r[k])) for r in rows) for k in FLAG_KEYS},
         "end_reasons": {}}
    for r in rows:
        d["end_reasons"][r["end_reason"]] = d["end_reasons"].get(r["end_reason"], 0) + 1
    m = [float(r["margin_mm"]) for r in succ]
    t = [float(r["sim_time_s"]) for r in succ]
    d["success_margin_mm_mean"] = round(float(np.mean(m)), 2) if m else None
    d["success_margin_mm_min"] = round(float(np.min(m)), 2) if m else None
    d["success_time_s_mean"] = round(float(np.mean(t)), 2) if t else None
    return d


def summarize_random(rows: list[dict]) -> dict:
    out = {"total": _count(rows), "by_x_bin": {}, "by_x_y_yaw": {}}
    for key, field in (("by_x_bin", lambda r: r["x_bin"]),
                       ("by_x_y_yaw", lambda r: f"{r['x_bin']}|{r['y_bin']}|{r['yaw_class']}")):
        groups: dict = {}
        for r in rows:
            groups.setdefault(field(r), []).append(r)
        out[key] = {k: _count(v) for k, v in sorted(groups.items())}
    return out


def summarize_grid(rows: list[dict]) -> dict:
    by_x: dict = {}
    for r in rows:
        by_x.setdefault(f"{r['x']:.3f}", {}).setdefault(str(r["base_seed"]), []).append(r)
    out = {}
    for x, seeds in sorted(by_x.items()):
        out[x] = {"by_seed": {s: _count(v) for s, v in sorted(seeds.items(), key=lambda kv: int(kv[0]))},
                  "total": _count([r for v in seeds.values() for r in v])}
    return out


# ---------------------------------------------------------------- 실행 단위 (프로세스 워커)
def _annotate(row: dict) -> dict:
    row["x_bin"] = x_bin(row["start_x"])
    row["y_bin"] = y_bin(row["start_y"])
    row["yaw_class"] = yaw_class(row["start_yaw_deg"])
    return row


def _job_random(job: dict, model) -> list[dict]:
    env = GridEnv(config=job["cfg"], obs_bias_xy=job["obs_bias_xy"], obs_bias_mode="add")
    rows = []
    try:
        for s in job["seeds"]:
            rec = FlagRecorder()
            r = run_episode(model, env, int(s), frame_cb=rec)
            rows.append(_annotate({
                "section": job["section"], "seed": int(s), "start_x": round(r["start_x"], 4),
                "start_y": round(r["start_y"], 4), "start_yaw_deg": round(r["start_yaw_deg"], 2),
                "success": bool(r["success"]), "end_reason": r["end_reason"], **rec.flags(env, r),
                "margin_mm": r["final_margin_mm"], "sim_time_s": r["sim_time_s"], "max_stage": r["max_stage"],
                "drops": r["drops"], "steps": r["steps"],
                "obs_bias_x": float(env._dr["bias_xy"][0]), "obs_bias_y": float(env._dr["bias_xy"][1]),
                "events": r["events"]}))
    finally:
        env.close()
    return rows


def _job_grid(job: dict, model) -> list[dict]:
    env = GridEnv(config=job["cfg"], obs_bias_xy=job["obs_bias_xy"], obs_bias_mode="replace")
    rows = []
    try:
        for i, (y, a) in enumerate(job["poses"]):
            if job["seed_mode"] == "stream":
                seed = int(job["seed"]) if i == 0 else None   # 첫 reset 만 시드, 이후 env RNG 연속
            else:
                seed = pose_seed(job["seed"], i, job["seed_mode"])
            r = run_pose(model, env, job["x"], y, a, seed)
            r.update(section=job["section"], base_seed=int(job["seed"]), seed_mode=job["seed_mode"])
            r["x_bin"], r["y_bin"], r["yaw_class"] = x_bin(r["x"]), y_bin(r["y"]), yaw_class(r["yaw_deg"])
            rows.append(r)
    finally:
        env.close()
    return rows


def job_key(job: dict) -> str:
    if job["kind"] == "random":
        return f"{job['section']}_s{job['seeds'][0]}-{job['seeds'][-1]}"
    return f"{job['section']}_x{job['x']:.3f}_s{job['seed']}_{job['seed_mode']}"


def _worker(job: dict) -> list[dict]:
    """부분 결과를 job 단위로 parts/ 에 저장하고, 같은 정책·설정·job 의 저장분이 있으면 재사용한다(중단 후 재시작용)."""
    part = Path(job["parts_dir"]) / f"{job_key(job)}.json"
    if part.exists():
        return json.loads(part.read_text(encoding="utf-8"))
    model = load_policy(Path(job["policy"]), job["cfg"]["training"]["algorithm"])
    rows = (_job_random if job["kind"] == "random" else _job_grid)(job, model)
    tmp = part.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    tmp.replace(part)
    return rows


# ---------------------------------------------------------------- 설정 해석
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dict_diff(a, b, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            p = f"{path}.{k}" if path else str(k)
            if k not in a:
                out.append(f"+ {p} (run_config only) = {b[k]!r}")
            elif k not in b:
                out.append(f"- {p} (loaded only) = {a[k]!r}")
            else:
                out += dict_diff(a[k], b[k], p)
        return out
    return [] if a == b else [f"~ {path}: loaded={a!r} run_config={b!r}"]


def resolve_cfg(args) -> dict:
    if args.run_config:
        cfg = yaml.safe_load(Path(args.run_config).read_text(encoding="utf-8"))
    elif args.exp:
        cfg = load_config(*args.exp)
    else:
        raise SystemExit("--run-config 또는 --exp 가 필요하다")
    cfg.pop("_effective", None)
    return cfg


def with_spawn_x(cfg: dict, x_range) -> dict:
    c = copy.deepcopy(cfg)
    c["task"]["spawn"]["x"] = [float(x_range[0]), float(x_range[1])]
    return c


# ---------------------------------------------------------------- SUMMARY.md
def _rate(d: dict) -> str:
    return f"{d['success']}/{d['n']}"


def _fail_cols(d: dict) -> str:
    return (f"{d['lifted']} | {d['released']} | {d['hold_2s']} | {d['dropped']} | {d['empty_close']} | "
            f"{d['held_no_open']} | {d['success_margin_mm_mean']} / {d['success_margin_mm_min']} | "
            f"{d['success_time_s_mean']} | {d['end_reasons']}")


FAIL_HDR = ("| 성공 | 들기 | 해제 | 2초 유지 | 낙하 | 빈 닫힘 | 잡고 미개방 | 안착 여유 mm 평균/최소 | 성공 시간 s | end_reason |\n"
            "|---|---|---|---|---|---|---|---|---|---|")


def write_summary_md(out: Path, s: dict) -> None:
    L = [f"# eval_gate_x360 — {s['label']}", "",
         f"- 정책: `{s['policy']}` (sha256 `{s['policy_sha256'][:16]}…`)",
         f"- 설정: {s['config_source']}", f"- 확장 환경 오버레이: `{s['wide_env_exp']}` → spawn x {s['wide_spawn_x']}",
         f"- 고정 관측 편향: {s['obs_bias_xy']} m (카메라 측정만, 물리·판정은 참값)",
         f"- 시드: 규정 {s['seeds']['official']}, 무작위 {s['seeds']['regulation_random']}, "
         f"확장 {s['seeds']['wide']}, 격자 base {s['seeds']['grid_base']} × per_pose(+i)",
         f"- 실행: {s['wall_time_s']:.0f} s (이번 실행분), 프로세스 {s['jobs']}, 재사용 부분결과 {s['reused_parts']}/{s['total_jobs']} job, mujoco {s['mujoco_version']}", ""]
    if s.get("config_check"):
        c = s["config_check"]
        L += [f"- run_config 동등성(`{c['run_config']}` vs 로드 결과, `_effective` 제외): "
              f"{'일치' if not c['diff'] else '차이 ' + str(len(c['diff'])) + '건'}"]
        L += [f"  - `{d}`" for d in c["diff"]] + [""]
    L += ["## 무작위 (격자와 합산하지 않음)", "", "| 섹션 | 환경 | " + FAIL_HDR.split("\n")[0][2:], "|---|---|" + FAIL_HDR.split("\n")[1][1:]]
    for name, env in (("official", "규정 x[0.27,0.33] 시드 0~9"), ("regulation_random", "규정 x[0.27,0.33] 무작위 60"),
                      ("wide", f"확장 x{s['wide_spawn_x']} 무작위 100 정상"),
                      ("wide_bias", f"확장 무작위 100 +편향 {s['obs_bias_xy']}")):
        d = s["random"][name]["total"]
        L.append(f"| {name} | {env} | {_rate(d)} | {_fail_cols(d)} |")
    L += ["", "### 확장 무작위 시작 X 구간별 (정상 / +편향)", "", "| X 구간 | 정상 | +편향 |", "|---|---|---|"]
    for b in sorted(set(s["random"]["wide"]["by_x_bin"]) | set(s["random"]["wide_bias"]["by_x_bin"])):
        a = s["random"]["wide"]["by_x_bin"].get(b)
        c = s["random"]["wide_bias"]["by_x_bin"].get(b)
        L.append(f"| {b} | {_rate(a) if a else '-'} | {_rate(c) if c else '-'} |")
    L += ["", "### 확장 무작위 X × |y| × yaw 구간 (정상 / +편향)", "", "| 구간 | 정상 | +편향 |", "|---|---|---|"]
    for b in sorted(set(s["random"]["wide"]["by_x_y_yaw"]) | set(s["random"]["wide_bias"]["by_x_y_yaw"])):
        a = s["random"]["wide"]["by_x_y_yaw"].get(b)
        c = s["random"]["wide_bias"]["by_x_y_yaw"].get(b)
        L.append(f"| {b} | {_rate(a) if a else '-'} | {_rate(c) if c else '-'} |")
    seeds = [str(x) for x in s["seeds"]["grid_base"]]
    for tag, title in (("grid", "정상"), ("grid_bias", f"+편향 {s['obs_bias_xy']}")):
        g = s["grid"][tag]
        L += ["", f"## 격자 12포즈 — {title} (seed별 / 합계)", "",
              "| x | " + " | ".join(f"seed {x}" for x in seeds) + " | 합계 | 들기 | 해제 | 낙하 | 빈 닫힘 | 잡고 미개방 | end_reason |",
              "|---|" + "---|" * (len(seeds) + 7)]
        for x, d in g.items():
            t = d["total"]
            L.append(f"| {x} | " + " | ".join(_rate(d["by_seed"][sd]) if sd in d["by_seed"] else "-" for sd in seeds)
                     + f" | **{_rate(t)}** | {t['lifted']} | {t['released']} | {t['dropped']} | {t['empty_close']} | "
                       f"{t['held_no_open']} | {t['end_reasons']} |")
    if s.get("seedmode"):
        L += ["", "## seed 0 시드 방식 진단 (docs/44 기준선 판단용)", "", "| x | fixed | per_pose | stream |", "|---|---|---|---|"]
        for x, modes in s["seedmode"].items():
            L.append(f"| {x} | " + " | ".join(_rate(modes[m]) if m in modes else "-" for m in ("fixed", "per_pose", "stream")) + " |")
    (out / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- main
def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--run-config", default=None, help="후보 run 의 run_config.yaml (우선)")
    ap.add_argument("--exp", nargs="*", default=[], help="학습 exp 체인 (run_config 대신)")
    ap.add_argument("--check-run-config", default=None, help="--exp 로드 결과와 비교할 run_config.yaml (읽기 전용)")
    ap.add_argument("--wide-env-exp", default=DEFAULT_WIDE_EXP)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--regulation-extra", type=int, default=60)
    ap.add_argument("--wide-extra", type=int, default=100)
    ap.add_argument("--grid-x", nargs="+", type=float, default=list(DEFAULT_GRID_X))
    ap.add_argument("--grid-seeds", nargs="+", type=int, default=[0, 1000, 2000])
    ap.add_argument("--obs-bias-xy", nargs=2, type=float, default=[0.008, 0.0])
    ap.add_argument("--seedmode-x", nargs="*", type=float, default=[], help="seed 0 시드 방식 진단 x (선택)")
    ap.add_argument("--jobs", type=int, default=4, help="프로세스 수 (최대 6)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out = out if out.is_absolute() else ROOT / out
    for fr in FROZEN_RUNS:
        if (ROOT / "runs" / fr).resolve() in [out.resolve(), *out.resolve().parents]:
            raise SystemExit(f"동결 run 폴더({fr})에는 쓰지 않는다 — --out 을 바꿔라")
    out.mkdir(parents=True, exist_ok=True)
    policy = Path(args.policy)
    policy = policy if policy.is_absolute() else ROOT / policy

    cfg = resolve_cfg(args)
    config_check = None
    if args.check_run_config:
        rc = yaml.safe_load(Path(args.check_run_config).read_text(encoding="utf-8"))
        rc.pop("_effective", None)
        config_check = {"run_config": args.check_run_config, "diff": dict_diff(cfg, rc)}
        print(f"run_config diff: {len(config_check['diff'])}", *config_check["diff"], sep="\n  ")
    wide_overlay = yaml.safe_load((ROOT / args.wide_env_exp).read_text(encoding="utf-8")) or {}
    reg_cfg = with_spawn_x(cfg, REG_SPAWN_X)
    wide_cfg = deep_update(copy.deepcopy(reg_cfg), wide_overlay)
    ev = reg_cfg["evaluation"]
    official = [int(s) for s in ev["official_seeds"]]
    reg_seeds = [int(ev["extra_seed_start"]) + i for i in range(args.regulation_extra)]
    wide_seeds = [int(ev["extra_seed_start"]) + i for i in range(args.wide_extra)]
    bias = [float(v) for v in args.obs_bias_xy]
    zero = [0.0, 0.0]
    poses = grid_poses(DEFAULT_Y, DEFAULT_YAW_DEG)

    jobs = []
    def add_random(section, c, seeds, b):
        for i in range(0, len(seeds), RANDOM_CHUNK):
            jobs.append({"kind": "random", "section": section, "cfg": c, "policy": str(policy),
                         "seeds": seeds[i:i + RANDOM_CHUNK], "obs_bias_xy": b})
    add_random("official", reg_cfg, official, zero)
    add_random("regulation_random", reg_cfg, reg_seeds, zero)
    add_random("wide", wide_cfg, wide_seeds, zero)
    add_random("wide_bias", wide_cfg, wide_seeds, bias)
    for section, b in (("grid", zero), ("grid_bias", bias)):
        for x in args.grid_x:
            for sd in args.grid_seeds:
                jobs.append({"kind": "grid", "section": section, "cfg": reg_cfg, "policy": str(policy), "x": x,
                             "poses": poses, "seed": sd, "seed_mode": "per_pose", "obs_bias_xy": b})
    for x in args.seedmode_x:
        for mode in ("fixed", "per_pose", "stream"):
            jobs.append({"kind": "grid", "section": f"seedmode_{mode}", "cfg": reg_cfg, "policy": str(policy), "x": x,
                         "poses": poses, "seed": 0, "seed_mode": mode, "obs_bias_xy": zero})

    policy_sha = sha256(policy)
    fp = hashlib.sha256(json.dumps([policy_sha, cfg, wide_overlay, bias], sort_keys=True, default=str).encode()).hexdigest()
    parts_dir = out / "parts" / fp[:16]
    parts_dir.mkdir(parents=True, exist_ok=True)
    for j in jobs:
        j["parts_dir"] = str(parts_dir)
    reused = sum((parts_dir / f"{job_key(j)}.json").exists() for j in jobs)
    n_proc = max(1, min(int(args.jobs), 6, len(jobs)))
    print(f"jobs={len(jobs)} reused_parts={reused} processes={n_proc} episodes="
          f"{sum(len(j.get('seeds') or j.get('poses')) for j in jobs)} parts={parts_dir}", flush=True)
    t0 = time.time()
    if n_proc > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(n_proc) as pool:
            results = pool.map(_worker, jobs, chunksize=1)
    else:
        results = [_worker(j) for j in jobs]
    wall = time.time() - t0
    rows = [r for res in results for r in res]
    by_sec: dict = {}
    for r in rows:
        by_sec.setdefault(r["section"], []).append(r)

    _write_csv(out / "random_regulation.csv", by_sec.get("official", []) + by_sec.get("regulation_random", []))
    _write_csv(out / "random_wide.csv", by_sec.get("wide", []) + by_sec.get("wide_bias", []))
    _write_csv(out / "grid.csv", by_sec.get("grid", []) + by_sec.get("grid_bias", []))
    seedmode_rows = [r for k, v in by_sec.items() if k.startswith("seedmode_") for r in v]
    _write_csv(out / "grid_seedmode.csv", seedmode_rows)

    import mujoco
    seedmode = {}
    for r in seedmode_rows:
        seedmode.setdefault(f"{r['x']:.3f}", {}).setdefault(r["seed_mode"], []).append(r)
    summary = {
        "label": args.label or policy.name, "policy": str(policy), "policy_sha256": policy_sha,
        "parts_dir": str(parts_dir), "reused_parts": reused, "total_jobs": len(jobs),
        "config_source": f"run_config {args.run_config}" if args.run_config else f"exp {args.exp}",
        "config_check": config_check, "wide_env_exp": args.wide_env_exp,
        "wide_spawn_x": wide_cfg["task"]["spawn"]["x"], "regulation_spawn_x": REG_SPAWN_X,
        "obs_bias_xy": bias, "seeds": {"official": official,
                                       "regulation_random": f"{reg_seeds[0]}..{reg_seeds[-1]}" if reg_seeds else None,
                                       "wide": f"{wide_seeds[0]}..{wide_seeds[-1]}" if wide_seeds else None,
                                       "grid_base": args.grid_seeds, "grid_mode": "per_pose"},
        "randomization_enabled": bool((reg_cfg.get("randomization") or {}).get("enabled", False)),
        "jobs": n_proc, "wall_time_s": round(wall, 1), "mujoco_version": mujoco.__version__,
        "random": {k: summarize_random(by_sec.get(k, [])) for k in ("official", "regulation_random", "wide", "wide_bias")},
        "grid": {k: summarize_grid(by_sec.get(k, [])) for k in ("grid", "grid_bias")},
        "seedmode": {x: {m: _count(v) for m, v in modes.items()} for x, modes in sorted(seedmode.items())},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_summary_md(out, summary)
    for k in ("official", "regulation_random", "wide", "wide_bias"):
        d = summary["random"][k]["total"]
        print(f"{k:<18} {d['success']}/{d['n']}  empty_close={d['empty_close']} held_no_open={d['held_no_open']} "
              f"dropped={d['dropped']} {d['end_reasons']}")
    for k in ("grid", "grid_bias"):
        print(k, {x: (_rate(d["total"]), {s: d["by_seed"][s]["success"] for s in d["by_seed"]})
                  for x, d in summary["grid"][k].items()})
    if summary["seedmode"]:
        print("seedmode", {x: {m: _rate(v) for m, v in mm.items()} for x, mm in summary["seedmode"].items()})
    print(f"wall {wall:.0f}s processes {n_proc} saved {out}")


if __name__ == "__main__":
    main()
