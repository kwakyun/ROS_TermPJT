"""고정 포즈 격자 평가 + 고정 관측 편향 훅 (docs/44 §실행 순서 4·5).

각 (x, y, yaw) 에서 큐브의 **물리 시작 위치**를 고정하고 결정론적 정책으로 시뮬 종료까지 실행한다.
회차 실행·성공 판정·end_reason 은 pickplace.evaluate.run_episode 와 env.tracker 를 그대로 쓴다(새 판정 없음).

예) python -m tools.eval_grid --run A_front_p25_h1 --which final \
        --x 0.270 0.285 0.300 0.320 0.330 0.338 0.345 --out reports/scratch_x360/frozen_grid_nominal
    python -m tools.eval_grid --run A_front_p25_h1 --which final --obs-bias-xy 0.008 0 \
        --x 0.330 0.338 --out reports/scratch_x360/frozen_grid_bias8
    python -m tools.eval_grid --policy runs/X/policy_best.zip --exp config/a.yaml config/b.yaml --x 0.360

고정 관측 편향(--obs-bias-xy dx dy):
  env._dr["bias_xy"] 는 카메라 측정(env._camera_measurement)에만 더해지는 값이다. 이 도구의 GridEnv 는
  _apply_randomization 직후(= reset 안, 초기 관측 계산 전) 이 값을 고정값으로 덮으므로 reset 의 초기 관측,
  지연 버퍼(_meas_queue), 추정기 상태 모두 처음부터 편향을 포함한다. 물리 위치·판정(tracker)은 참값을 쓴다.
  --obs-bias-mode replace(기본): DR 무작위 bias_xy 를 대체 / add: DR 무작위 bias_xy 에 가산.
  (DR 꺼진 평가 환경에서는 무작위 bias_xy = 0 이라 두 모드가 같다.)

시드(--seed, --seed-mode):
  randomization.enabled=false 여도 joint_obs_bias_rad(관절 관측 편향, 동결 run ±0.02~0.04 rad)와
  gripper_open_boost_range 는 reset 시드로 회차마다 추출된다(env._apply_randomization). 따라서
  --seed-mode fixed(모든 포즈 같은 시드)는 격자 전체가 **한 번의 추출**에 묶여 결과가 크게 치우친다.
  기본 per_pose: 포즈 순번 i(y 바깥·yaw 안쪽 순서)마다 seed+i — x 와 무관하므로 x 간·정책 간 같은 추출을 공유한다.

행 플래그 정의(시뮬 참값·명령 기준, frame_cb 로 매 스텝 관찰):
  closed      : 정책이 한 번이라도 닫기 명령(action[4] > 0 → env.grip_closed_cmd)을 냈다
  lifted      : tracker.ever_lifted — 양 손가락 접촉 + 바닥 비접촉 + 밑면 여유 > lift_clearance 를 한 번이라도 만족
  empty_close : closed and not lifted — 닫았지만 들지 못함(빈 닫힘·헛잡기)
  opened      : 들어 올린 뒤(ever_lifted) 열기 명령(grip_closed_cmd False)이 한 번이라도 있었다
  held_no_open: lifted and not opened — 들었으나 끝까지 열지 않음
  released    : tracker.max_stage >= 4 (바닥 위에서 로봇 비접촉 + 그리퍼 열림까지 도달)
  hold_2s     : success (released + 목표 안 2 s 유지 = tracker stage 5)
  dropped     : tracker.drops > 0 (운반 중 낙하)
  margin_mm   : 종료 시 밑면 네 모서리의 목표 영역 여유(음수 = 밖), sim_time_s: 종료 시 시뮬 시간
"""
from __future__ import annotations

import os

for _env_key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

import argparse
import csv
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import yaml

from pickplace.env import ROOT, PickPlaceEnv, deep_update, load_config
from pickplace.evaluate import load_policy, run_episode

DEFAULT_Y = (-0.055, 0.0, 0.055)
DEFAULT_YAW_DEG = (0.0, 25.0, 44.0, -44.0)
FROZEN_RUNS = ("A_front_p25_h1",)   # 동결 run 폴더에는 쓰지 않는다 (AGENTS.md files_not_to_modify)
FLAG_KEYS = ("closed", "lifted", "empty_close", "opened", "held_no_open", "released", "hold_2s", "dropped")


class GridEnv(PickPlaceEnv):
    """PickPlaceEnv + 평가 전용 고정 시작 위치·고정 관측 편향. 학습 계약(env.py)은 건드리지 않는다."""

    def __init__(self, *args, obs_bias_xy: Sequence[float] = (0.0, 0.0), obs_bias_mode: str = "replace", **kw):
        if obs_bias_mode not in ("replace", "add"):
            raise ValueError(f"obs_bias_mode must be replace|add, got {obs_bias_mode!r}")
        self.fixed_start: Optional[tuple[float, float, float]] = None   # (x, y, yaw_rad)
        self.obs_bias_xy = np.asarray(obs_bias_xy, dtype=float).reshape(2)
        self.obs_bias_mode = obs_bias_mode
        super().__init__(*args, **kw)

    def set_start(self, x: float, y: float, yaw_rad: float) -> None:
        self.fixed_start = (float(x), float(y), float(yaw_rad))

    def _apply_randomization(self) -> None:
        super()._apply_randomization()
        if self.obs_bias_mode == "add":
            self._dr["bias_xy"] = np.asarray(self._dr["bias_xy"], dtype=float) + self.obs_bias_xy
        else:
            self._dr["bias_xy"] = self.obs_bias_xy.copy()

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        options = dict(options or {})
        if self.fixed_start is not None and "cube_xy" not in options:
            x, y, yaw = self.fixed_start
            options.update(cube_xy=[x, y], cube_yaw=yaw)
        return super().reset(seed=seed, options=options)


class FlagRecorder:
    """run_episode 의 frame_cb — 매 스텝 env 상태로 행 플래그를 누적한다."""

    def __init__(self):
        self.closed = False
        self.opened_after_lift = False

    def __call__(self, env: PickPlaceEnv, info: dict) -> None:
        self.closed |= bool(env.grip_closed_cmd)
        if env.tracker.ever_lifted and not env.grip_closed_cmd:
            self.opened_after_lift = True

    def flags(self, env: PickPlaceEnv, row: dict) -> dict:
        lifted = bool(env.tracker.ever_lifted)
        return {
            "closed": self.closed, "lifted": lifted, "empty_close": self.closed and not lifted,
            "opened": self.opened_after_lift, "held_no_open": lifted and not self.opened_after_lift,
            "released": int(row["max_stage"]) >= 4, "hold_2s": bool(row["success"]),
            "dropped": int(row["drops"]) > 0,
        }


def grid_poses(ys: Sequence[float], yaws_deg: Sequence[float]) -> list[tuple[float, float]]:
    return [(float(y), float(a)) for y in ys for a in yaws_deg]


def pose_seed(base: int, pose_index: int, mode: str) -> int:
    if mode == "fixed":
        return int(base)
    if mode == "per_pose":
        return int(base) + int(pose_index)
    raise ValueError(f"seed mode must be fixed|per_pose, got {mode!r}")


def run_pose(model, env: GridEnv, x: float, y: float, yaw_deg: float, seed: int) -> dict:
    env.set_start(x, y, np.radians(yaw_deg))
    rec = FlagRecorder()
    row = run_episode(model, env, seed, frame_cb=rec)
    out = {"x": round(x, 4), "y": round(y, 4), "yaw_deg": round(yaw_deg, 2), "seed": seed,
           "success": bool(row["success"]), "end_reason": row["end_reason"],
           **rec.flags(env, row),
           "margin_mm": row["final_margin_mm"], "sim_time_s": row["sim_time_s"],
           "max_stage": row["max_stage"], "drops": row["drops"], "steps": row["steps"],
           "start_x_actual": round(row["start_x"], 4), "start_y_actual": round(row["start_y"], 4),
           "start_yaw_actual_deg": round(row["start_yaw_deg"], 2),
           "obs_bias_x": float(env._dr["bias_xy"][0]), "obs_bias_y": float(env._dr["bias_xy"][1]),
           "events": row["events"]}
    return out


def resolve_config(args) -> tuple[dict, Path, Path]:
    """pickplace.evaluate 와 같은 규약: --run 이면 run_config.yaml, 아니면 --exp 체인 + --policy."""
    if args.run:
        run_dir = ROOT / "runs" / args.run
        cfg = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8"))
        policy = Path(args.policy) if args.policy else run_dir / f"policy_{args.which}.zip"
    else:
        if not args.policy:
            raise SystemExit("--run 또는 --policy 가 필요하다")
        cfg = load_config(*args.exp)
        policy = Path(args.policy)
        run_dir = policy.parent
    for p in args.env_exp:
        cfg = deep_update(cfg, yaml.safe_load(Path(p).read_text(encoding="utf-8")) or {})
    return cfg, policy, run_dir


def _worker(job: dict) -> list[dict]:
    cfg, policy, x = job["cfg"], Path(job["policy"]), job["x"]
    model = load_policy(policy, cfg["training"]["algorithm"])
    env = GridEnv(config=cfg, obs_bias_xy=job["obs_bias_xy"], obs_bias_mode=job["obs_bias_mode"])
    try:
        return [run_pose(model, env, x, y, a, pose_seed(job["seed"], i, job["seed_mode"]))
                for i, (y, a) in enumerate(job["poses"])]
    finally:
        env.close()


def summarize(rows: list[dict]) -> dict:
    by_x: dict = {}
    for r in rows:
        d = by_x.setdefault(f"{r['x']:.3f}", {"n": 0, "success": 0, "end_reasons": {},
                                               **{k: 0 for k in FLAG_KEYS}, "_margins": []})
        d["n"] += 1
        d["success"] += int(r["success"])
        d["end_reasons"][r["end_reason"]] = d["end_reasons"].get(r["end_reason"], 0) + 1
        for k in FLAG_KEYS:
            d[k] += int(bool(r[k]))
        if r["success"]:
            d["_margins"].append(r["margin_mm"])
    for d in by_x.values():
        m = d.pop("_margins")
        d["success_margin_mm_min"] = float(min(m)) if m else None
        d["success_margin_mm_mean"] = float(np.mean(m)) if m else None
    return by_x


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=None)
    ap.add_argument("--policy", default=None)
    ap.add_argument("--which", default="best", choices=["best", "final"])
    ap.add_argument("--exp", nargs="*", default=[], help="--policy 사용 시 학습 설정")
    ap.add_argument("--env-exp", nargs="*", default=[], help="평가 환경만 바꿀 설정")
    ap.add_argument("--x", nargs="+", type=float, required=True, help="물리 시작 x [m]")
    ap.add_argument("--y", nargs="+", type=float, default=list(DEFAULT_Y))
    ap.add_argument("--yaw-deg", nargs="+", type=float, default=list(DEFAULT_YAW_DEG))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed-mode", default="per_pose", choices=["per_pose", "fixed"],
                    help="per_pose: 포즈 순번 i 마다 seed+i (기본) / fixed: 모든 포즈 seed")
    ap.add_argument("--obs-bias-xy", nargs=2, type=float, default=[0.0, 0.0], metavar=("DX", "DY"))
    ap.add_argument("--obs-bias-mode", default="replace", choices=["replace", "add"],
                    help="DR 무작위 bias_xy 를 대체(replace, 기본) 또는 가산(add)")
    ap.add_argument("--tag", default="nominal")
    ap.add_argument("--out", default=None, help="출력 디렉터리 (기본 <run_dir>/eval_grid_<tag>)")
    ap.add_argument("--jobs", type=int, default=1, help="x 별 병렬 프로세스 수 (최대 6)")
    args = ap.parse_args(argv)

    cfg, policy, run_dir = resolve_config(args)
    out = Path(args.out) if args.out else run_dir / f"eval_grid_{args.tag}"
    out = out if out.is_absolute() else (ROOT / out)
    for fr in FROZEN_RUNS:
        if (ROOT / "runs" / fr).resolve() in [out.resolve(), *out.resolve().parents]:
            raise SystemExit(f"동결 run 폴더({fr})에는 쓰지 않는다 — --out 으로 다른 경로를 지정하라")
    out.mkdir(parents=True, exist_ok=True)

    poses = grid_poses(args.y, args.yaw_deg)
    jobs = [{"cfg": cfg, "policy": str(policy), "x": x, "poses": poses, "seed": args.seed, "seed_mode": args.seed_mode,
             "obs_bias_xy": list(args.obs_bias_xy), "obs_bias_mode": args.obs_bias_mode} for x in args.x]
    n_proc = max(1, min(int(args.jobs), 6, len(jobs)))
    if n_proc > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(n_proc) as pool:
            results = pool.map(_worker, jobs)
    else:
        results = [_worker(j) for j in jobs]
    rows = [r for res in results for r in res]

    with (out / "grid.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    by_x = summarize(rows)
    import mujoco
    summary = {"policy": str(policy), "run": args.run, "exp": args.exp, "env_exp": args.env_exp,
               "tag": args.tag, "seed": args.seed, "seed_mode": args.seed_mode, "y": args.y, "yaw_deg": args.yaw_deg,
               "obs_bias_xy": args.obs_bias_xy, "obs_bias_mode": args.obs_bias_mode,
               "randomization_enabled": bool((cfg.get("randomization") or {}).get("enabled", False)),
               "mujoco_version": mujoco.__version__, "by_x": by_x,
               "total": {"n": len(rows), "success": int(sum(r["success"] for r in rows))}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("   x       y     yaw  result                 lift close open rel  t[s]  margin[mm]")
    for r in rows:
        print(f"{r['x']:.3f} {r['y']:+.3f} {r['yaw_deg']:+6.1f}  {r['end_reason']:<22} "
              f"{int(r['lifted']):>4} {int(r['closed']):>5} {int(r['opened']):>4} {int(r['released']):>3} "
              f"{r['sim_time_s']:5.1f}  {r['margin_mm']:+6.1f}")
    print(f"\nobs_bias_xy={args.obs_bias_xy} mode={args.obs_bias_mode} seed={args.seed}/{args.seed_mode} mujoco={mujoco.__version__}")
    print("   x    succ  empty_close held_no_open dropped  end_reasons")
    for x, d in by_x.items():
        print(f"{x}  {d['success']:>2}/{d['n']:<2}  {d['empty_close']:>11} {d['held_no_open']:>12} "
              f"{d['dropped']:>7}  {d['end_reasons']}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
