"""실물 로그 오프라인 재생(replay) · 반사실(counterfactual) 분석 도구 — ROS(rclpy) 불필요.

목적
  logs/real/*.csv 의 각 행(20 Hz 제어 틱)을 실물 실행기(real/policy_runner.py)와 같은 방식으로 만든
  PolicyCore 에 다시 넣어, (1) 정책 출력이 로그와 일치하는지(재현 충실도) 확인하고,
  (2) 특정 시각의 관측 한 차원을 바꿔 보며 정책 행동이 어떻게 달라지는지(반사실 스윕) 본다.
  2회차(12/07) R1-C#2 "파지했는데 들어올리지 않음" 의 원인(obs[5] q_grip 0.172) 을 이 방법으로 입증했다.

실행 예 (termproject/ 에서, ROS 없이도 동작)
  python3 -m tools.replay_counterfactual --obs-labels
  python3 -m tools.replay_counterfactual --csv logs/real/20261207_214253_trial1.csv
  python3 -m tools.replay_counterfactual --csv logs/real/20261207_214253_trial1.csv \
      --at 6.0 --sweep 5:0.20:0.00:11
  python3 -m tools.replay_counterfactual --csv logs/real/20261207_220050_trial1.csv --ignore-remap

재생 규칙 (real/policy_runner.py · real/recovery.py 와 동일하게 맞춤)
  - 정책/설정: runs/<run>/run_config.yaml + policy_<which>.zip (기본값은 real.yaml 의 runner.run/which)
  - ArmKinematics(DEFAULT_MODEL, run_config 의 ik_iterations / ik_damping / ik_orientation_weight)
  - 관절 입력 q = 로그 q_* 열 (실행기가 기록한 값 = 정책 좌표계, 그리퍼 offset 이미 반영)
  - 비전 입력: cube_visible=0 이거나 vision_frozen=1 이면 None (실행기가 가림 고정 시 None 을 넘김)
  - core.steps = 행 번호 (남은 시간 비율 obs[27] 일치)
  - grasp_obs_remap 열이 1 인 행은 정책 입력 obs[5] 만 grasp_obs_target(기본 0.02)으로 바꿔 predict
  - recovery_state != POLICY 인 행은 실행기에서 core.step 이 호출되지 않으므로 비교에서 제외하고,
    복구가 끝나 POLICY 로 돌아오는 첫 행(복구 출력이 기록되는 틱)에서 core.reset() (steps 는 유지)
    — recovery._finish_wait_detect 와 동일. 그 다음 행부터 다시 비교한다.
  - 로그의 q·행동은 소수 4·3자리로 반올림돼 있어, 정책 출력이 급변하는 경계 틱에서는 드물게
    한 행이 크게 어긋날 수 있다(예: 20261207_220050 t=15.40 a_dz -1.0 경계). '오차>0.05 행' 수로 함께 본다.
  - 이 도구는 PolicyCore 원출력의 반사실 분석용이며 전체 러너 재현 검증기가 아니다.
    release latch는 기록된 a_grip을 바꾸고 recenter도 정책 관측을 바꾸므로, 해당 기능이 켜진
    로그와의 차이를 정책/배포 불일치로 단정하지 않는다. 전체 어댑터 비교에는
    tools.analyze_grasp_release를 명시적인 회차 설정과 함께 사용한다.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pickplace.controller import PolicyCore  # noqa: E402
from pickplace.env import DEFAULT_MODEL  # noqa: E402
from pickplace.evaluate import load_policy  # noqa: E402
from pickplace.kinematics import GRIPPER_INDEX, JOINT_NAMES, ROLL_INDEX, ArmKinematics  # noqa: E402
from real.policy_runner import _ObsGripRemapModel, runner_ready_pose  # noqa: E402

ACTION_COLS = ["a_dx", "a_dy", "a_dz", "a_dyaw", "a_grip"]
EST_COLS = ["est_x", "est_y", "est_z"]


# ---------------------------------------------------------------------------
# 관측 라벨: pickplace/observation.py build_observation() 의 구성 순서를 그대로 따른다.
# ---------------------------------------------------------------------------
def observation_labels(variant: str, include_goal_margin: bool) -> list[str]:
    """build_observation 의 parts 순서대로 라벨 생성 (sym 30 / base 28, margin 시 +2)."""
    labels = [f"q_{n}" for n in JOINT_NAMES]                       # [0:6]  관절각 (5번 = q_gripper)
    labels += ["gp_x", "gp_y", "gp_z"]                              # [6:9]  제어점 grasp_point
    labels += ["grip_yaw_sin2phi", "grip_yaw_cos2phi"]              # [9:11] 그리퍼 yaw (180° 대칭)
    labels += ["cube_x", "cube_y", "cube_z"]                        # [11:14] 큐브 추정 위치
    if variant == "sym":
        labels += ["cube_yaw_sin4th", "cube_yaw_cos4th"]            # [14:16] 큐브 yaw (90° 대칭)
    else:
        labels += ["cube_yaw_sin", "cube_yaw_cos"]
    labels += ["cube-gp_x", "cube-gp_y", "cube-gp_z"]               # [16:19]
    labels += ["goal-cube_x", "goal-cube_y", "goal-cube_z"]         # [19:22]
    labels += ["goal-gp_x", "goal-gp_y", "goal-gp_z"]               # [22:25]
    labels += ["grasped_est", "closed_cmd", "time_left_frac"]       # [25] [26] [27]
    if variant == "sym":
        labels += ["align_grasp_fold45", "align_place_fold45"]      # [28] [29]
    if include_goal_margin:
        labels += ["goal_margin_norm", "goal_inside"]               # [30] [31]
    return labels


# ---------------------------------------------------------------------------
# 실행기와 같은 방식으로 정책·IK·PolicyCore 구성
# ---------------------------------------------------------------------------
def load_runner_cfg(config_path: Path) -> dict:
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def build_core(run: str, which: str):
    """real/policy_runner.py main() 과 동일: run_config → load_policy → ArmKinematics → PolicyCore."""
    run_dir = ROOT / "runs" / run
    cfg = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8"))
    model = load_policy(run_dir / f"policy_{which}.zip", cfg["training"]["algorithm"])
    c = cfg["control"]
    kin = ArmKinematics(DEFAULT_MODEL, iterations=c["ik_iterations"], damping=c["ik_damping"],
                        orientation_weight=c["ik_orientation_weight"])
    return cfg, model, PolicyCore(cfg, kin, model)


class _ObsOverrideModel:
    """predict 직전 관측의 한 차원을 바꾸는 프록시 (실행기의 _ObsGripRemapModel 과 같은 역할)."""

    def __init__(self, model, index: int, value: float) -> None:
        self.model, self.index, self.value = model, int(index), float(value)

    def predict(self, obs, deterministic: bool = True):
        o = np.array(obs, copy=True)
        o[self.index] = self.value
        return self.model.predict(o, deterministic=deterministic)


def _f(r: dict, k: str, default: float = 0.0) -> float:
    v = r.get(k, "")
    return float(v) if v not in ("", None) else default


def _i(r: dict, k: str) -> int:
    v = r.get(k, "")
    return int(float(v)) if v not in ("", None) else 0


# ---------------------------------------------------------------------------
# 재생
# ---------------------------------------------------------------------------
def _roll_to_yaw_sign(cfg: dict, kin: ArmKinematics, roll_offset: float) -> float:
    q_ready = runner_ready_pose(cfg, kin, {"grasp_roll_offset_rad": roll_offset})
    q_p = q_ready.copy()
    q_m = q_ready.copy()
    q_p[ROLL_INDEX] += 0.05
    q_m[ROLL_INDEX] -= 0.05
    dyaw = (float(kin.fk(q_p)["gripper_yaw"]) - float(kin.fk(q_m)["gripper_yaw"]) + math.pi / 2.0) % math.pi - math.pi / 2.0
    return 1.0 if dyaw >= 0.0 else -1.0


def replay(
    rows: list[dict],
    core: PolicyCore,
    remap_target: float,
    ignore_remap: bool = False,
    roll_offset: float = 0.0,
    roll_to_yaw_sign: float = 1.0,
) -> list[dict]:
    """각 행을 PolicyCore 에 넣고, 정책이 실제로 본 관측(obs_in)과 행동을 기록한다."""
    out = []
    prev_state = "POLICY"
    for i, r in enumerate(rows):
        state = r.get("recovery_state", "POLICY") or "POLICY"
        if state != "POLICY":
            # 복구 중: 실행기는 core.step 을 부르지 않음 → 비교 제외
            out.append({"t": _f(r, "t"), "row": i, "skipped": True, "state": state})
            prev_state = state
            continue
        if prev_state != "POLICY":
            # 복구 종료 틱: recovery._finish_wait_detect 가 adapter.reset() (core.reset, steps 유지) 후
            # 이 틱은 복구 출력(행동 0, est 0)을 그대로 기록하고 core.step 은 다음 틱부터 호출된다.
            core.reset()
            out.append({"t": _f(r, "t"), "row": i, "skipped": True, "state": "POLICY(reset)"})
            prev_state = state
            continue
        prev_state = state
        q = np.array([_f(r, f"q_{n}") for n in JOINT_NAMES])
        use_vis = _i(r, "cube_visible") == 1 and _i(r, "vision_frozen") == 0
        cxy = np.array([_f(r, "cube_x"), _f(r, "cube_y")]) if use_vis else None
        cyaw = _f(r, "cube_yaw") if use_vis else None
        core.steps = i
        remap = (_i(r, "grasp_obs_remap") == 1) and not ignore_remap
        recenter = (_i(r, "grasp_obs_recenter") == 1) and not ignore_remap
        obs = core.observe(q, cxy, cyaw)
        # PolicyCore.step 과 같은 순서: 관측 → (프록시 변환) → predict → 닫힘 명령 갱신 → steps+1
        if remap or recenter or abs(roll_offset) > 1e-9:
            proxy = _ObsGripRemapModel(
                core.model,
                value=(remap_target if remap else None),
                recenter=recenter,
                roll_offset=roll_offset,
                roll_to_yaw_sign=roll_to_yaw_sign,
            )
            action, _ = proxy.predict(obs, deterministic=True)
            obs_in = proxy.obs_in
        else:
            obs_in = obs.copy()
            action, _ = core.model.predict(obs_in, deterministic=True)
        action = np.asarray(action, dtype=float)
        core.grip_closed_cmd = bool(action[4] > 0)
        core.steps += 1
        logged = np.array([_f(r, k) for k in ACTION_COLS])
        est = np.asarray(core.last["cube_est"], dtype=float)
        out.append({"t": _f(r, "t"), "row": i, "skipped": False, "state": state, "obs_in": obs_in,
                    "action": action, "logged": logged, "est": est,
                    "est_logged": np.array([_f(r, k) for k in EST_COLS]), "remap": remap})
    return out


def report_fidelity(res: list[dict]) -> None:
    used = [x for x in res if not x["skipped"]]
    if not used:
        print("[재생] 비교 가능한 POLICY 행이 없음")
        return
    d = np.array([np.abs(x["action"] - x["logged"]) for x in used])
    de = np.array([np.abs(x["est"] - x["est_logged"]) for x in used])
    n_skip = len(res) - len(used)
    print(f"[재생] 비교 행 {len(used)} (복구 상태로 제외 {n_skip}), remap 적용 행 {sum(x['remap'] for x in used)}")
    print("  max |재생 - 로그| (로그는 소수 3자리 반올림):")
    for k, name in enumerate(ACTION_COLS):
        j = int(np.argmax(d[:, k]))
        print(f"    {name:7s} {d[j, k]:.4f}  (t={used[j]['t']:.2f}s)")
    print(f"  전체 행동 최대 오차 {d.max():.4f}, 오차>0.05 행 {int((d.max(axis=1) > 0.05).sum())}")
    print(f"  큐브 추정 est_xyz 최대 오차 {de.max() * 1000:.2f} mm")


def nearest(res: list[dict], t: float) -> dict:
    used = [x for x in res if not x["skipped"]]
    return min(used, key=lambda x: abs(x["t"] - t))


def parse_sweep(spec: str) -> tuple[int, np.ndarray]:
    parts = spec.split(":")
    if len(parts) != 4:
        raise SystemExit("--sweep 형식: obs_index:start:stop:n  (예: 5:0.20:0.00:11)")
    idx, a, b, n = int(parts[0]), float(parts[1]), float(parts[2]), int(parts[3])
    return idx, np.linspace(a, b, max(n, 1))


def main() -> None:
    ap = argparse.ArgumentParser(description="실물 로그 오프라인 재생·반사실 스윕 (ROS 불필요)")
    ap.add_argument("--csv", default=None, help="logs/real/*.csv 실물 로그")
    ap.add_argument("--config", default=str(ROOT / "real/config/real.yaml"), help="runner 설정(run/which/grasp_obs_target)")
    ap.add_argument("--run", default=None, help="정책 run 이름 (기본 real.yaml runner.run)")
    ap.add_argument("--which", default=None, choices=["best", "final"], help="기본 real.yaml runner.which")
    ap.add_argument("--at", type=float, default=None, help="스윕/관측 출력 기준 시각 t [s] (가장 가까운 POLICY 행)")
    ap.add_argument("--sweep", action="append", default=[], help="obs_index:start:stop:n (여러 번 지정 가능)")
    ap.add_argument("--show-obs", action="store_true", help="--at 시각에 정책이 본 관측 벡터를 라벨과 함께 출력")
    ap.add_argument("--ignore-remap", action="store_true", help="반사실: grasp_obs_remap 을 무시하고 실제 q_grip 으로 재생")
    ap.add_argument("--roll-offset", type=float, default=None, help="수평 파지 가상 roll 오프셋 [rad] (기본 real.yaml runner.grasp_roll_offset_rad)")
    ap.add_argument("--obs-labels", action="store_true", help="관측 차원 라벨 목록 출력")
    args = ap.parse_args()
    if args.csv:
        print("[비교 범위] PolicyCore 원출력 비교: release/recenter가 적용된 로그의 전체 러너 재현 검증은 tools.analyze_grasp_release 사용")

    rcfg = load_runner_cfg(Path(args.config))
    rn = rcfg.get("runner", {})
    run = args.run or rn.get("run", "A_sym_v8")
    which = args.which or rn.get("which", "best")
    remap_target = float(rn.get("grasp_obs_target", 0.02))
    roll_offset = float(rn.get("grasp_roll_offset_rad", 0.0) or 0.0) if args.roll_offset is None else float(args.roll_offset)
    cfg, model, core = build_core(run, which)
    roll_sign = _roll_to_yaw_sign(cfg, core.kin, roll_offset) if abs(roll_offset) > 1e-9 else 1.0
    ocfg = cfg["observation"]
    labels = observation_labels(ocfg["variant"], bool(ocfg.get("include_goal_margin", False)))
    obs_dim = int(model.observation_space.shape[0])
    if len(labels) != obs_dim:  # 관측 구성이 바뀌면 즉시 드러나게
        labels = labels[:obs_dim] + [f"obs{k}" for k in range(len(labels), obs_dim)]
        print(f"[경고] 라벨 수와 정책 관측 차원({obs_dim})이 다름 → observation.py 확인")
    print(f"[정책] run={run} which={which} variant={ocfg['variant']} obs_dim={obs_dim} remap_target={remap_target}"
          + (f" roll_offset={roll_offset:+.4f}" if abs(roll_offset) > 1e-9 else ""))

    if args.obs_labels:
        for k, name in enumerate(labels):
            print(f"  [{k:2d}] {name}")

    if not args.csv:
        if not args.obs_labels:
            print("--csv 로그를 지정하세요 (--obs-labels 만 단독 실행 가능)")
        return

    path = Path(args.csv)
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    has_remap_col = bool(rows) and "grasp_obs_remap" in rows[0]
    print(f"[로그] {path.name}: {len(rows)} 행, {len(rows[0]) if rows else 0} 열, grasp_obs_remap 열 {'있음' if has_remap_col else '없음'}"
          f"{' (무시: --ignore-remap)' if args.ignore_remap else ''}")
    res = replay(rows, core, remap_target, ignore_remap=args.ignore_remap,
                 roll_offset=roll_offset, roll_to_yaw_sign=roll_sign)
    report_fidelity(res)
    if args.ignore_remap and has_remap_col:
        print("  ※ --ignore-remap: 로그는 remap 상태로 기록됐으므로 remap 행의 오차는 '반사실 차이'를 뜻한다.")

    if args.at is None:
        if args.sweep or args.show_obs:
            print("--sweep / --show-obs 는 --at <t> 가 필요")
        return
    x = nearest(res, args.at)
    print(f"\n[기준 시각] 요청 t={args.at:.2f} → 행 {x['row']} t={x['t']:.3f}s  remap={int(x['remap'])}")
    print("  재생 행동 " + " ".join(f"{n}={v:+.3f}" for n, v in zip(ACTION_COLS, x["action"])))
    print("  로그 행동 " + " ".join(f"{n}={v:+.3f}" for n, v in zip(ACTION_COLS, x["logged"])))
    if args.show_obs:
        for k, name in enumerate(labels):
            print(f"  [{k:2d}] {name:20s} {x['obs_in'][k]:+.4f}")
    for spec in args.sweep:
        idx, vals = parse_sweep(spec)
        print(f"\n[스윕] obs[{idx}] {labels[idx]} (기준값 {x['obs_in'][idx]:+.4f}) 만 바꾼 정책 행동:")
        print(f"  {'value':>8} " + " ".join(f"{n:>7}" for n in ACTION_COLS))
        for v in vals:
            o = np.array(x["obs_in"], copy=True)
            o[idx] = v
            a, _ = model.predict(o.astype(np.float32), deterministic=True)
            print(f"  {v:8.3f} " + " ".join(f"{float(z):+7.3f}" for z in np.asarray(a)))


if __name__ == "__main__":
    main()
