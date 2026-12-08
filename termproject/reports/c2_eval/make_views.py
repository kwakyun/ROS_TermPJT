"""W11 C3 평가용 run '보기' 디렉터리 생성 (정책 계약 = run_config control.* 유지, 학습 env 의 서보·틱 DR 키만 제거).

이유: tools.sim_faults.RealisticSimRobot 은 PickPlaceEnv 를 상속하므로 v2 run_config 를 그대로 주면 env 자체의
servo_preset/DR/jetson_tick 이 reset 때 샘플(RNG 소비)되고 스위트의 서보 모델과 겹친다. jitter_metrics·analyze 도
run_config 를 그대로 env 로 쓴다. 보기 디렉터리는 config/exp_A_front_v2_eval_nominal.yaml 을 덮어써 r1 과 같은 env 를 만든다.

  python reports/c2_eval/make_views.py --src A_front_v2 --dst A_front_v2_view
  python reports/c2_eval/make_views.py --src A_front_v1_r1 --dst A_front_v2_r1cmd --action-base commanded --bound 0.12
"""
import argparse, shutil
from pathlib import Path
import yaml
from pickplace.env import ROOT, deep_update

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dst", required=True)
ap.add_argument("--action-base", default=None)
ap.add_argument("--bound", type=float, default=None)
a = ap.parse_args()
src, dst = ROOT / "runs" / a.src, ROOT / "runs" / a.dst
dst.mkdir(parents=True, exist_ok=True)
cfg = yaml.safe_load((src / "run_config.yaml").read_text(encoding="utf-8"))
nom = yaml.safe_load((ROOT / "config" / "exp_A_front_v2_eval_nominal.yaml").read_text(encoding="utf-8"))
cfg = deep_update(cfg, nom)
for k in ("servo_preset", "jetson_tick", "servo_dynamics"):
    cfg.get("sim", {}).pop(k, None)
cfg.get("randomization", {}).pop("servo_fit_scale", None)
cfg.get("randomization", {}).pop("servo_unmeasured_range", None)
if a.action_base:
    cfg.setdefault("control", {})["action_base"] = a.action_base
if a.bound is not None:
    cfg.setdefault("control", {})["action_base_bound_rad"] = a.bound
hdr = f"# W11 C3 평가 보기 (src={a.src}): 학습 env 서보·틱 키 제거, control 계약 유지\n"
(dst / "run_config.yaml").write_text(hdr + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
for w in ("best", "final"):
    p = src / f"policy_{w}.zip"
    if p.exists():
        shutil.copyfile(p, dst / f"policy_{w}.zip")
print("view", dst, "control:", {k: cfg["control"].get(k) for k in ("action_base", "action_base_bound_rad")},
      "sim servo:", cfg["sim"].get("servo_preset"), cfg["sim"].get("jetson_tick"))
