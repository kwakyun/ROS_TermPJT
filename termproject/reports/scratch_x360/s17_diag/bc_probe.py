"""s17 붕괴 진단용 BC-only 재현 프로브 (코드 수정 없음, train.py BC 경로를 그대로 따라 한다).

train.py main() 의 PPO + demo_episodes>0 (init_from/resume 없음) 분기 중 BC 까지를 복제하고,
t=0 quick_eval 과 같은 조건(seed 50000.., 30회, 결정적)으로 평가하면서 end_reason 을 함께 기록한다.
torch RNG 소비 순서: AnchoredPPO(seed=...) 생성(set_random_seed + 정책 초기화) → BC randperm. 시연 수집은 env np_random 만 쓴다.
추가 측정(전체 데이터 actor MSE)은 no_grad forward 만 하므로 RNG 를 소비하지 않는다.

사용: python3 reports/scratch_x360/s17_diag/bc_probe.py --seeds 7 17 [--out DIR]
"""
from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np

EXP = [
    "config/exp_A_front_v1.yaml", "config/exp_A_front_v1_r1.yaml", "config/exp_A_front_p25.yaml",
    "config/exp_A_front_p25_stage1.yaml", "config/exp_A_front_p25_scratch_x360.yaml",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--out", default="reports/scratch_x360/s17_diag")
    args = ap.parse_args()

    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from pickplace.env import PickPlaceEnv, load_config
    from pickplace.rl import AnchoredPPO
    from pickplace.train import collect_demo_transitions, obs_norm_min_var

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(*EXP)
    tr = cfg["training"]
    p = tr["ppo"]
    torch.set_num_threads(int(tr.get("torch_threads", 2)))
    demo_episodes = int(tr.get("demo_episodes", 0))

    t_demo = time.time()
    d_obs, _, d_act, _, _, d_ret, ok_eps, _ = collect_demo_transitions(
        cfg, demo_episodes, markov=True, recovery_episodes=int(tr.get("recovery_demo_episodes", 0)),
    )
    demo_info = {"transitions": int(len(d_obs)), "ok_eps": int(ok_eps),
                 "obs_sha_sum": float(np.asarray(d_obs, dtype=np.float64).sum()),
                 "act_sum": float(np.asarray(d_act, dtype=np.float64).sum()),
                 "seconds": round(time.time() - t_demo, 1)}
    print("[demo]", demo_info, flush=True)

    for seed in args.seeds:
        t0 = time.time()
        venv = DummyVecEnv([lambda: PickPlaceEnv(config=cfg)])
        venv.seed(seed)
        vec_norm = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=100.0, clip_reward=10.0,
                                gamma=float(tr["gamma"]))
        obs_min_var = obs_norm_min_var(int(vec_norm.observation_space.shape[0]), tr.get("obs_norm_min_std"))
        lr_start = float(tr["learning_rate"])
        lin_lr = lambda rem: float(lr_start * 0.2 + (lr_start - lr_start * 0.2) * rem)  # noqa: E731
        model = AnchoredPPO(
            "MlpPolicy", vec_norm, learning_rate=lin_lr, n_steps=int(p["n_steps"]),
            batch_size=int(p["batch_size"]), n_epochs=int(p["n_epochs"]), gamma=float(tr["gamma"]),
            gae_lambda=float(p["gae_lambda"]), clip_range=float(p["clip_range"]),
            target_kl=float(p.get("target_kl", 0.015)), ent_coef=float(p["ent_coef"]),
            vf_coef=float(p.get("vf_coef", 0.5)), max_grad_norm=float(p.get("max_grad_norm", 0.5)),
            policy_kwargs={"net_arch": dict(pi=list(tr["net_arch"]), vf=list(tr["net_arch"]))},
            seed=seed, device=tr["device"], verbose=0,
        )
        vec_norm.obs_rms.mean = d_obs.mean(axis=0).astype(np.float64)
        vec_norm.obs_rms.var = np.maximum(d_obs.var(axis=0).astype(np.float64), obs_min_var)
        vec_norm.obs_rms.count = 1e9
        vec_norm.ret_rms.mean = float(d_ret.mean())
        vec_norm.ret_rms.var = max(float(d_ret.var()), 1.0)
        vec_norm.ret_rms.count = float(len(d_ret))
        obs_mean = torch.as_tensor(vec_norm.obs_rms.mean, dtype=torch.float32, device=model.device)
        obs_std = torch.sqrt(torch.as_tensor(vec_norm.obs_rms.var, dtype=torch.float32, device=model.device)
                             + float(vec_norm.epsilon))
        ret_std = float(np.sqrt(vec_norm.ret_rms.var + float(vec_norm.epsilon)))
        X = torch.as_tensor(d_obs, dtype=torch.float32, device=model.device)
        Y = torch.as_tensor(d_act, dtype=torch.float32, device=model.device)
        G = torch.as_tensor(d_ret / ret_std, dtype=torch.float32, device=model.device)
        Xn = torch.clamp((X - obs_mean) / obs_std, -float(vec_norm.clip_obs), float(vec_norm.clip_obs))

        bc_epochs = int(tr.get("bc_epochs", 120))
        bc_lr = float(tr.get("bc_lr", 0.003))
        bc_bs = 256
        opt = torch.optim.Adam(model.policy.parameters(), lr=bc_lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, bc_epochs), eta_min=bc_lr * 0.1)
        model.policy.set_training_mode(True)
        epochs = []
        last_actor = last_critic = 0.0
        for ep in range(bc_epochs):
            idx = torch.randperm(len(Xn), device=model.device)
            b_losses = []
            for i in range(0, len(Xn), bc_bs):
                b = idx[i: i + bc_bs]
                pred_act = model.policy.get_distribution(Xn[b]).mode()
                pred_val = model.policy.predict_values(Xn[b]).squeeze(-1)
                actor_mse = ((pred_act - Y[b]) ** 2).mean()
                critic_mse = ((pred_val - G[b]) ** 2).mean()
                loss = actor_mse + 0.5 * critic_mse
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 1.0)
                opt.step()
                last_actor, last_critic = float(actor_mse.item()), float(critic_mse.item())
                b_losses.append(last_actor)
            sched.step()
            with torch.no_grad():
                full = float(((model.policy.get_distribution(Xn).mode() - Y) ** 2).mean().item())
            epochs.append({"epoch": ep + 1, "batch_actor_mean": float(np.mean(b_losses)),
                           "batch_actor_last": last_actor, "full_actor_mse": full})
        with torch.no_grad():
            model.policy.log_std.data.fill_(float(tr.get("bc_init_log_std", -2.6)))
            per_dim = ((model.policy.get_distribution(Xn).mode() - Y) ** 2).mean(dim=0).cpu().numpy().tolist()
        bc_seconds = round(time.time() - t0, 1)

        # quick_eval 과 같은 조건 + end_reason 기록
        env = PickPlaceEnv(config=cfg)
        succ, stages, reasons, steps_l = 0, [], [], []
        episodes = int(tr["eval_episodes"])
        for i in range(episodes):
            obs, _ = env.reset(seed=50000 + i)
            done, n = False, 0
            while not done:
                act, _ = model.predict(vec_norm.normalize_obs(obs), deterministic=True)
                obs, _, term, trunc, info = env.step(act)
                done = term or trunc
                n += 1
            succ += int(info["is_success"])
            stages.append(int(info["max_stage"]))
            reasons.append(str(info.get("end_reason")))
            steps_l.append(n)
        env.close()
        res = {
            "seed": seed, "bc_last_batch_actor_mse": last_actor, "bc_last_batch_critic_mse": last_critic,
            "final_full_actor_mse": epochs[-1]["full_actor_mse"], "per_dim_actor_mse": per_dim,
            "eval_success_rate": succ / episodes, "eval_mean_max_stage": float(np.mean(stages)),
            "end_reasons": dict(collections.Counter(reasons)), "stage_hist": dict(collections.Counter(stages)),
            "mean_ep_steps": float(np.mean(steps_l)), "bc_seconds": bc_seconds,
            "total_seconds": round(time.time() - t0, 1), "demo": demo_info, "epochs": epochs,
        }
        (out / f"bc_probe_seed{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"[seed {seed}] last_batch_actor={last_actor:.5f} full_actor={epochs[-1]['full_actor_mse']:.5f} "
              f"succ={succ}/{episodes} stage={np.mean(stages):.2f} reasons={dict(collections.Counter(reasons))} "
              f"t={res['total_seconds']}s", flush=True)
        vec_norm.close()


if __name__ == "__main__":
    main()
