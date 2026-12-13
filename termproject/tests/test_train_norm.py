"""관측 정규화 분산 하한(obs_norm_min_var) 및 save_folded_ppo 병합 단위 시험.

실행: python tests/test_train_norm.py  (또는 python -m tests.test_train_norm)
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pickplace.train import obs_norm_min_var, save_folded_ppo  # noqa: E402


class _ConstFeatureEnv(gym.Env):
    """obs[4], obs[10] 이 상수인 더미 32차원 관측 / 5차원 행동 환경."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(32,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)
        self._rng = np.random.default_rng(seed)

    def _sample_obs(self) -> np.ndarray:
        obs = self._rng.normal(0.0, 0.1, size=(32,)).astype(np.float32)
        obs[4] = 0.25
        obs[10] = 1.0
        return obs

    def reset(self, *, seed: int | None = None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        return self._sample_obs(), {}

    def step(self, action):
        return self._sample_obs(), 0.0, False, False, {}


def test_obs_norm_min_var_legacy() -> None:
    expected = np.full(32, 1e-6, dtype=np.float64)
    for spec in (None, False):
        v = obs_norm_min_var(32, spec)
        assert v.shape == (32,)
        assert v.dtype == np.float64
        assert np.array_equal(v, expected), f"spec={spec!r}: {v}"


def test_obs_norm_min_var_physical() -> None:
    v = obs_norm_min_var(32, "physical")
    assert v.shape == (32,)
    assert v.dtype == np.float64
    assert np.array_equal(v[0:6], np.full(6, 0.05 ** 2, dtype=np.float64))
    assert np.array_equal(v[6:9], np.full(3, 1e-6, dtype=np.float64))
    assert np.array_equal(v[9:11], np.full(2, 0.10 ** 2, dtype=np.float64))
    assert np.array_equal(v[11:14], np.full(3, 1e-6, dtype=np.float64))
    assert np.array_equal(v[14:16], np.full(2, 0.10 ** 2, dtype=np.float64))
    assert np.array_equal(v[16:25], np.full(9, 1e-6, dtype=np.float64))
    assert np.array_equal(v[25:32], np.full(7, 0.05 ** 2, dtype=np.float64))

    v28 = obs_norm_min_var(28, "physical")
    assert v28.shape == (28,)
    assert np.array_equal(v28[25:28], np.full(3, 0.05 ** 2, dtype=np.float64))


def test_obs_norm_min_var_scalar_and_invalid() -> None:
    v_f = obs_norm_min_var(32, 0.05)
    assert v_f.dtype == np.float64
    assert np.array_equal(v_f, np.full(32, 0.05 ** 2, dtype=np.float64))

    v_i = obs_norm_min_var(32, 1)
    assert v_i.dtype == np.float64
    assert np.array_equal(v_i, np.full(32, 1.0, dtype=np.float64))

    for bad in (0, 0.0, -0.05, True, "unknown", float("nan"), float("inf"), [0.05]):
        raised = False
        try:
            obs_norm_min_var(32, bad)
        except ValueError:
            raised = True
        assert raised, f"expected ValueError for spec={bad!r}"


def test_save_folded_ppo_floor_and_equivalence() -> None:
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from pickplace.rl import AnchoredPPO

    rng = np.random.default_rng(42)
    base_env = DummyVecEnv([lambda: _ConstFeatureEnv(seed=7)])
    vec_norm = VecNormalize(base_env, norm_obs=True, norm_reward=True, clip_obs=100.0)
    model = AnchoredPPO(
        "MlpPolicy",
        vec_norm,
        n_steps=16,
        batch_size=8,
        policy_kwargs={"net_arch": dict(pi=[32, 32], vf=[32, 32])},
        seed=0,
        device="cpu",
    )

    batch = rng.normal(0.0, 0.3, size=(256, 32)).astype(np.float32)
    batch += rng.uniform(-0.2, 0.2, size=(1, 32)).astype(np.float32)
    batch[:, 4] = 0.25
    batch[:, 10] = 1.0

    # 1) obs_rms.var[4] == 0.0, obs_rms.var[10] == 0.0 (비상수 차원은 var > min_var) 인 상태에서
    #    save_folded_ppo 내부 min_var 하한 적용 및 동일 분포 원시 관측 예측 일치를 검증한다.
    vec_norm.obs_rms.mean = batch.mean(axis=0).astype(np.float64)
    vec_norm.obs_rms.var = batch.var(axis=0).astype(np.float64)
    vec_norm.obs_rms.count = 1e9
    assert vec_norm.obs_rms.var[4] == 0.0 and vec_norm.obs_rms.var[10] == 0.0

    min_var = obs_norm_min_var(32, "physical")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        no_floor_path = tmp_dir / "policy_no_floor"
        floored_path = tmp_dir / "policy_floored"

        save_folded_ppo(model, vec_norm, no_floor_path)
        save_folded_ppo(model, vec_norm, floored_path, min_var=min_var)

        no_floor = AnchoredPPO.load(str(no_floor_path), device="cpu")
        folded = AnchoredPPO.load(str(floored_path), device="cpu")

        w_no_floor = no_floor.policy.mlp_extractor.policy_net[0].weight[:, 4]
        w_floored = folded.policy.mlp_extractor.policy_net[0].weight[:, 4]
        w_floored_10 = folded.policy.mlp_extractor.policy_net[0].weight[:, 10]
        v_floored = folded.policy.mlp_extractor.value_net[0].weight[:, 4]

        norm_no_floor = float(torch.linalg.norm(w_no_floor).item())
        norm_floored = float(torch.linalg.norm(w_floored).item())
        norm_floored_10 = float(torch.linalg.norm(w_floored_10).item())
        norm_v_floored = float(torch.linalg.norm(v_floored).item())

        assert norm_floored < 50.0, f"expected ||w[:,4]||_2 < 50, got {norm_floored}"
        assert norm_floored_10 < 50.0, f"expected ||w[:,10]||_2 < 50, got {norm_floored_10}"
        assert norm_v_floored < 50.0, f"expected ||v[:,4]||_2 < 50, got {norm_v_floored}"
        assert norm_no_floor > norm_floored * 100.0, (
            f"expected unfloored norm ({norm_no_floor}) >> floored norm ({norm_floored})"
        )

        # 동일 분포(상수 obs[4], obs[10]) 원시 관측에서 접힌 정책과 정규화+비접힘 정책 일치
        raw_obs = rng.normal(0.0, 0.3, size=(16, 32)).astype(np.float32)
        raw_obs[:, 4] = 0.25
        raw_obs[:, 10] = 1.0
        for row in raw_obs:
            act_folded, _ = folded.predict(row, deterministic=True)
            act_unfolded, _ = model.predict(vec_norm.normalize_obs(row), deterministic=True)
            diff = float(np.max(np.abs(act_folded - act_unfolded)))
            assert diff < 1e-5, f"max diff {diff} >= 1e-5"

        act_folded_b, _ = folded.predict(raw_obs, deterministic=True)
        act_unfolded_b, _ = model.predict(vec_norm.normalize_obs(raw_obs), deterministic=True)
        assert float(np.max(np.abs(act_folded_b - act_unfolded_b))) < 1e-5

        # 2) train.py BC 초기화처럼 obs_rms.var 에 이미 min_var 하한이 반영된 경우
        #    obs[4], obs[10] 이 섭동된 관측에서도 1e-5 이내 일치해야 한다.
        small_batch = rng.normal(0.0, 0.02, size=(256, 32)).astype(np.float32)
        small_batch[:, 4] = 0.25
        small_batch[:, 10] = 1.0
        vec_norm.obs_rms.mean = small_batch.mean(axis=0).astype(np.float64)
        vec_norm.obs_rms.var = np.maximum(small_batch.var(axis=0).astype(np.float64), min_var)
        floored2_path = tmp_dir / "policy_floored2"
        save_folded_ppo(model, vec_norm, floored2_path, min_var=min_var)
        folded2 = AnchoredPPO.load(str(floored2_path), device="cpu")

        perturbed_obs = rng.normal(0.0, 0.05, size=(16, 32)).astype(np.float32)
        perturbed_obs[:, 4] = 0.25 + rng.normal(0.0, 0.05, size=16).astype(np.float32)
        perturbed_obs[:, 10] = 1.0 + rng.normal(0.0, 0.05, size=16).astype(np.float32)
        act_f2, _ = folded2.predict(perturbed_obs, deterministic=True)
        act_u2, _ = model.predict(vec_norm.normalize_obs(perturbed_obs), deterministic=True)
        assert float(np.max(np.abs(act_f2 - act_u2))) < 1e-5

    vec_norm.close()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
