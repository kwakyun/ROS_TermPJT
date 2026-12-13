"""record_video --env-exp 설정 로드 및 명목 평가 정합성 단위 시험.

실행: python -m tests.test_record_video
"""
from __future__ import annotations

import yaml

from pickplace.env import ROOT, PickPlaceEnv, load_config
from pickplace.record_video import load_video_config


def test_load_video_config_env_exp_override() -> None:
    """--env-exp 오버레이가 노이즈/바이어스/부스트/대각 스폰 확률을 비활성화하는지 확인."""
    cfg = load_video_config(
        ROOT / "runs/A_front_p25_h1",
        ["config/exp_A_front_v2_eval_nominal.yaml"],
    )
    rnd = cfg["randomization"]
    assert rnd["joint_obs_bias_rad"] is None, rnd["joint_obs_bias_rad"]
    assert rnd["joint_obs_noise_rad"] is None, rnd["joint_obs_noise_rad"]
    assert rnd["gripper_open_boost_range"] is None, rnd["gripper_open_boost_range"]
    assert rnd["spawn_diag_yaw_prob"] == 0.0, rnd["spawn_diag_yaw_prob"]
    assert cfg["sim"]["servo_preset"] is None, cfg["sim"]["servo_preset"]
    assert cfg["sim"]["jetson_tick"] == "off", cfg["sim"]["jetson_tick"]


def test_reset_seed0_matches_evaluate_config() -> None:
    """load_video_config 와 load_config + eval_nominal 이 Seed 0 시작 상태를 정확히 일치시키는지 확인."""
    cfg_vid = load_video_config(
        ROOT / "runs/A_front_p25_h1",
        ["config/exp_A_front_v2_eval_nominal.yaml"],
    )
    cfg_eval = load_config(
        ROOT / "runs/A_front_p25_h1/run_config.yaml",
        ROOT / "config/exp_A_front_v2_eval_nominal.yaml",
    )
    env_vid = PickPlaceEnv(config=cfg_vid)
    env_eval = PickPlaceEnv(config=cfg_eval)
    try:
        _, info_vid = env_vid.reset(seed=0)
        _, info_eval = env_eval.reset(seed=0)
    finally:
        env_vid.close()
        env_eval.close()
    assert info_vid["start_xy"] == info_eval["start_xy"], (
        info_vid["start_xy"],
        info_eval["start_xy"],
    )
    assert info_vid["start_yaw"] == info_eval["start_yaw"], (
        info_vid["start_yaw"],
        info_eval["start_yaw"],
    )
    sx, sy = info_vid["start_xy"]
    assert abs(sx - 0.308) < 0.005 and abs(sy - (-0.028)) < 0.005, info_vid["start_xy"]


def test_load_video_config_empty_env_exp_preserves_run_config() -> None:
    """env_exp 가 비어 있을 때 원래 run_config.yaml 동작과 구성을 그대로 보존하는지 확인."""
    run_dir = ROOT / "runs/A_front_p25_h1"
    raw_cfg = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8"))
    cfg_default = load_video_config(run_dir)
    cfg_empty = load_video_config(run_dir, [])
    assert cfg_default == raw_cfg
    assert cfg_empty == raw_cfg
    assert cfg_default["randomization"]["spawn_diag_yaw_prob"] == 0.35
    assert cfg_default["randomization"]["joint_obs_bias_rad"] is not None
    assert cfg_default["randomization"]["joint_obs_noise_rad"] is not None
    assert cfg_default["randomization"]["gripper_open_boost_range"] is not None

    env_vid = PickPlaceEnv(config=cfg_default)
    env_raw = PickPlaceEnv(config=raw_cfg)
    try:
        _, info_vid = env_vid.reset(seed=0)
        _, info_raw = env_raw.reset(seed=0)
    finally:
        env_vid.close()
        env_raw.close()
    assert info_vid["start_xy"] == info_raw["start_xy"]
    assert info_vid["start_yaw"] == info_raw["start_yaw"]


def main() -> None:
    tests = [
        ("test_load_video_config_env_exp_override", test_load_video_config_env_exp_override),
        ("test_reset_seed0_matches_evaluate_config", test_reset_seed0_matches_evaluate_config),
        (
            "test_load_video_config_empty_env_exp_preserves_run_config",
            test_load_video_config_empty_env_exp_preserves_run_config,
        ),
    ]
    for name, fn in tests:
        fn()
        print(f"[PASS] {name}")


if __name__ == "__main__":
    main()
