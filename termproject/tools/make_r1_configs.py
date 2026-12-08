"""R1 시도 행렬용 설정 파일 생성 (구 docs/20(→ docs/25 §0) G.3). real.yaml 은 R1-C(기본값) 그대로 두고 A·B 만 파생한다.

  python3 -m tools.make_r1_configs            # → real/config/r1/r1a.yaml, r1b.yaml, r1c.yaml
  python3 real/policy_runner.py --config real/config/r1/r1a.yaml --run A_sym_v8
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = {
    # R1-A 기준선: 실물 보정·복구 OFF (gripper_offset_rad 는 유지)
    "r1a": {"trim_ki": 0.0, "freeze_vision_dist_m": 0.0, "close_hold_q_rad": None, "recovery_enabled": False},
    # R1-B 실물 보정 ON, 복구 OFF (trim_ki 는 real.yaml 값 사용)
    "r1b": {"freeze_vision_dist_m": 0.045, "freeze_vision_max_z_m": 0.055, "close_hold_q_rad": 0.16,
            "recovery_enabled": False},
    # R1-C 기본값 (real.yaml 그대로)
    "r1c": {},
}


def main() -> None:
    base = yaml.safe_load((ROOT / "real/config/real.yaml").read_text(encoding="utf-8"))
    out_dir = ROOT / "real/config/r1"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, over in BLOCKS.items():
        cfg = copy.deepcopy(base)
        cfg["runner"].update(over)
        path = out_dir / f"{name}.yaml"
        header = f"# 자동 생성: python3 -m tools.make_r1_configs (real.yaml + {over or '변경 없음'})\n"
        path.write_text(header + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        r = cfg["runner"]
        print(f"{path.relative_to(ROOT)}: trim_ki={r['trim_ki']} freeze={r['freeze_vision_dist_m']} "
              f"close_hold={r['close_hold_q_rad']} recovery={r['recovery_enabled']}")


if __name__ == "__main__":
    main()
