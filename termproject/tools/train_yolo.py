"""YOLOv8n-OBB 큐브 탐지 학습 (docs/28 Y4·Y5b). 프레임 폴더(labels.csv) → 데이터셋 → 학습 → real/models/<name>.pt

예:
  # 합성 사전학습 (개발 PC)
  python -m tools.train_yolo --frames logs/yolo/sim/v1a logs/yolo/sim/v1b --name cube_obb_sim --epochs 40
  # 실물 미세조정 (실습실, 합성 가중치에서 시작)
  python -m tools.train_yolo --frames logs/yolo/real/20261210/* --base real/models/cube_obb_sim.pt --name cube_obb --epochs 60

- 전처리는 실행 경로와 같은 vision_yolo.prepare_input(ROI 자르기 + 가로 unsquash)로 데이터셋을 만든다(real.yaml detector).
- 분할은 세션 단위(tools.yolo_data.split_of). --split 으로 세션을 직접 지정할 수 있다(예: --split trial_3=test).
- 오프라인 실습실: plots 를 끈다(ultralytics 가 글꼴을 내려받으려 함). 가중치 base 는 로컬 파일이어야 한다.
"""
from __future__ import annotations

import argparse
import glob
import shutil
import time
from pathlib import Path

import yaml

from pickplace.env import ROOT
from tools.yolo_data import build_dataset


def expand(patterns: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in patterns:
        hits = sorted(glob.glob(str(ROOT / p) if not Path(p).is_absolute() else p))
        out += [Path(h) for h in hits if (Path(h) / "labels.csv").exists()]
    if not out:
        raise SystemExit(f"labels.csv 가 있는 프레임 폴더가 없다: {patterns}")
    return out


def sanitize_checkpoint(path: Path) -> None:
    """ultralytics 체크포인트 train_args 의 절대경로를 termproject 기준 상대경로로 바꾼다(커밋 위생, AGENTS §5.2)."""
    import torch

    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    root = str(ROOT.resolve())

    def rel(v: str) -> str:
        return v[len(root) + 1:] if v.startswith(root + "/") else Path(v).name

    def is_abs(v: object) -> bool:
        return isinstance(v, str) and (v.startswith("/") or v[1:3] == ":\\")

    dicts = [ck.get("train_args") or {}]
    for key in ("model", "ema"):
        obj = ck.get(key)
        if obj is None:
            continue
        a = getattr(obj, "args", None)
        if isinstance(a, dict):
            dicts.append(a)
        for attr, v in list(vars(obj).items()):          # 예: model.pt_path
            if is_abs(v):
                setattr(obj, attr, rel(v))
    for args in dicts:
        for k, v in list(args.items()):
            if is_abs(v):
                args[k] = rel(v)
    torch.save(ck, str(path))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", nargs="+", required=True, help="프레임 폴더(glob 가능, labels.csv 필요)")
    ap.add_argument("--name", required=True, help="결과 가중치 이름 → real/models/<name>.pt")
    ap.add_argument("--base", default="real/models/yolov8n-obb.pt", help="시작 가중치")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=None, help="기본: real.yaml detector.imgsz")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--split", nargs="*", default=[], help="세션=split 강제 (train|val|test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dry", action="store_true", help="데이터셋만 만들고 학습하지 않음")
    args = ap.parse_args()

    det = yaml.safe_load((ROOT / "real/config/real.yaml").read_text(encoding="utf-8"))["detector"]
    imgsz = int(args.imgsz or det.get("imgsz", 416))
    dirs = expand(args.frames)
    override = dict(s.split("=", 1) for s in args.split)
    ds = ROOT / "logs/yolo/datasets" / args.name
    t0 = time.time()
    stats = build_dataset(dirs, ds, det, args.val_frac, args.test_frac, override)
    print(f"[train_yolo] 데이터셋 {ds} ({time.time() - t0:.0f} s): {stats}")
    if args.dry:
        return
    if stats.get("val_pos", 0) == 0:
        raise SystemExit("검증 양성 0장: --val-frac 또는 --split 으로 검증 세션을 지정한다")

    import ultralytics
    from ultralytics import YOLO

    base = Path(args.base) if Path(args.base).is_absolute() else ROOT / args.base
    if not base.exists():
        raise SystemExit(f"시작 가중치 없음: {base} (real/models/README.md)")
    model = YOLO(str(base), task="obb")
    t0 = time.time()
    model.train(
        data=str(ds / "data.yaml"), epochs=args.epochs, imgsz=imgsz, batch=args.batch, workers=args.workers,
        device=args.device, patience=args.patience, seed=args.seed, deterministic=True,
        project=str(ROOT / "runs_yolo"), name=args.name, exist_ok=True, plots=False, verbose=False,
        # 고정 카메라·고정 큐브 크기: 크기 증강은 좁게, 회전은 넓게(큐브 yaw ±π), 색조는 주황 유지 범위
        scale=0.2, degrees=180.0, translate=0.1, fliplr=0.5, flipud=0.5, mosaic=0.5, hsv_h=0.01, hsv_s=0.5, hsv_v=0.4,
    )
    best = ROOT / "runs_yolo" / args.name / "weights" / "best.pt"
    dst = ROOT / "real/models" / f"{args.name}.pt"
    shutil.copy2(best, dst)
    sanitize_checkpoint(dst)
    m = model.trainer.metrics or {}
    meta = {
        "name": args.name, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "train_s": round(time.time() - t0),
        "base": str(Path(args.base)), "frames": [str(d.relative_to(ROOT)) if d.is_relative_to(ROOT) else str(d) for d in dirs],
        "split_override": override, "dataset_stats": stats, "imgsz": imgsz, "epochs": args.epochs, "seed": args.seed,
        "ultralytics": ultralytics.__version__,
        "preprocess": {"roi_px": det.get("roi_px"), "unsquash_x": det.get("unsquash_x")},
        "val_metrics": {k: round(float(v), 4) for k, v in m.items()},
    }
    dst.with_suffix(".yaml").write_text(yaml.safe_dump(meta, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"[train_yolo] 저장 {dst} (+ .yaml)  val {meta['val_metrics']}")
    print(f"[train_yolo] 평가: python -m tools.eval_yolo_cube --model {dst.relative_to(ROOT)} --frames {' '.join(args.frames)} --split test")


if __name__ == "__main__":
    main()
