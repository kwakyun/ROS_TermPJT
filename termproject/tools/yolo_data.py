"""YOLO 큐브 데이터 공용 형식 (docs/28 §3): 프레임 라벨 CSV ↔ YOLO-OBB 데이터셋.

프레임 폴더 구조 (시뮬 생성기·실물 수집·라벨 도구 공통):
  <dir>/frames/*.png         원본 640x480 프레임 (/top_cam 과 같은 형식)
  <dir>/labels.csv           LABEL_COLUMNS, 한 줄 = 한 프레임
    has_cube 1 이면 x1..y4 = 큐브 윗면 4꼭짓점, 원본 프레임 픽셀(OpenCV 규약, 둘레 순서)
    ignore 1 이면 학습·평가에서 뺀다(부분 가림 애매 프레임, 미확인 프레임)
    src = sim | hsv | human (human 이 다른 것을 덮는다)
    session = 분할 단위(같은 세션은 같은 split, 회차 단위 분할 docs/28 §3)

YOLO 데이터셋 = 모델 입력(vision_yolo.prepare_input: ROI 자르기 + 가로 unsquash)과 같은 전처리를 거친 이미지.
"""
from __future__ import annotations

import csv
import hashlib
import shutil
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np
import yaml

from real.vision_yolo import input_scale_x, prepare_input, project_corners, yolo_label_from_corners

CORNER_COLS = [f"{a}{i}" for i in range(1, 5) for a in ("x", "y")]
LABEL_COLUMNS = ["file", "session", "has_cube", "ignore", "vis", "src"] + CORNER_COLS + ["tag", "note"]


def corners_of(row: dict) -> Optional[np.ndarray]:
    if str(row.get("has_cube", "0")) != "1":
        return None
    return np.array([[float(row[f"x{i}"]), float(row[f"y{i}"])] for i in range(1, 5)])


def make_row(file: str, session: str, corners: Optional[np.ndarray], src: str, vis: float = float("nan"),
             ignore: bool = False, tag: str = "", note: str = "") -> dict:
    r = {"file": file, "session": session, "has_cube": int(corners is not None), "ignore": int(ignore),
         "vis": f"{vis:.3f}", "src": src, "tag": tag, "note": note}
    c = np.full((4, 2), np.nan) if corners is None else np.asarray(corners, float).reshape(4, 2)
    for i in range(4):
        r[f"x{i + 1}"] = f"{c[i, 0]:.3f}"
        r[f"y{i + 1}"] = f"{c[i, 1]:.3f}"
    return r


def write_labels(path: Path, rows: Iterable[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LABEL_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in LABEL_COLUMNS})


def read_labels(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def merged_labels(frame_dir: Path) -> list[dict]:
    """labels.csv 에 labels_human.csv(있으면)를 file 기준으로 덮어쓴다."""
    rows = {r["file"]: r for r in read_labels(frame_dir / "labels.csv")}
    hp = frame_dir / "labels_human.csv"
    if hp.exists():
        for r in read_labels(hp):
            rows[r["file"]] = r
    return list(rows.values())


def split_of(session: str, val_frac: float, test_frac: float, salt: str = "yolo") -> str:
    """세션 이름 해시로 고정 분할 (같은 세션 = 같은 split)."""
    h = int(hashlib.sha1(f"{salt}:{session}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test_frac else ("val" if h < test_frac + val_frac else "train")


def build_dataset(frame_dirs: list[Path], out: Path, det_cfg: dict, val_frac: float = 0.15,
                  test_frac: float = 0.15, split_override: Optional[dict] = None) -> dict:
    """프레임 폴더들 → YOLO-OBB 데이터셋(out/images|labels/{train,val,test}, out/data.yaml). 통계 반환."""
    roi, ux = det_cfg.get("roi_px"), float(det_cfg.get("unsquash_x", 1.0))
    if out.exists():
        shutil.rmtree(out)
    stats: dict = {}
    for fd in frame_dirs:
        for r in merged_labels(fd):
            if str(r.get("ignore", "0")) == "1":
                stats["ignored"] = stats.get("ignored", 0) + 1
                continue
            sp = (split_override or {}).get(r["session"]) or split_of(r["session"], val_frac, test_frac)
            img = cv2.imread(str(fd / r["file"]))
            if img is None:
                raise FileNotFoundError(fd / r["file"])
            inp = prepare_input(img, roi, ux)
            sx = input_scale_x(roi, img.shape[1], ux)
            stem = f"{fd.name}__{Path(r['file']).stem}"
            (out / "images" / sp).mkdir(parents=True, exist_ok=True)
            (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / "images" / sp / f"{stem}.png"), inp)
            c = corners_of(r)
            line = "" if c is None else yolo_label_from_corners(project_corners(c, roi, sx), inp.shape[1], inp.shape[0])
            (out / "labels" / sp / f"{stem}.txt").write_text(line + ("\n" if line else ""), encoding="utf-8")
            key = f"{sp}_{'pos' if c is not None else 'neg'}"
            stats[key] = stats.get(key, 0) + 1
    data = {"path": str(out.resolve()), "train": "images/train", "val": "images/val", "names": {0: "cube"}}
    if (out / "images" / "test").exists():
        data["test"] = "images/test"
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return stats


def selftest() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        fd = Path(d) / "sessA"
        (fd / "frames").mkdir(parents=True)
        img = np.full((480, 640, 3), 80, np.uint8)
        corners = np.array([[300.0, 200.0], [320.0, 200.0], [320.0, 215.0], [300.0, 215.0]])
        cv2.fillPoly(img, [corners.astype(np.int32)], (0, 120, 255))
        cv2.imwrite(str(fd / "frames" / "a.png"), img)
        cv2.imwrite(str(fd / "frames" / "b.png"), img)
        write_labels(fd / "labels.csv", [make_row("frames/a.png", "s1", corners, "hsv"),
                                         make_row("frames/b.png", "s2", None, "hsv", ignore=True)])
        write_labels(fd / "labels_human.csv", [make_row("frames/b.png", "s2", None, "human")])
        cfg = {"roi_px": [150, 60, 460, 420], "unsquash_x": 1.3333}
        st = build_dataset([fd], Path(d) / "ds", cfg, split_override={"s1": "train", "s2": "val"})
        assert st == {"train_pos": 1, "val_neg": 1}, st
        lab = (Path(d) / "ds/labels/train/sessA__a.txt").read_text().split()
        n = np.array([float(v) for v in lab[1:]]).reshape(4, 2)
        inp = cv2.imread(str(Path(d) / "ds/images/train/sessA__a.png"))
        assert inp.shape == (360, 413, 3)
        px = n * [inp.shape[1], inp.shape[0]] - 0.5
        assert np.allclose(px, project_corners(corners, cfg["roi_px"], 413 / 310), atol=1e-4)
        assert (Path(d) / "ds/labels/val/sessA__b.txt").read_text() == ""
        assert yaml.safe_load((Path(d) / "ds/data.yaml").read_text())["names"] == {0: "cube"}
    assert split_of("x", 0.15, 0.15) == split_of("x", 0.15, 0.15)
    print("yolo_data selftest PASS")


if __name__ == "__main__":
    selftest()
