"""Step 3-1 관측 오차 분석: logs/obs_eval/*.csv → 편향(bias)·잡음(noise) 요약.

파일 이름 규칙 (참값을 이름에서 읽음, 단위 mm, 음수는 m 접두):
    obs_<X>_<Y>_yaw<deg>.csv     예) obs_270_000_yaw0.csv, obs_330_m060_yaw30.csv, obs_390_025_yaw0.csv
기록 (10초 자동 종료):
    timeout 10 ros2 topic echo /cube_obs --csv > logs/obs_eval/obs_270_000_yaw0.csv
실행:
    python3 -m tools.analyze_obs_eval [--dir logs/obs_eval] [--target 0.390 0.000]

참값은 체커 꼭짓점(60 mm 격자)·목표 사각형 변 중점이므로 줄자 없이 정해진다.
yaw 30° 는 손으로 돌린 방향을 알 수 없어 측정 부호에 맞춰 ±30° 중 가까운 쪽을 참값으로 쓴다.
"""
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np

NAME = re.compile(r"obs_(m?\d+)_(m?\d+)_yaw(m?\d+)", re.IGNORECASE)


def _mm(tok: str) -> float:
    return (-1.0 if tok.lower().startswith("m") else 1.0) * float(tok.lstrip("mM")) / 1000.0


def _fold(a: np.ndarray | float) -> np.ndarray:
    """정사각형 대칭: yaw 를 [-45°, 45°) 로 접는다 (detector 와 동일)."""
    return (np.asarray(a) + math.pi / 4) % (math.pi / 2) - math.pi / 4


def _fold_mean(a: np.ndarray) -> float:
    """90° 주기 각도의 평균 (±45° 경계에서 +44°/-44° 가 섞여도 올바르게)."""
    a = np.asarray(a, dtype=float)
    return float(np.arctan2(np.sin(4 * a).mean(), np.cos(4 * a).mean()) / 4)


def load(path: Path) -> tuple[np.ndarray, int]:
    rows, total = [], 0
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = [p for p in line.strip().split(",") if p != ""]
        if len(parts) < 5:
            continue
        try:
            x, y, yaw, valid, _stamp = map(float, parts[-5:])
        except ValueError:
            continue
        total += 1
        if valid > 0.5:
            rows.append((x, y, yaw))
    return np.asarray(rows, dtype=float).reshape(-1, 3), total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="logs/obs_eval")
    ap.add_argument("--target", type=float, nargs=2, default=(0.390, 0.000))
    args = ap.parse_args()
    files = sorted(Path(args.dir).glob("obs_*.csv"))
    if not files:
        raise SystemExit(f"{args.dir} 에 obs_*.csv 가 없습니다.")

    print(f"{'file':<26}{'n':>5}{'det%':>7}{'ex[mm]':>8}{'ey[mm]':>8}{'|e|':>7}"
          f"{'sx':>6}{'sy':>6}{'eyaw[deg]':>10}{'syaw':>7}")
    recs = []
    for f in files:
        m = NAME.search(f.stem)
        if not m:
            print(f"{f.name:<26}  (이름 규칙 불일치 → 건너뜀)")
            continue
        tx, ty, tyaw = _mm(m.group(1)), _mm(m.group(2)), math.radians(_mm(m.group(3)) * 1000.0)
        d, total = load(f)
        if len(d) == 0:
            print(f"{f.name:<26}{0:>5}{0.0:>7.1f}   (유효 검출 없음)")
            continue
        mean = d.mean(axis=0)
        yaw_meas = _fold(d[:, 2])
        if abs(tyaw) > 1e-6:                        # ±30° 중 측정 부호 쪽
            tyaw = math.copysign(abs(tyaw), _fold_mean(yaw_meas))
        eyaw = _fold(yaw_meas - tyaw)
        eyaw = _fold(eyaw - _fold_mean(eyaw)) + _fold_mean(eyaw)   # 경계 근처 값을 평균 주변으로 펼침
        e = np.array([mean[0] - tx, mean[1] - ty])  # 측정 - 참값
        s = d[:, :2].std(axis=0)
        r = {"name": f.name, "t": (tx, ty), "e": e, "s": s, "eyaw": float(eyaw.mean()),
             "syaw": float(eyaw.std()), "det": len(d) / max(total, 1)}
        recs.append(r)
        print(f"{f.name:<26}{len(d):>5}{r['det']*100:>7.1f}{e[0]*1e3:>8.2f}{e[1]*1e3:>8.2f}"
              f"{np.linalg.norm(e)*1e3:>7.2f}{s[0]*1e3:>6.2f}{s[1]*1e3:>6.2f}"
              f"{math.degrees(r['eyaw']):>10.2f}{math.degrees(r['syaw']):>7.2f}")
    if not recs:
        raise SystemExit("분석할 데이터가 없습니다.")

    E = np.array([r["e"] for r in recs])
    bias = float(np.linalg.norm(E, axis=1).max())
    noise = float(np.mean([np.linalg.norm(r["s"]) for r in recs]))
    yaw_bias = float(np.max(np.abs([r["eyaw"] for r in recs])))
    yaw_noise = float(np.mean([r["syaw"] for r in recs]))
    det = float(np.mean([r["det"] for r in recs]))
    print("\n== 요약 (task.yaml randomization 비교용) ==")
    print(f"obs_pos_bias_m    = {bias:.4f}   (최대 |평균오차|, 기준 ≤ 0.003)")
    print(f"obs_pos_noise_m   = {noise:.4f}   (평균 표준편차)")
    print(f"obs_yaw_bias_rad  = {yaw_bias:.4f}   ({math.degrees(yaw_bias):.1f}°, 손 배치 오차 포함)")
    print(f"obs_yaw_noise_rad = {yaw_noise:.4f}   ({math.degrees(yaw_noise):.2f}°)")
    print(f"검출률 평균        = {det*100:.1f}%")
    print(f"전체 평균 오차      = ({E[:,0].mean()*1e3:+.2f}, {E[:,1].mean()*1e3:+.2f}) mm  ← 한쪽으로 일정하면 호모그래피 재보정")

    # 시차 보정(카메라 높이·직하점) 의심 신호: 목표에서 멀수록 오차가 커지는가
    dist = np.array([math.dist(r["t"], args.target) for r in recs])
    mag = np.linalg.norm(E, axis=1)
    if len(recs) >= 4 and dist.std() > 1e-6 and mag.std() > 1e-9:
        corr = float(np.corrcoef(dist, mag)[0, 1])
        print(f"목표거리-오차 상관   = {corr:+.2f}  (> +0.6 이고 편향 > 3 mm 면 카메라 높이·직하점 실측 후 --set-camera 권장)")
    print("판정:", "Case A 후보 (편향 ≤ 3 mm)" if bias <= 0.003 else "편향 > 3 mm → 원인 확인 (호모그래피/시차/HSV)")


if __name__ == "__main__":
    main()
