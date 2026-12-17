"""12/17 실물 회차 실패 분류 (읽기 전용 · ROS 불필요).

각 러너 CSV(46필드)에서 회차 1행을 뽑는다.
- 적용 오프셋은 파일 시각으로 정한다(README_20261217.md, docs/41 §4-2, docs/42 §4-6·§4-7).
- 결과 판정(들기·개방·2초 유지·손 안)은 tools.eval_day.summarize_trial 을 그대로 재사용한다.
- 닫힘 이벤트 = hold_close 0→1 상승 에지(정책 그립 출력이 닫힘으로 넘어간 첫 틱).
  Δ = 관측 큐브(오프셋 포함 검출 좌표, 미검출이면 추정값) − FK 그립점(측정 q, run_config grasp_offset_local).
  Δx > 0 이면 그립점이 큐브보다 짧다(docs/42 §4-3 부호와 같음).
  파지 여부 = hold_close 가 끝난 첫 틱의 q_gripper 가 0.08~0.35 rad(eval_day 들기 판정과 같은 범위).
- 미개방 회차: 끝 6 s 의 정책 그립 출력·개방 래치·추정 높이 요약.

사용: python3 -m tools.analyze_real_failures_1217 [--json out.json]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

from pickplace.env import DEFAULT_MODEL
from pickplace.kinematics import ArmKinematics, JOINT_NAMES
from tools.eval_day import GOAL_XY, summarize_trial

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs/real"
RUN_CFG = ROOT / "runs/A_front_p25_h1/run_config.yaml"
OBS_X_MAX = 0.330          # 동결 run_config task.spawn.x 상한 (정책이 보는 좌표 기준)
OBS_Y_ABS = 0.060
TAIL_S = 6.0

# (파일 시각 접두, 세션 이름, 적용 x 오프셋, 시간대, 비고)
SESSIONS = [
    ("1646", "오후 F0 (카메라 기울어짐)", 0.000, "오후", "tilt"),
    ("1651", "오후 F0 (카메라 기울어짐)", 0.000, "오후", "tilt"),
    ("1659", "오후 F0 (카메라 기울어짐)", 0.000, "오후", "tilt"),
    ("1710", "오후 카메라 복원·오프셋 0", 0.000, "오후", ""),
    ("1714", "오후 +8 mm", 0.008, "오후", ""), ("1717", "오후 +8 mm", 0.008, "오후", ""),
    ("1720", "오후 +8 mm", 0.008, "오후", ""), ("1723", "오후 +8 mm", 0.008, "오후", ""),
    ("1725", "오후 +8 mm", 0.008, "오후", ""), ("1729", "오후 +8 mm", 0.008, "오후", ""),
    ("181", "1차 18:14", 0.008, "저녁", ""),
    ("1830", "2차 18:30", 0.008, "저녁", ""), ("1831", "2차 18:30", 0.008, "저녁", ""),
    ("1832", "2차 18:30", 0.008, "저녁", ""),
    ("184", "3차 18:42", 0.008, "저녁", ""), ("1845", "3차 18:42", 0.008, "저녁", ""),
    ("193", "4차 19:30", 0.008, "저녁", ""),
    ("194", "5차 19:41 (+4 mm)", 0.004, "저녁", ""),
    ("2028", "6차 20:28", 0.008, "저녁", ""), ("2029", "6차 20:28", 0.008, "저녁", ""),
    ("2030", "6차 20:28", 0.008, "저녁", ""),
    ("2039", "7차 20:39", 0.008, "저녁", ""), ("204", "7차 20:39", 0.008, "저녁", ""),
]


def session_of(name: str):
    hhmm = name.split("_")[1]
    best = max((s for s in SESSIONS if hhmm.startswith(s[0])), key=lambda s: len(s[0]))
    return best


def kin_from_cfg():
    cfg = yaml.safe_load(RUN_CFG.read_text(encoding="utf-8"))
    c = cfg["control"]
    kin = ArmKinematics(DEFAULT_MODEL, iterations=c["ik_iterations"], damping=c["ik_damping"],
                        orientation_weight=c["ik_orientation_weight"])
    kin.grasp_offset = np.asarray(c["grasp_offset_local"], dtype=float)
    return kin


def fnum(r, k, default=float("nan")):
    v = r[k].strip()
    return float(v) if v else default


def analyze(path: Path, kin) -> dict:
    _, sess, off, tod, note = session_of(path.name)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    s = summarize_trial(path, [off, 0.0])
    first_vis = next(r for r in rows if r["cube_visible"].strip() == "1")
    obs0 = (fnum(first_vis, "cube_x"), fnum(first_vis, "cube_y"), math.degrees(fnum(first_vis, "cube_yaw")))
    q = lambda r: np.array([fnum(r, "q_" + n) for n in JOINT_NAMES])

    closes = []
    for i in range(1, len(rows)):
        if rows[i]["hold_close"] == "1" and rows[i - 1]["hold_close"] != "1":
            r = rows[i]
            gp = kin.fk(q(r))["grasp_point"]
            gt = kin.fk(np.array([fnum(rows[i - 1], "tgt_" + n) for n in JOINT_NAMES]))["grasp_point"]  # 닫힘 직전 틱 목표(닫힘 틱은 현재 자세 유지)
            vis = r["cube_visible"].strip() == "1"
            cx, cy = (fnum(r, "cube_x"), fnum(r, "cube_y")) if vis else (fnum(r, "est_x"), fnum(r, "est_y"))
            end = next((rows[j] for j in range(i, len(rows)) if rows[j]["hold_close"] != "1"), rows[-1])
            qg = fnum(end, "q_gripper")
            closes.append({"t": fnum(r, "t"), "dx_mm": (cx - gp[0]) * 1e3, "dy_mm": (cy - gp[1]) * 1e3,
                           "dx_tgt_mm": (cx - gt[0]) * 1e3, "dy_tgt_mm": (cy - gt[1]) * 1e3,
                           "push_mm": float(np.hypot(cx - obs0[0], cy - obs0[1]) * 1e3),
                           "gp_z_mm": gp[2] * 1e3, "obs_x": cx, "obs_y": cy, "vis": vis,
                           "state": r["recovery_state"], "q_grip_after": qg,
                           "grasp": 0.08 <= qg <= 0.35})
    # 낙하: 들기 뒤 개방 확인 없이 조가 0.08 rad 미만으로 닫혀 버림(큐브 빠짐)
    drop_t = None
    if s["lift"]:
        lifted = False
        for r in rows:
            g = r["grasped_est"] == "1" and r["hold_close"] != "1" and 0.08 <= fnum(r, "q_gripper") <= 0.35
            if g and fnum(r, "est_z") >= 0.015:
                lifted = True
            if lifted and r["release_open_confirmed"] != "1" and fnum(r, "q_gripper") < 0.08 and s["open_t"] is None:
                drop_t = fnum(r, "t")
                break

    first = closes[0] if closes else None
    obs_in_x = obs0[0] <= OBS_X_MAX
    obs_in_y = abs(obs0[1]) <= OBS_Y_ABS
    if s["success"]:
        cat = "완전 성공"
    elif drop_t is not None:
        cat = "낙하"
    elif s["lift"] and s["open_t"] is None and closes and not closes[0]["grasp"]:
        cat = "첫 빈 닫힘→재파지·시간 초과"
    elif s["lift"] and s["open_t"] is None and first and first["t"] > 10.0:
        cat = "늦은 파지·미개방"
    elif s["lift"] and s["open_t"] is None:
        cat = "미개방"
    elif s["lift"]:
        cat = "개방 후 유지 실패"
    elif not closes:
        cat = "닫힘 없음"
    else:
        cat = "빈 닫힘"
    rec = {
        "file": path.name, "session": sess, "tod": tod, "note": note, "offset_x": off,
        "actual": s["start"], "obs0": obs0, "obs_in_x": obs_in_x, "obs_in_y": obs_in_y,
        "category": cat, "first_close_ok": bool(first and first["grasp"]),
        "n_close": len(closes), "closes": closes, "drop_t": drop_t,
        "lift": s["lift"], "open_t": s["open_t"], "hold_s": s["hold_s"], "in_hand": s.get("in_hand"),
        "margin_mm": s["margin_mm"], "t_end": s["t_end"],
    }
    if s["lift"]:
        # 놓기 구간: 쥔 상태로 목표 25 mm 안, 개방 확인 전. 그립점 z<25 mm 틱에서 추정−FK x 차, 정책 그립 출력
        t_stop = s["open_t"] if s["open_t"] is not None else s["t_end"]
        low = [r for r in rows if r["grasped_est"] == "1" and fnum(r, "t") <= t_stop
               and fnum(r, "t") > (first["t"] if first else 0) + 3.0
               and np.hypot(fnum(r, "est_x") - off - GOAL_XY[0], fnum(r, "est_y") - GOAL_XY[1]) <= 0.025
               and kin.fk(q(r))["grasp_point"][2] < 0.025]
        if low:
            ex = np.array([fnum(r, "est_x") - kin.fk(q(r))["grasp_point"][0] for r in low]) * 1e3
            pa = np.array([fnum(r, "policy_a_grip") for r in low])
            rec["place_low"] = {"n": len(low), "t0": fnum(low[0], "t"), "t1": fnum(low[-1], "t"),
                                "est_minus_gp_x_mm": [float(ex.min()), float(np.median(ex)), float(ex.max())],
                                "pa_min": float(pa.min()), "pa_median": float(np.median(pa)),
                                "est_x_actual_min_max": [min(fnum(r, "est_x") for r in low) - off,
                                                         max(fnum(r, "est_x") for r in low) - off]}
        else:
            rec["place_low"] = None
    if s["lift"] and s["open_t"] is None:
        t_end = s["t_end"]
        tail = [r for r in rows if fnum(r, "t") >= t_end - TAIL_S]
        pa = np.array([fnum(r, "policy_a_grip") for r in tail])
        est = np.array([[fnum(r, "est_x"), fnum(r, "est_y"), fnum(r, "est_z")] for r in tail])
        gz = np.array([kin.fk(q(r))["grasp_point"][2] for r in tail])
        near = [r for r in rows if r["grasped_est"] == "1"
                and np.hypot(fnum(r, "est_x") - off - GOAL_XY[0], fnum(r, "est_y") - GOAL_XY[1]) <= 0.025]
        rec["unopened"] = {
            "tail_s": TAIL_S, "pa_mean": float(pa.mean()), "pa_min": float(pa.min()), "pa_max": float(pa.max()),
            "pa_frac_pos": float((pa > 0).mean()), "latched_any": any(r["release_latched"] == "1" for r in rows),
            "est_end": est[-1].tolist(), "est_end_actual_xy": [est[-1][0] - off, est[-1][1]],
            "est_z_tail_mm": [float(est[:, 2].min() * 1e3), float(est[:, 2].max() * 1e3)],
            "gp_z_tail_mm": [float(gz.min() * 1e3), float(gz.max() * 1e3)],
            "t_first_over_goal": fnum(near[0], "t") if near else None,
            "min_est_z_over_goal_mm": min(fnum(r, "est_z") for r in near) * 1e3 if near else None,
            "pa_series_1s": [round(float(np.mean([fnum(r, "policy_a_grip") for r in tail
                                                  if t_end - TAIL_S + k <= fnum(r, "t") < t_end - TAIL_S + k + 1] or [float("nan")])), 2)
                             for k in range(int(TAIL_S))],
        }
    return rec


def fmt_close(c):
    return (f"{c['t']:.2f}s Δx{c['dx_mm']:+.1f} Δy{c['dy_mm']:+.1f} z{c['gp_z_mm']:.1f} "
            f"[tgt Δx{c['dx_tgt_mm']:+.1f} Δy{c['dy_tgt_mm']:+.1f}] 밀림{c['push_mm']:.0f} "
            f"{'파지' if c['grasp'] else '빈'}({c['q_grip_after']:+.3f}){'' if c['state'] == 'POLICY' else '/' + c['state']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json")
    args = ap.parse_args()
    kin = kin_from_cfg()
    files = sorted(LOG.glob("20261217_*_trial*.csv"))
    recs = [analyze(p, kin) for p in files]

    print("## 회차별 1행")
    print("| # | 파일 | 세션 | 오프셋 | 실제 (x,y,yaw) | 관측 x | 관측 범위 | 결과 | 첫 닫힘 | 닫힘 목록 |")
    print("|--:|---|---|--:|---|--:|:-:|---|---|---|")
    for i, r in enumerate(recs, 1):
        a = r["actual"]
        rng = ("안" if r["obs_in_x"] else "**밖**") + ("" if r["obs_in_y"] else "(y밖)")
        fc = f"{r['closes'][0]['t']:.2f}" if r["closes"] else "-"
        print(f"| {i} | {r['file'][:22]} | {r['session']} | {r['offset_x']*1e3:+.0f} | "
              f"({a[0]:.3f},{a[1]:+.3f},{a[2]:+.0f}°) | {r['obs0'][0]:.4f} | {rng} | {r['category']} | {fc} | "
              f"{'; '.join(fmt_close(c) for c in r['closes'][:3])} |")

    def group(rs, label):
        print(f"\n## 교차표: {label} (n={len(rs)})")
        cats = ["완전 성공", "빈 닫힘", "닫힘 없음", "첫 빈 닫힘→재파지·시간 초과", "늦은 파지·미개방",
                "미개방", "낙하", "개방 후 유지 실패"]
        print("| 관측 범위 | " + " | ".join(cats) + " | 합 |")
        print("|---|" + "--:|" * (len(cats) + 1))
        for key, name in ((True, "안 (x≤0.330)"), (False, "밖 (x>0.330)")):
            sub = [r for r in rs if r["obs_in_x"] == key]
            c = Counter(r["category"] for r in sub)
            print(f"| {name} | " + " | ".join(str(c[k]) for k in cats) + f" | {len(sub)} |")
        c = Counter(r["category"] for r in rs)
        print("| 합 | " + " | ".join(str(c[k]) for k in cats) + f" | {len(rs)} |")

    eff = [r for r in recs if r["note"] != "tilt"]
    group(recs, "전체 42회")
    group(eff, "카메라 기울어짐 3회 제외")
    group([r for r in eff if r["offset_x"] == 0.008], "+8 mm 회차만")
    for tod in ("오후", "저녁"):
        group([r for r in eff if r["tod"] == tod], f"{tod} (기울어짐 제외)")

    print("\n## 닫힘 이벤트 Δ 분포 (기울어짐 제외, 오프셋 포함 관측 큐브 − FK 그립점)")
    allc = [(r, c, k) for r in eff for k, c in enumerate(r["closes"])]
    for lab, pred in (("파지 성공 닫힘", lambda r, c, k: c["grasp"]),
                      ("빈 닫힘 · 관측 범위 안", lambda r, c, k: not c["grasp"] and r["obs_in_x"]),
                      ("빈 닫힘 · 관측 범위 밖", lambda r, c, k: not c["grasp"] and not r["obs_in_x"]),
                      ("첫 닫힘이 빈 · 범위 안", lambda r, c, k: k == 0 and not c["grasp"] and r["obs_in_x"])):
        sel = [c for r, c, k in allc if pred(r, c, k)]
        if not sel:
            continue
        dx = np.array([c["dx_mm"] for c in sel]); dy = np.array([c["dy_mm"] for c in sel])
        z = np.array([c["gp_z_mm"] for c in sel]); t = np.array([c["t"] for c in sel])
        dyt = np.array([c["dy_tgt_mm"] for c in sel]); dxt = np.array([c["dx_tgt_mm"] for c in sel])
        pu = np.array([c["push_mm"] for c in sel])
        print(f"    목표관절 FK 기준 Δx 중앙 {np.median(dxt):+.1f}, Δy 중앙 {np.median(dyt):+.1f} | 시작→닫힘 큐브 이동 중앙 {np.median(pu):.1f} mm [{pu.min():.0f},{pu.max():.0f}]")
        print(f"- {lab} n={len(sel)}: Δx [{dx.min():+.1f}, {dx.max():+.1f}] 중앙 {np.median(dx):+.1f} | "
              f"Δy [{dy.min():+.1f}, {dy.max():+.1f}] 중앙 {np.median(dy):+.1f}, Δy>0 {int((dy > 0).sum())}/{len(sel)} | "
              f"z [{z.min():.1f}, {z.max():.1f}] | t [{t.min():.1f}, {t.max():.1f}]")
        inside = int(sum((-2 <= c["dx_mm"] <= 22) and abs(c["dy_mm"]) <= 9 for c in sel))
        print(f"    성공 창(Δx −2~+22, |Δy|≤9) 안: {inside}/{len(sel)}")

    print("\n## 첫 닫힘 기준 (기울어짐 제외)")
    for tod in ("오후", "저녁"):
        for key in (True, False):
            sub = [r for r in eff if r["tod"] == tod and r["obs_in_x"] == key and r["closes"]]
            ok = sum(r["first_close_ok"] for r in sub)
            ts = [r["closes"][0]["t"] for r in sub]
            print(f"- {tod} 관측 {'안' if key else '밖'}: 첫 닫힘 파지 {ok}/{len(sub)}"
                  + (f", 첫 닫힘 t 중앙 {np.median(ts):.1f} s [{min(ts):.1f}, {max(ts):.1f}]" if ts else ""))

    print("\n## 관측 범위 안 첫 닫힘: 실제 y 구간별 파지 (기울어짐 제외)")
    for lab, pred in (("|y|<0.030", lambda y: abs(y) < 0.030), ("0.030≤|y|<0.045", lambda y: 0.030 <= abs(y) < 0.045),
                      ("|y|≥0.045", lambda y: abs(y) >= 0.045), ("y<0", lambda y: y < 0), ("y≥0", lambda y: y >= 0)):
        for tod in ("오후", "저녁"):
            sub = [r for r in eff if r["tod"] == tod and r["obs_in_x"] and r["closes"] and pred(r["actual"][1])]
            if sub:
                print(f"- {lab} {tod}: 첫 닫힘 파지 {sum(r['first_close_ok'] for r in sub)}/{len(sub)}, "
                      f"완전 성공 {sum(r['category'] == '완전 성공' for r in sub)}/{len(sub)}")
    print("\n## 실패 분해 (기울어짐 제외)")
    fails = [r for r in eff if r["category"] != "완전 성공"]
    out = [r for r in fails if not r["obs_in_x"]]
    edge = [r for r in fails if r["obs_in_x"] and r["obs0"][0] >= 0.320]
    print(f"- 실패 {len(fails)}건 중 관측 범위 밖 {len(out)}건({len(out)/len(fails)*100:.0f}%), "
          f"범위 안 경계대(관측 x 0.320~0.330) {len(edge)}건 → 느슨한 상한 {(len(out)+len(edge))/len(fails)*100:.0f}%")
    f8 = [r for r in fails if r["offset_x"] == 0.008]
    print(f"- +8 mm 실패 {len(f8)}건 중 관측 범위 밖 {sum(not r['obs_in_x'] for r in f8)}건")
    print("- 범위 안 실패 유형: " + str(dict(Counter(r["category"] for r in fails if r["obs_in_x"]))))
    print("- 범위 밖 실패 유형: " + str(dict(Counter(r["category"] for r in out))))

    print("\n## 미개방 회차")
    for r in recs:
        u = r.get("unopened")
        if not u:
            continue
        a = r["actual"]
        print(f"- {r['file']} ({r['session']}, 실제 ({a[0]:.3f},{a[1]:+.3f},{a[2]:+.0f}°), 관측 x {r['obs0'][0]:.4f}): "
              f"끝 {u['tail_s']:.0f}s 정책 그립 평균 {u['pa_mean']:+.2f} [{u['pa_min']:+.2f},{u['pa_max']:+.2f}] "
              f"양수 {u['pa_frac_pos']*100:.0f}%, 1s 평균 {u['pa_series_1s']}, 래치 {'有' if u['latched_any'] else '無'}, "
              f"끝 추정 실제XY ({u['est_end_actual_xy'][0]:.4f},{u['est_end_actual_xy'][1]:+.4f}) z {u['est_end'][2]*1e3:.1f} mm, "
              f"끝 {u['tail_s']:.0f}s 추정 z {u['est_z_tail_mm'][0]:.1f}~{u['est_z_tail_mm'][1]:.1f}, 그립점 z {u['gp_z_tail_mm'][0]:.1f}~{u['gp_z_tail_mm'][1]:.1f}, "
              f"목표 25 mm 안 첫 t {u['t_first_over_goal']}, 그때 이후 최저 추정 z {u['min_est_z_over_goal_mm']}")

    print("\n## 놓기 구간 (쥔 채 목표 25 mm 안·그립점 z<25 mm, 개방 전)")
    for r in recs:
        if not r["lift"]:
            continue
        p = r.get("place_low")
        if not p:
            print(f"- {r['file']} {r['category']}: 해당 틱 없음(목표 위로 내려오지 않음)")
            continue
        print(f"- {r['file']} {r['category']}: t {p['t0']:.1f}~{p['t1']:.1f} ({p['n']}틱), 추정−FK x "
              f"[{p['est_minus_gp_x_mm'][0]:+.1f}, 중앙 {p['est_minus_gp_x_mm'][1]:+.1f}, {p['est_minus_gp_x_mm'][2]:+.1f}] mm, "
              f"추정 실제 x {p['est_x_actual_min_max'][0]:.4f}~{p['est_x_actual_min_max'][1]:.4f}, "
              f"정책 그립 최소 {p['pa_min']:+.2f} 중앙 {p['pa_median']:+.2f}")

    if args.json:
        Path(args.json).write_text(json.dumps(recs, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
