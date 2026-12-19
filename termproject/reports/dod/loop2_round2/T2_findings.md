# Loop 2 Round 2 — T2 리프트 후 실패 전수 분류 (2026-12-16, 읽기 전용)

원본: 저장소 밖 `ROS_TermPJT_artifacts/s3/t2/` (`t1_cube.py` 재사용, 분류 `t2_classify.py`). `use_recovery=True`.
분류 기준(개방 지령 시작 틱 / 접촉 상실 틱): `OPEN_AIR` = 개방 지령 시 바닥 미접촉·안착 높이 +1.5 mm 초과 → 메커니즘 (a). `SLIP` = 닫힘 지령 유지 중 양손가락 접촉 상실 → (b)/(c). T1 5시드로 분류기 재현 확인.

## 1. 기준선 2295861 (실패 49 + Trial 4 실패 8)
- `grasp_fail`(리프트 없음) 31건 + Trial 4 실패 7건은 (a)와 무관.
- 리프트 후 실패 17건: **OPEN_AIR 2** (`day1_planA s4`, `day1_planA_par s1`, 파지 z `+2.8..+3.5 mm`), **SLIP 12** (`jetson_off(_par) s2·s5`, `jetson_ti s5·s8`, `jetson_ti_par s8`, `day1_planA(_par) s2`, `day1_planA_par s8`, `sag_n045 s5`, Trial 4 s3), 정상 착지 후 목표 밖 1 (`day1_planA s8`), 타임아웃 2.
- Jetson 조건 SLIP은 파지 xy 오프셋이 작아도(`|x| ≤ 5 mm`) 운반 중 큐브가 조 아래로 `−19..−37 mm` 미끄러진다. 가장자리·대각 파지만의 문제가 아니다.

## 2. r2b (실패 42 + Trial 4 실패 4)
- **OPEN_AIR 4** (`day1_planA(_par) s7`, Trial 4 s5·s6), SLIP 8 (Jetson 6 포함, `day1_planA_par s3`, `sag_n015 s0`), 타임아웃 4, 목표 밖 1.

## 3. 판정 (D0 ② 가치)
- (a)만 고친 상한: 기준선 `81 → 83`, Trial 4 첫 lift `0` 그대로 → `--min-trial4-lift 1` 불통과. r2b 결합 시 `88 → 90`, T4 `6 → 8`이나 회귀 3건(`day1_planA_par s3` (b), `jetson_off(_par) s8` (c))이 남아 strict-no-regression 불통과.
- 리프트 후 실패의 지배 원인은 (a)가 아니라 **운반 중 SLIP**(기준선 12/17, r2b 8/17). (a) 단독 구조 후보는 게이트 통과 경로가 없다.
