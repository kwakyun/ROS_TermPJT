# W12 Jetson 띠 역보상(band) + 동역학 성분 분리 (2026-12-09)

G_C 미달(v2·v2b 러너 real_fit 0~1/10) 이후, 재학습 대신 **Jetson 하드웨어 계층(단일 소유자)** 에서
실물형 서보를 명목처럼 보이게 만들 수 있는지 시뮬로 검증했다. 모든 수치는 `eval_faults.py` 러너 경로,
Jetson 100 Hz, 10 seeds, preset `raw+chc+freeze` (trim 끔 = 단일 소유).

## 구현 (기본 off, 기존 경로 비트 동일 확인: regress 태그 = contract_fix 수치와 일치)
- `hardware_interface.py` `deadband_comp.mode: band` — 비대칭 play 띠 역함수
  (+ 이동 `cmd − lo`, − 이동 `cmd − hi`, 방향 = 극값 히스테리시스 `rev_eps_rad`), 선택적 속도 앞먹임 `lead_s`.
  기존 inverse/adaptive 등은 대칭 db 라 lift 띠 중심 오프셋(+0.0425 rad)을 지울 수 없었다.
- `tools/sim_faults.py` `measured_band / measured_lead`: 띠·τ 는 `servo_fit.yaml` 에서만 읽는다(복사 없음).
  `band=servo_fit` = 측정 관절만, `band=real_fit` = 미측정 pan·wrist_flex 도 프리셋 추정값(감도 실험 전용).
- `eval_faults.py --jetson band,band=<src>,ff=<src>[:tau],ffs=<배율>,rev=..,servo=write_speed`
- 시험: `tests/test_arm_io.py::test_deadband_comp_band_inverse_and_lead`

## 결과
### 1. 띠(불감대) 성분은 band 로 해결된다 (`real_fit_db` = 띠만, 동역학 없음)
| 정책 | 보상 없음 | band(servo_fit) | band(real_fit) |
|---|---|---|---|
| r1 (measured 기준) | 0/10 | 1/10 | **8/10** |
| r1cmd (commanded) | — | **9/10** | 9/10 |
| v2b best | — | **8/10** | 6/10 |
- r1 은 미측정 관절(pan·wrist_flex ±5.6 mrad) 띠까지 보상해야 산다: measured 기준 증분이 작은 행동을 띠 안에 재고정.
- 위험: **이상 서보(ideal)에 band 를 켜면 r1 10/10 → 0/10.** 실물에 띠가 없거나 작으면 과주행. 실측 띠가 전제.

### 2. 동역학 성분 분리 (`dyn_ablation.py`, 보상 없음) — 지배 결함은 1차 응답 τ
| 변형 (띠 0 기준) | r1cmd | v2b | r1 |
|---|---|---|---|
| 지연 50 ms 만 | 9/10 | 8/10 | 10/10 |
| τ 만 (lift 0.16, elbow 0.12, 미측정 0.14 s) | 0/10 | 3/10 | 0/10 |
| τ × 0.5 | 8/10 | 6/10 | 0/10 |
- 원본 표: `dyn_ablation_tick.txt`. 기전: 20 Hz 정책 루프 + τ 위상 지연 → 운반 중 y 정렬이 늦고 x 가 목표(0.39)를 지나
  tcp_high 0.44 까지 과주행(`diag/`, timeout_carrying). v2·v2b 재학습이 못 넘은 것도 이 성분.

### 3. 띠 + τ 동시 보상 (`real_fit` 전체)
| Jetson | r1cmd | v2b | r1 |
|---|---|---|---|
| 보상 없음 (servo=write_speed) | 1/10 | 1/10 | 0/10 |
| band(real_fit) + τ 앞먹임, servo=write_speed | **6/10** | 2/10 | 0/10 |
| band(servo_fit) + τ 앞먹임 (측정 관절만) | 0/10 | 0/10 | 0/10 |
- 지연까지 앞먹임(ff=<src>)하면 오히려 악화. servo=ramp(서보 속도 = 램프 속도) 에서는 앞먹임이 잘려 효과 작음(최대 4/10).
- 최선도 관문 7/10 미달이며, 보상 모델 = 시뮬 서보 모델(완전 지식) + 미측정 관절 추정값에 기댄다.

## 결론
1. 띠는 하드웨어 계층 역보상으로 풀린다. 그러나 **pan·wrist_flex 실측 없이는 쓸 수 없다**(측정 관절만 보상 = 0/10).
2. 남은 지배 결함은 τ 이고, 앞먹임으로는 부분 회복(최대 6/10)뿐이다. τ 는 12/07(write_speed 3000, 가속도 30)
   측정값이며 현재 Jetson 설정(550, 12)에서 다시 재야 한다. τ 를 **물리적으로 줄이는 것**(가속도 레지스터·속도 설정)이
   앞먹임·재학습보다 근본이다.
3. 따라서 실습 D1·D2 를 **현재 설정 + 가속도 변형**으로 먼저 하고, 새 servo_fit 으로 위 표를 다시 돌려 판정한다.
