# W13 τ 완화 시뮬(T3) + 실물 A/B 후보 단계 도달 평가(T4a) (2026-12-09)

다음 실습의 정책·Jetson 설정 후보를 러너 경로 시뮬(`reports/jitter_fix/eval_faults.py`, RecoveryWrapper, Jetson 100 Hz 틱,
10 seeds)로 비교했다. 채점(docs/27 §1.4: 완성도 5 + 안정성 3 + 관측·제어 2, 부분 점수)에 맞춰 성공 횟수와 함께
**단계 도달 분포**(파지 → 들어올림 → 내려놓음 → 해제 → 성공, + 끝 시점 밑면 4꼭짓점이 목표 안)를 본다.

## 1. 구현 (기본 경로 비트 동일)
- `tools/sim_faults.py` `JetsonModel.vel_scale` (spec 키 `vel_scale`, 기본 1.0): Jetson **틱 램프 최고 속도**에만
  곱한다(팔 관절 0..4, 그리퍼 제외; `tick_sync=time_interp` 구간 속도도 같이). 서보 자체 한계(`servo=ramp` 의
  원래 램프 속도, `servo=write_speed` 의 write_speed)는 그대로 둔다.
- `eval_faults.py --jetson ...,vs=<배율>` → `vel_scale`. 에피소드 행에 `max_stage`, `final_margin_mm` 추가,
  요약에 `stage_reach` {grasped, lifted, placed, released, success, in_goal_end}. `--runs run:which@p1,p2` 로
  정책별 preset 덮어쓰기(한 번의 실행에 p90 `none` 만 추가하려고).
- 비트 동일 확인: `--jetson tick,hz=100` (및 `vs=1.0`) 로 `A_front_v2_r1cmd:best` ideal·real_fit, preset none 과
  `raw+chc+freeze` 4 칸 모두 `reports/band_comp/summary_regress.yaml` 과 **모든 키 일치**(stage_reach 제외)
  → `summary_regress.yaml` (예: none ideal 10/10, te 3.3277; none real_fit 1/10, te 24.9995; raw+chc+freeze real_fit 0/10, te 24.1166).

### 램프 속도의 단일 소유자 (코드 확인)
- **실물**: Jetson `arm_io.py:74` `self._ramp_vel, self._ramp_mode, ... = ramp_limits(self._config)` →
  `hardware_interface.ramp_limits` = `joints.yaml max_vel_rad_s` (+ `ramp_mode`). PC 러너는 램프를 하지 않는다.
  → 실물에서 vs 를 바꾸려면 `joints.yaml max_vel_rad_s` 만 바꾸면 된다(정책 run_config 불변).
- **시뮬**: `JetsonModel` 램프는 정책 run_config `robot.max_joint_vel_rad_s` / `control.joint_rate_limit` 을 쓴다.
  현재 두 파일 값이 같아서(0.35/0.35/0.35/0.45/0.55/0.6) 일치할 뿐, **같은 상수가 두 곳에 있다**(결합도 D/C).
- 불일치 발견: run_config `joint_rate_limit: uniform`(v1_r1·v2·v2b) ↔ `joints.yaml ramp_mode: per_joint`.
  시뮬은 uniform 으로 평가되지만 실물 Jetson 은 per_joint 로 램프한다. (joints.yaml 은 이 워커 소유가 아니라 수정하지 않음.)
- 또 `real/policy_runner.py:258` `step_lim_arm` 이 run_config vmax 로 trim 기대 진행(`q_exp_prev`)을 계산한다.
  실물에서 joints.yaml 만 줄이면 trim(preset none 에서 켜짐)의 기대치가 어긋난다. 시뮬도 같은 러너 코드를 써서
  이 어긋남까지 재현된다.

## 2. 평가 설정
- 정책: `A_front_v1_r1:best`, `A_front_v2_r1cmd:best`, `A_front_v2b_view:best`, `A_sym_horiz_p90:final`
  (= `real.yaml runner.run/which`, 현재 기본). preset `raw+chc+freeze`(trim 끔), p90 은 `none`(real.yaml 그대로)도.
- Jetson: `tick,hz=100` / `vs=0.5` / `vs=0.7` / `band` = `band,band=real_fit,ff=real_fit:tau,rev=0.005,hz=100,servo=write_speed` / `band vs0.7`.
- 실행: `bash reports/w13_sim/run_w13.sh realfit real_fit real_fit_pan0 real_fit_pan_hi` (750 회, 4 workers, 36 분),
  `bash reports/w13_sim/run_w13.sh ideal_occ ideal occ_real` (500 회, 12 분). 30 분 기준을 넘어 우선순위대로 둘로 나눠 돌렸고, 줄인 칸은 없다.
- 표 생성: `python reports/w13_sim/make_tables.py summary_realfit.yaml summary_ideal_occ.yaml` → `tables.md` (전체 단계·종료 원인 표).

## 3. 결과 — 성공 n/10
| 정책 | Jetson | ideal | occ_real | real_fit | pan0 | pan_hi | real_fit 3종 합 |
|---|---|---|---|---|---|---|---|
| v1_r1 | tick | 10 | 10 | 0 | 0 | 0 | 0/30 |
| v1_r1 | tick vs0.5 | **0** | **0** | 0 | 0 | 0 | 0/30 |
| v1_r1 | tick vs0.7 | 10 | 10 | 0 | 0 | 0 | 0/30 |
| v1_r1 | band / band vs0.7 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0/30 |
| v2_r1cmd | tick | 9 | 9 | 0 | 0 | 0 | 0/30 |
| v2_r1cmd | tick vs0.5 | 7 | 5 | 0 | 0 | 0 | 0/30 |
| v2_r1cmd | tick vs0.7 | 10 | 9 | 0 | 1 | 0 | 1/30 |
| v2_r1cmd | band | **0** | **0** | 6 | 3 | 0 | 9/30 |
| v2_r1cmd | band vs0.7 | **0** | **0** | 6 | 3 | 2 | 11/30 |
| v2b_view | tick | 9 | 8 | 0 | 1 | 1 | 2/30 |
| v2b_view | tick vs0.5 | 6 | 5 | 0 | 0 | 0 | 0/30 |
| v2b_view | tick vs0.7 | 9 | 8 | 0 | 1 | 0 | 1/30 |
| v2b_view | band | **0** | **0** | 2 | 4 | 2 | 8/30 |
| v2b_view | band vs0.7 | **0** | **0** | **7** | 4 | 2 | **13/30** |
| p90 raw | tick / vs0.5 / vs0.7 | 9 / 9 / 8 | 6 / 8 / 9 | 0 | 0 | 0 | 0/30 |
| p90 raw | band / band vs0.7 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0/30 |
| p90 none | tick | **10** | **9** | 3 | 1 | 0 | 4/30 |
| p90 none | tick vs0.5 | 1 | 3 | 0 | 0 | 0 | 0/30 |
| p90 none | tick vs0.7 | 4 | 3 | 1 | 1 | 1 | 3/30 |
| p90 none | band | 1 | 0 | 3 | 1 | 1 | 5/30 |
| p90 none | band vs0.7 | 0 | 0 | 2 | 2 | 0 | 4/30 |

## 4. 단계 도달 분포 (파지/들어올림/내려놓음/해제/성공 | 끝 목표 안), te = Jetson 추종 오차 평균 [mrad]
주요 후보만. 전체는 `tables.md`.

| 정책 · Jetson | ideal | occ_real | real_fit | real_fit_pan0 | real_fit_pan_hi |
|---|---|---|---|---|---|
| v2b_view band vs0.7 | 4/0/0/0/0 \| 0, te 23.0 | 3/0/0/0/0 \| 0 | **10/10/7/7/7 \| 7**, te 8.0 | 10/7/6/6/4 \| 4 | 10/10/2/2/2 \| 2 |
| v2b_view band | 4/2/0/0/0 \| 0, te 25.7 | 7/1/0/0/0 \| 1 | 10/10/3/3/2 \| 3, te 10.7 | 10/10/5/5/4 \| 4 | 10/10/2/2/2 \| 3 |
| v2_r1cmd band vs0.7 | 4/0/0/0/0 \| 0, te 22.6 | 4/1/0/0/0 \| 0 | 10/9/7/6/6 \| 6, te 8.2 | 9/8/5/4/3 \| 3 | 10/10/2/2/2 \| 2 |
| v2_r1cmd band | 5/2/0/0/0 \| 0, te 26.1 | 3/2/0/0/0 \| 1 | 10/10/7/7/6 \| 6, te 11.1 | 10/9/5/4/3 \| 4 | 10/10/0/0/0 \| 0 |
| p90 none tick | **10/10/10/10/10 \| 10**, te 3.9 | 10/10/10/10/9 \| 10 | 10/10/9/9/3 \| 6, te 29.3 | 10/10/9/9/1 \| 3 | 10/10/10/10/0 \| 3 |
| p90 none band | 8/8/2/1/1 \| 1, te 25.2 | 8/8/1/1/0 \| 3 | 10/10/10/10/3 \| 4, te 16.5 | 10/10/10/10/1 \| 4 | 10/10/10/10/1 \| 3 |
| v2b_view tick | 10/10/9/9/9 \| 10, te 3.2 | 10/10/10/10/8 \| 8 | 9/5/3/0/0 \| 0, te 24.4 | 10/4/4/1/1 \| 2 | 8/5/3/1/1 \| 4 |
| v1_r1 tick | 10/10/10/10/10 \| 10, te 3.4 | 10/10/10/10/10 \| 10 | 0/0/0/0/0 \| 0, te 10.8 | 0/0/0/0/0 \| 0 | 0/0/0/0/0 \| 0 |

(주의: `outside_goal` 로 끝난 회차는 해제 단계가 기록되기 전에 끝날 수 있어서 "해제" 칸이 실제 놓기 시도보다 작을 수 있다.)

## 5. 해석
1. **T3: 램프만 느리게 하면(vs) τ 피해가 줄지 않는다. 가설 기각.** real_fit 3종에서 tick vs0.5/0.7 은 어떤 정책도
   개선하지 못했고(최대 1/10), 오히려 **이상 서보에서도 무너진다**: v1_r1 ideal 10 → 0 (vs0.5), p90 none 10 → 1 (vs0.5) / 4 (vs0.7).
   te 는 vs 비례로 줄지만(24 → 16 mrad) 정책이 학습한 속도 분포 밖으로 나가 파지·운반 타이밍이 틀어진다
   (front: grasp_fail 증가, p90 none: timeout_carrying·dropped). "속도 × τ" 를 낮추려고 속도를 바꾸면 그 속도 자체가 새 sim-real 차이가 된다.
   → **실물 joints.yaml `max_vel_rad_s` 를 단독으로 낮추지 말 것.** τ 는 W12 결론대로 서보 측(가속도 레지스터, write_speed)에서 물리적으로 줄여야 한다.
2. **band + vs0.7 은 band 단독보다 낫다** (v2b_view real_fit 2 → 7, 3종 합 8 → 13; r1cmd 9 → 11; te 10.7 → 8.0).
   단 이것은 band 의 τ 앞먹임·write_speed 포화와 맞물린 효과이고, band 없이 vs0.7 만으로는 효과 없음(1.).
3. **W12 위험 재확인: ideal·occ_real 에서 band 를 켜면 모든 후보가 무너진다** (front 3종·p90 raw 0/10, p90 none 0~1/10;
   파지 단계부터 실패, te 3 → 23~35 mrad). 실물에 띠가 없거나 작으면 band 는 치명적이다. 또한 band=real_fit 은 미측정
   pan·wrist_flex 를 프리셋 추정값으로 보상하는 것이므로(W12: 측정 관절만 보상 = 0/10) pan·wrist_flex 실측이 전제다.
4. **p90 none(현재 real.yaml 기본) + tick 은 두 세계 모두에서 단계가 깊다.** ideal 10/10, occ_real 9/10 이고 real_fit 3종에서도
   파지 30/30, 내려놓음 28/30 까지 간다. 실패는 놓기 정밀도(`outside_goal` 14, dropped 8 / 30)다. 부분 점수 기준으로는 가장 안정적인
   후보이고, band 의존이 없다. 반면 p90 raw(trim·recovery 등 끔)는 real_fit 에서 파지조차 못 한다(0~7/10 파지, 0 성공) →
   p90 은 러너 보정(trim) 묶음에 기대어 동작한다.
5. v1_r1 은 band 없이 real_fit 파지 0/30, band 를 켜도 성공 0/30 → 후보에서 뺀다. pan_hi(미측정 관절 띠 큼)에서는
   모든 후보가 2/10 이하 → pan·wrist_flex 실측이 순위를 바꿀 수 있는 최대 불확실성이다.

## 6. 후보 순위 (실습 A/B)
| 순위 | 정책 · preset | Jetson 설정 (joints.yaml) | 근거 | 전제 |
|---|---|---|---|---|
| **1 (띠 확인 시)** | `A_front_v2b_view:best` @ `raw+chc+freeze` | `deadband_comp.mode: band`, 띠 = 새 servo_fit(pan·wrist_flex 포함), τ 앞먹임(지연 제외), `rev_eps_rad 0.005`, `control_hz 100`, **`max_vel_rad_s` × 0.7** | real_fit 7/10(관문 7 도달), 3종 합 13/30 최고, real_fit 단계 10/10/7/7/7 | 실습 D1·D2 에서 띠 실측(특히 pan·wrist_flex) 확인. **띠가 없으면 0/10** (ideal·occ_real 0). joints.yaml ramp_mode 를 run_config(uniform)와 맞출 것 |
| **2 (기본·안전)** | `A_sym_horiz_p90:final` @ `none` (현재 real.yaml) | 현재 joints.yaml 그대로 (`tick`, band off, vs 1.0), `control_hz 100` | ideal 10/10, occ_real 9/10, real_fit 3종에서도 내려놓음 28/30 (부분 점수 최대). band 의존 없음 | real_fit 성공 4/30: 놓기 정밀도(outside_goal) 개선이 다음 과제 |
- 차순위: `A_front_v2_r1cmd:best` band vs0.7 (11/30, real_fit 6/10) — 1위와 같은 전제, 1위보다 근소하게 낮다.
- 판정 규칙: 실습에서 새 servo_fit 을 얻으면 같은 스크립트를 `SERVO_FIT_PATH` 로 다시 돌려(아래), 띠가 W12 수준이면 1위,
  띠가 작거나 τ 만 남으면 2위.

## 7. 재현
```bash
cd termproject && export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=glfw
bash reports/w13_sim/run_w13.sh realfit real_fit real_fit_pan0 real_fit_pan_hi
bash reports/w13_sim/run_w13.sh ideal_occ ideal occ_real
~/termproject/.venv/bin/python reports/w13_sim/make_tables.py reports/w13_sim/summary_realfit.yaml reports/w13_sim/summary_ideal_occ.yaml
# 비트 동일 확인
~/termproject/.venv/bin/python reports/jitter_fix/eval_faults.py --runs A_front_v2_r1cmd:best --presets none raw+chc+freeze \
  --suites ideal real_fit --jetson tick,hz=100 tick,hz=100,vs=1.0 --workers 4 --out reports/w13_sim --tag regress
```

## 8. 파일
- `summary_realfit.yaml`, `summary_ideal_occ.yaml`, `summary_regress.yaml` (+ `episodes_*.csv`, `log_*.txt`), `tables.md`
- `run_w13.sh`, `make_tables.py`
