# real/lab — 실물 카메라 프레임 수집 및 12/11 서보·지연 측정 도구

실물 YOLO 미세조정 프레임 수집(`capture_frames.py`)과 12/11 서보 동특성·경로 지연 측정(`servo_fit.yaml` 산출 완료)용 보조 스크립트 모음이다. 현행 운영·YOLO 점검 절차는 [docs/37_최종실습_인수인계_1214.md](../../../docs/37_최종실습_인수인계_1214.md)를 따른다.

| 파일 | 역할 | 비고 |
|---|---|---|
| `capture_frames.py` | `/top_cam`·`/real/joint_states` 실물 프레임 수집 (`docs/37` Step 2) | 오검출(FP) 대응 시 YOLO 재학습 데이터 수집용 |
| `arm_io_variants.py` | `joints.yaml` 변형 사본 생성·검증 (`base`, `a30`, `a0`, `s1500`, `hz100`) | 실물 배포 기본값은 `jetson_ws/.../joints.yaml` (`50 Hz, 550, 12`) 유지 |
| `t1_measure.py` | 계단 응답 측정 순서 안내(`plan`) 및 실행(`run`) | `tools.servo_step_test` 호출 래퍼 |
| `path_latency.py` | PC 발행 ↔ Jetson 수신 ↔ 측정 경로 지연 기록·분석 | `record` / `probe` / `offset` / `analyze` / `fake-arm` |
| `d5_analyze.py` | 계단 CSV 변형별 τ·지연 D·띠 비교 표 출력 | `tools.servo_identify`·`tools.servo_step_test` 재사용 |

## 자체 시험 (오프라인)

```bash
python3 real/lab/arm_io_variants.py --selftest        # arm_io_variants selftest OK
python3 -m tools.servo_step_test --selftest           # SELFTEST PASS ...
python3 real/lab/t1_measure.py run D5-a30 --dry-run   # 명령·기대 로그·사본 경로만 출력
python3 real/lab/path_latency.py --selftest           # path_latency selftest OK
```
