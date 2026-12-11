# 12/11 후속 실습: 독립 영상·온라인 탐지·WSL 시계

## 현재 상태
- Jetson arm_io와 top_camera_publisher는 기존 프로세스를 유지했다. 재시작·토크 서비스 호출 없음.
- PC cube_detector는 cube_obb.pt, conf=0.5로 실행 중.
- p90 정책 A_sym_horiz_p90/final 러너를 로드해 대기 중. ready/start/stop 서비스 호출 없음. 8초 구독 중 목표 메시지 수신 없음.
- 최종 실측: /top_cam 19.990 Hz, /real/joint_states 19.997 Hz, /cube_obs 19.933 Hz.
- 실제 팔 이동·정책 회차·커밋 없음. 손으로 큐브를 배치·가리는 동작만 사용자와 수행.
- 현재 큐브 관측 약 (0.4032,0.0026) m. 이는 가림 시험 위치이며 p90 시작 배치(0.300,0.000)로 다시 놓아야 한다.

## 독립 시험
새 세션들은 학습에 사용하지 않았다. 원본 영상·index·labels·labels_human은 logs/yolo/real/20261211 아래에 보존(비추적).

| 세션 | 라벨 | 미세조정 G5 | 합성 G5 |
|---|---|---:|---:|
| independent_empty_01 | 음성76 | 0 | 76 |
| independent_hand_occl_01 | 양성126, 완전가림6, 제외22 | 0 | 6 |

- 공식 집계 총208장: 미세조정 오검출·10 mm 초과 오류0 vs 합성82.
- 가림 세션 양성126장 모두 두 모델이 검출. 위치 오차 중앙값/p95: 미세조정0.74/0.88 mm, 합성0.21/0.29 mm.
- 별도 진단한 전환22장: 미세조정 검출1, 10 mm 초과0. 합성 검출19, 10 mm 초과18. 이22장은 공식 G5 집계에 넣지 않았다.
- 가림 시험의 GT는 첫 노출 프레임 HSV 박스를 시각 검토해 고정 큐브에 공용 적용: (270,339),(286,339),(286,365),(270,365). 고정 배치에서의 상대 위치 평가이며 호모그래피 절대 정확도·모든 팔 자세의 가림 내성을 뜻하지 않는다.
- 완전가림6장: #36~41. 제외22장: #10~18,#32~35,#54~62. 손가락 틈으로 큐브가 조금 보이는 프레임은 음성으로 단정하지 않았다.
- 온라인 저장 index에서 무큐브76장 obs_valid=1은0장.
- 시계 복원 후 평가를 재실행했다. 미세조정 detect 전체 지연 p95: 음성16.9 ms, 가림20.5 ms. 합성19.3/18.4 ms. 온라인 탐지 로그에서도 시계 안정화 후 p95 13~18 ms 수준을 관찰했다.
- 세션별 결과 YAML 4개, hand_occl_predictions.csv, online_readiness.txt를 reports/yolo에 저장했다. 파일 접두어 real_20261211_.

## 시계 문제: 재시작만으로는 해결되지 않음
- 처음 Windows 대비 WSL monotonic 진행 비율0.91648. WSL 재시작 직후0.100% 이내로 잠시 정상화됐으나 재발.
- ACPI PM·Hyper-V MSR 대안을 임시 점검했으며, MSR에서도0.91656으로 느림. 최종 clocksource는 원래 tsc로 복귀했다.
- libc adjtimex 읽기 결과 tick=9167(정상10000), freq=-33.33 ppm. 약8.33% 지연과 크기가 일치한다. clocksource 교체로 해결되지 않는 조정 시계 문제다.
- Ubuntu systemd-timesyncd를 이번 실행에서만 중지하고 tick=10000·freq=0으로 복원. 직후 잠시9289 등으로 변동했으나 이후10000과 약-0.37 ppm으로 안정화됐다.
- 안정화 후45초 Windows 대조: monotonic 비율1.00008014, wall 비율1.00008016. 오차 약0.008%.
- 서비스는 disable/mask하지 않았다. 재부팅 뒤 재발할 수 있으므로 다음 실습은 반드시 시계 속도·tick을 재검증한다.
- WSL의 기본 호스트 동기화와 별도 NTP의 충돌 가능성은 [Ubuntu 공식 설명](https://ubuntu.com/wsl/docs/stable/explanation/time-sync/)과 [Microsoft WSL 이슈12583](https://github.com/microsoft/WSL/issues/12583)도 참고했다. 이번 측정은 중복 동기화 중지·tick 복원 후 개선을 보여 주지만, 각 구성요소의 기여를 독립적으로 분리한 실험은 아니다.
- 촬영 당시 PC 시간축에는 오류가 있었으므로 recv_wall/js_age_s·PC 경과시간은 정밀 지연 분석에 쓰지 않는다. 이미지 내용·발행자 img_stamp 기반 수집·오프라인 위치 평가는 별개다.

## 회귀 검사
직접 실행해10개 명령 모두 종료코드0.
- tests/test_arm_io.py, test_adapter.py, test_recovery.py, test_detector.py, test_estimator.py, test_success_rules.py.
- tools/calibrate_fk_offset.py, lab_occlusion_map.py, servo_step_test.py, gripper_timing.py 각각 --selftest.
- 러너 정책 로드 성공. learning_rate/lr_schedule 역직렬화 경고가 출력됐으며 정책 추론·실물 동작 검증은 아직 수행하지 않았다.

## 다음 관문
현재 시각·온라인 탐지·독립 오검출 검사를 통과했다. 현 모델/conf·50 Hz·band off 유지. 먼저 사용자에게 실제 팔 이동 허용과 주변 정리를 확인한 뒤 p90 ready 자세만 점검한다. 그다음 큐브를 (0.300,0.000), yaw0으로 배치하고 회차별 CSV·영상을 기록한다. 앞서 내려진 팔을 움직이지 말라는 제한은 명시적 허용 전까지 유지한다.

## 후속: 사용자 허용 후 p90 ready 이동 완료

사용자가 팔 주변을 비웠으며 ready 이동만 허용했다. 관절 신선도·단일 발행자·기존 목표 메시지 없음·monotonic/RAW 속도 비율1.0000007을 확인하고 /pickplace/ready 1회 호출. 응답 성공, 목표18개 발행, 10초 뒤 팔 관절 최대 오차0.023619 rad(1.353도), 러너 도달 기준 충족. 최초 기준 도달은 첫 목표 후 0.796초. ready pose reached 로그 확인. 전후 사진은 agent/p90_before_ready.png·p90_after_ready.png, 관절 시계열은 real_20261211_p90_ready_check.json. 그리퍼 raw는0.67649 rad로 열림 유지. 집기 start·토크 서비스 호출 없음.

현재 팔은 p90 준비 자세에서 대기한다. 최신 사진에서는 큐브가 작업판 밖에 있다. 다음 회차 전에 사용자에게 바닥 접촉·이상음 유무를 확인하고 큐브를 시작 위치로 안내해야 한다. 실제 집기 회차는 별도 허용 전까지 시작하지 않는다.

사용자 현장 확인: ready 이동 중 바닥 접촉·이상음 없음. 준비 자세 점검 통과. 다음은 큐브(0.300,0.000) 배치이며 start는 여전히 미호출.
