# 카메라-작업판 좌표 재정합 (2026-12-11)

## 채택한 변경
목표 좌표는 MuJoCo/정책의 (0.390,0.000) m 그대로 유지한다. 사용자 사진의 빨간 십자는 이 고정 목표의 이미지 대응점이다. 기존 H가 이를 (0.403554,0.001057)로 내보낸 것은 실제 목표가 바뀌었다는 뜻이 아니다. 그 값을 새 정책 목표로 해석한 가설은 철회했다.

변경 파일은 real/config/homography.yaml 및 다점 재보정 도구·검사다. 정책 가중치, run_config 목표, real.yaml 정책 선택, Jetson 설정은 변경하지 않았다. 추가 강화학습은 수행하지 않았다.

## 방법과 검증
- 과제 기하: 체커 한 칸60mm, 빨간 기준점(0.270,0), 목표는 두 칸 떨어진(0.390,0). 기존 calibrate_homography.py와 제공 모델에 있는 정의를 사용했다.
- 사용자 표시 사진의 십자(279,349.5) px를 현재 영상의 공통 체커 교차점으로 등록했다. 영상 등록 RMS 0.079 px.
- 기존 H는 격자 셀 대응의 탐색 초기값으로만 사용했다. 실제 교차점을 subpixel로 새로 찾고, 명암 사분면으로 가림·물체 모서리를 거부했다.
- 작업영역을 둘러싼 x0.15~0.45/y±0.12 m의24점을 사용했다. 먼 보드 외곽까지 단일 H로 포함하면 왜곡 오차가 커져 작업영역 보정과 구분했다. y±0.13의 끝1cm는 보정점 외삽 영역이다.
- 목표점은 고정 기준으로 두고, 그 점을 제외한 미사용11개 격자점을 교차 검증했다. 미사용점 RMS1.187mm, 최대2.536mm.
- 전체24점 RMS: 기존12.198mm → 새0.937mm. 최대1.911mm. 사용자 기준점 오차0.890mm.
- camera_height 0.48m는 유지했다. 기존 추정 nadir는 같은 픽셀 투영점을 새 좌표계로 재표현했다. 독립 실측 extrinsic을 새로 얻은 것은 아니다.
- 기존 파일은 reports/release_1211/homography_before.yaml에 보존했다. 후보·검증 수치는 homography_candidate.yaml에 있다.

## 실물 큐브 확인
사용자가 실제 목표 체커 교차점에 큐브 중심을 놓고 손을 뺐다. 팔은 움직이지 않았다.
- 5초·유효99관측 중앙값 (0.389826,0.000376)m.
- 목표까지 거리0.415mm, 반복 표준편차 x0.122/y0.047mm.
- 동일 이미지·동일 YOLO 박스: 기존 H 오차12.620mm → 새 H 오차0.395mm.
- 수동 배치와 기존 카메라 높이 추정의 불확실성이 남는다. 이 한 점 수치는 전체 작업영역의 절대 정확도나 FK 정합성을 입증하지 않는다. 독립 공간 검증은 위11개 격자점 결과를 함께 본다.
- 원본 결과: live_cube_goal_check.json. 보정용 원본/사용자 표시는 logs/yolo/real/20261211/calibration_grid_01에 보존(비추적).

## 코드 검증
13개 명령 모두 종료코드0: 필수 단위6종, test_vision_yolo, test_checker_calibration, 필수 셀프테스트4종, check_runner_parity.
parity max 관측 차이0, 관절 목표 차이0. YOLO 선택 검사 중 원본 yolov8n-obb.pt가 없어 선택적 인터페이스 항목은 skip되었고, 실제 cube_obb.pt 로딩·온라인 및 동일 이미지 추론은 별도로 실행했다.
검사 결과는 checks_after_camera_refit.json.

## 놓기 재닫힘 수정은 채택하지 않음
첫 회차의 약19초 이후 재닫힘 원인은 짧은 release latch 종료 후 정책에 제어를 반환하는 구조였다. 실측 재생은88회 전환을 재현했다.
영구 release 상태 후보는 재생에서88→0을 만들었지만, 동일10시드 이상적 결함 러너 성공이10/10→6/10으로 떨어졌다. 팔 제어를 다시 허용하는 후보도 같은 회귀였다. 따라서 후보는 agent/rejected_release_candidate_1211로 분리 보관하고 운영 제어 코드는 원래대로 복원했다. 좋은 재생 수치만으로 실물에 적용하지 않았다.
before/occlusion7/10, candidate7/10; before/real_fit1/10, candidate0/10. 이 real_fit 모델의 실물 재현 충실도도 후속 확인이 필요하다. 결과는 fault_comparison.jsonl·fault_summary.json 및 v2 파일에 있다.
목표 이동 후보의110시드 결과는 rejected_goal_hypothesis에 진단 자료로 보존했으며 활성 실행 후보가 아니다.

## 현재 장비와 다음 단계
Jetson arm_io·top_camera_publisher는 유지했다. PC 정책 러너는 정지 대기 상태에서 종료했고 새 보정으로 cube_detector만 재기동했다. 팔·토크 동작 없음. 큐브는 실제 목표점에 놓여 있다(사용자 확인).
다음은 같은 기존 PPO와 새 카메라 보정만으로 실물 회차를 재검증해 관측 개선과 실제 안착 개선을 구분하는 것이다. 필요하면 별도의 FK-카메라 교차 실측을 수행한다. 목표·카메라 기준이 맞기 전에 가중치를 재학습해 보정 오차를 학습시키지 않는다.

## 재현
~~~bash
python -m tools.calibrate_checker_grid --image logs/yolo/real/20261211/calibration_grid_01/frame.png --reference-image logs/yolo/real/20261211/calibration_grid_01/reference.png --reference-pixel 279 349.5 --base-calibration reports/release_1211/homography_before.yaml --out reports/release_1211/homography_candidate.yaml
~~~
도구는 검증 관문에 실패하면 비정상 종료하며 활성 파일을 자동 덮어쓰지 않는다. 외부 카메라·보드 이동 후에는 새 프레임으로 다시 검증해야 한다.
