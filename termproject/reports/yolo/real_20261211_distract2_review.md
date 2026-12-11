# distract2 라벨 검토·두 모델 비교 (2026-12-11)

212장 전체를 시트 9장으로 검토하고 애매한 24장은 확대 확인했다. 원본 labels.csv는 보존하고 labels_human.csv 및 review 시트를 갱신했다. 최종 양성 180 / 음성 18 / ignore 14, 평가 198장이다.

- 기존 양성 174장 유지.
- 음성 확정: #54~71 (18장).
- 수동 꼭짓점 교체: #81,83,133,138,142,146. 고정 큐브의 (307,292),(323,292),(323,316),(307,316)을 시각 확인해 사용했다. 모델 박스를 GT로 사용하지 않았다. #133,138,142,146의 기존 박스는 원형 방해물에 있었다.
- 가림·이동·꼭짓점 불확실성으로 제외: #29,45,52,53,72,73,173,178,190,191,193,194,210,211.

조건: real.yaml detector, conf=0.5, imgsz=416, threads=4, CPU, split=all. 두 모델 순차 실행. 모델·설정 변경 및 추가 학습 없음.

| 지표 | cube_obb 미세조정 | cube_obb_sim 합성 |
|---|---:|---:|
| 양성 검출 재현율 | 180/180 (100%) | 180/180 (100%) |
| 10 mm 이내 올바른 양성 검출 | 180/180 (100%) | 146/180 (81.1%) |
| 위치 오차 중앙값 / p95 (mm) | 0.99 / 1.83 | 1.59 / 67.99 |
| yaw 오차 중앙값 / p95 (도) | 5.68 / 9.63 | 8.25 / 10.89 |
| 양성 10 mm 초과 오류 | 0 | 34 |
| 음성 오검출 | 0/18 | 18/18 |
| G5 합계 | 0 | 52 |
| detect 전체 지연 p50 / p95 (ms) | 9.9 / 11.4 | 9.9 / 11.4 |

별도 프레임별 재추론 집계와 두 평가 YAML의 G5 합계가 일치했다. 도구 recall은 잘못된 위치도 검출로 세므로 합성 모델의 recall 100%를 정확한 검출 100%로 읽으면 안 된다.

미세조정 모델은 이 세션에서 G2 위치·G5 오검출 기준 충족. G3는 yaw 중앙값 5.68도가 기준 5도를 초과한다(p95 기준은 충족). G4 재현율·음성 오류 수치는 충족하나 별도 무가림 시험셋과 함께 해석한다. 지연은 오프라인 수치이며 실제 노드 주기·온라인 G6는 미검증이다.

## 재현
termproject 디렉터리에서 해당 WSL Python 환경을 활성화하고 실행한다.

~~~bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m tools.eval_yolo_cube --model real/models/cube_obb.pt --frames logs/yolo/real/20261211/distract2 --split all --out reports/yolo/real_20261211_distract2.yaml
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m tools.eval_yolo_cube --model real/models/cube_obb_sim.pt --frames logs/yolo/real/20261211/distract2 --split all --no-hsv --out reports/yolo/real_20261211_distract2_simmodel.yaml
~~~

같은 폴더의 predictions.csv(모델별 198행)와 provenance.yaml에 프레임별 결과, 모델·설정·라벨·영상 SHA-256, 판정 ID를 저장했다. 파일 접두어는 real_20261211_distract2_이다.

## 한계와 다음 작업
distract2는 학습에 포함되지 않았으며 이번 평가에서 conf 튜닝도 하지 않았다. 음성 18장은 연속 프레임이고 큐브 배치도 제한적이다. ignore 14장은 평가에서 제외했다. 따라서 모든 가림·방해물 안전성을 입증한 결과는 아니다.

GT는 대부분 시각 검토한 HSV 초안과 수동 사각형 6장이다. 독립 계측 GT가 아니며 호모그래피 절대 오차를 평가하지 않는다. sub-mm 차이나 정밀 yaw 성능을 과대해석하지 않는다. HSV 오차 0은 GT 원천과 같아서 비교 근거가 아니다.

현재 모델·conf=0.5 유지가 타당하다. 추가 학습 또는 confidence 상향의 필요성이 이 세션에서는 없다. 다음 실습에서 새로운 servo/occl 독립 시험 세션을 확보하고 온라인 G6·WSL 시계·정책 회차를 확인한다. distract2를 학습에 넣으면 새 시험셋이 필요하다. yaw 의존 정책 적용 전 G3와 라벨 방향 정확도를 별도 확인한다.

로봇·ROS 노드 조작, 설정·모델 변경, 커밋은 하지 않았다. labels_human.csv·영상은 비추적 logs/yolo 자료이므로 다른 PC로 옮길 때 폴더째 복사한다.
