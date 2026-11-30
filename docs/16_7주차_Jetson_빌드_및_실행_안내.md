# 7주차 Jetson ROS 2 패키지 빌드 및 실행 안내

## `source install/setup.bash`가 동작하지 않는 이유

`install/setup.bash`는 제공 파일에 포함된 소스 파일이 아니라, `colcon build`를 실행한 뒤 생성되는 ROS 2 빌드 결과물입니다. 아직 빌드하지 않았거나 잘못된 폴더에서 빌드했다면 다음과 같은 오류가 발생할 수 있습니다.

```text
bash: install/setup.bash: No such file or directory
```

또한 `source install/setup.bash`는 `~/week7` 워크스페이스 루트에서 실행해야 합니다.

## 1. 패키지 파일 위치 확인

Jetson에서 아래 명령으로 패키지 파일이 올바른 경로에 있는지 확인합니다.

```bash
ls ~/week7/week07_vision_control/package.xml
```

파일이 없다면 배포 자료의 `source_code` 폴더 **안에 있는 내용물 전체**를 `~/week7`로 복사합니다. `source_code` 폴더 자체를 복사해 중첩시키지 않도록 주의합니다.

예를 들어 배포 자료가 `~/Desktop/7주차/7주차 제공파일`에 있다면:

```bash
mkdir -p ~/week7
cp -a "$HOME/Desktop/7주차/7주차 제공파일/source_code/." "$HOME/week7/"
```

정상적인 구조는 다음과 같습니다.

```text
~/week7/
├── .venv/
├── week07_vision_control/
│   ├── package.xml
│   ├── setup.py
│   └── week07_vision_control/
└── ...
```

## 2. Jetson에서 패키지 빌드

`~/ros2_base/install/setup.bash`는 제공 실습 안내서에서 사용하는 기본 ROS 환경입니다. 해당 파일이 있는지 먼저 확인합니다.

```bash
ls ~/ros2_base/install/setup.bash
```

파일이 존재하면 아래 순서로 빌드합니다.

```bash
cd ~/week7
source ~/ros2_base/install/setup.bash
source ~/week7/.venv/bin/activate

colcon build --base-paths week07_vision_control \
  --symlink-install --packages-select week07_vision_control
```

빌드가 성공한 다음 워크스페이스 오버레이를 적용하고 실행 파일을 확인합니다.

```bash
source ~/week7/install/setup.bash
ros2 pkg executables week07_vision_control
```

다음 두 실행 파일이 표시되어야 합니다.

```text
week07_vision_control top_camera_publisher
week07_vision_control yolo_object_detector
```

## 3. 터미널 2에서 카메라 노드 실행

빌드가 성공한 뒤, 새 Jetson 터미널에서 다음 순서로 환경을 적용합니다. `ROS_DOMAIN_ID`는 PC와 동일한 조 번호로 설정합니다.

```bash
source ~/ros2_base/install/setup.bash
cd ~/week7
source ~/week7/.venv/bin/activate
source ~/week7/install/setup.bash
export ROS_DOMAIN_ID=7

ros2 run week07_vision_control top_camera_publisher
```

조 번호가 7이 아니라면 `ROS_DOMAIN_ID=7`의 숫자를 실제 조 번호로 바꿉니다.

## 4. 여전히 실행되지 않을 때 확인할 항목

### `~/ros2_base/install/setup.bash`가 없음

기본 ROS 환경 경로가 준비되어 있는지 확인합니다.

```bash
ls /opt/ros/humble/setup.bash
```

설치된 Humble 환경을 사용하는 경우, `source ~/ros2_base/install/setup.bash` 대신 아래를 사용할 수 있습니다.

```bash
source /opt/ros/humble/setup.bash
```

### `~/week7/install/setup.bash`가 없음

워크스페이스 루트에서 빌드했는지, 패키지 파일 위치가 `~/week7/week07_vision_control/package.xml`인지 확인합니다. 그 후 다시 빌드합니다.

```bash
cd ~/week7
colcon build --base-paths week07_vision_control \
  --symlink-install --packages-select week07_vision_control
```

### `colcon: command not found`

현재 ROS 환경이 적용되었는지와 `colcon`이 설치되어 있는지 확인합니다.

```bash
source ~/ros2_base/install/setup.bash
command -v colcon
```

### 빌드가 실패하거나 실행 파일이 표시되지 않음

오류 메시지를 확인합니다. 특히 패키지 구조, ROS 환경 적용, 의존 패키지 설치 여부를 점검합니다. 빌드가 성공하기 전에는 `source ~/week7/install/setup.bash`를 실행할 수 없습니다.
