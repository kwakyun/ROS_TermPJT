# Jetson 표준 환경 — 새 터미널마다:  source ~/termproject_ws/jetson_env.sh
# 순서 고정: ROS 기본 setup -> 워크스페이스 install -> DDS 설정 (PC pc_env.sh 와 같은 값)
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$HOME/ros2_base/install/setup.bash" ]; then
  source "$HOME/ros2_base/install/setup.bash"
else
  source /opt/ros/humble/setup.bash
fi
if [ -f "$WS/install/setup.bash" ]; then
  source "$WS/install/setup.bash"
else
  echo "[jetson_env] 경고: $WS/install 없음 → cd $WS && colcon build --symlink-install 먼저 실행"
fi
export ROS_DOMAIN_ID="${TEAM_ID:-7}" ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
# 대용량 이미지(/top_cam) 유실 방지: UDP 를 MTU 이하로 분할 + 실습 LAN 만 사용 (pc_env.sh 와 같은 파일)
export FASTRTPS_DEFAULT_PROFILES_FILE="$WS/fastdds_lan.xml"
cd "$WS"
echo "[jetson_env] ROS_DOMAIN_ID=$ROS_DOMAIN_ID  ws=$WS"
