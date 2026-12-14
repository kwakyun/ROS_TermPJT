# PC(WSL) 표준 환경 — 새 터미널마다:  source <termproject 경로>/pc_env.sh
#   예) source /mnt/c/WorkSpace/ROS_TermPJT/termproject/pc_env.sh
# 순서 고정: ROS setup -> venv -> PYTHONPATH -> DDS 설정 (docs/37_최종실습_인수인계_1214.md 참조). 이 순서가 바뀌면 rclpy ImportError.
# 덮어쓰기:  TEAM_ID=<조번호>  TERMPJT_VENV=<venv 경로>  (기본 venv: ~/.venvs/termproject)
# rqt_image_view 는 이 스크립트 없이 'source /opt/ros/humble/setup.bash' 만 하고 실행한다.
TP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/humble/setup.bash
cd "$TP"
VENV="${TERMPJT_VENV:-$HOME/.venvs/termproject}"
if [ -f "$VENV/bin/activate" ]; then
  source "$VENV/bin/activate"
else
  echo "[pc_env] 경고: venv 없음($VENV) → docs/37_최종실습_인수인계_1214.md §1.2 기준으로 venv 생성/지정 필요"
fi
export PYTHONPATH="$TP${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export ROS_DOMAIN_ID="${TEAM_ID:-7}" ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
# 대용량 이미지(/top_cam) 유실 방지: UDP 를 MTU 이하로 분할 + 실습 LAN 만 사용 (jetson_env.sh 와 같은 파일)
export FASTRTPS_DEFAULT_PROFILES_FILE="$TP/jetson_ws/fastdds_lan.xml"
echo "[pc_env] ROS_DOMAIN_ID=$ROS_DOMAIN_ID  venv=${VIRTUAL_ENV:-없음}  cwd=$PWD"
