#!/usr/bin/env python3
"""Read the real arm, publish its state, and apply ROS 2 joint targets.

9주차 제공 week09_mujoco_ros/arm_io.py 를 텀프로젝트 전용으로 옮긴 것이다.
토픽·서비스 계약(/real/joint_states, /joint_targets, /robot/set_torque)은 원본과 동일하다.
한계를 LIMIT_CLAMP_TOL_RAD(0.02 rad) 이내로 넘는 유한한 목표는 한계값으로 잘라 수락하고, 그보다 크면 메시지 전체를 거부한다.
"""

import math
import os
import signal
import time
from typing import Dict, List, Optional

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import JointState
from std_srvs.srv import SetBool

from .hardware_interface import (
    FeetechBus,
    JointConfig,
    compute_deadband_comp,
    compute_ramp_step,
    deadband_comp_active,
    format_tick_stats,
    load_joint_config,
    new_deadband_comp_state,
    ramp_limits,
    summarize_tick_times,
    tick_sync_begin,
    tick_sync_lead,
    tick_sync_period,
    tick_sync_step,
    validate_target,
)


JOINT_STATE_TOPIC = "/real/joint_states"
JOINT_TARGET_TOPIC = "/joint_targets"
TORQUE_SERVICE = "/robot/set_torque"
WRITE_SPEED = 550
WRITE_ACCELERATION = 12
LIMIT_CLAMP_TOL_RAD = 0.02


_validate_target = validate_target


class ArmIoNode(Node):
    """Own one servo bus and expose it through simple ROS 2 interfaces."""

    def __init__(self, bus: FeetechBus, config: JointConfig) -> None:
        super().__init__("arm_io")
        self._bus = bus
        self._config = config

        self._measured: Optional[List[float]] = None
        self._commanded: Optional[List[float]] = None
        self._targets: Dict[str, float] = {}
        self._torque_enabled = False
        self._moving_to_target = False
        self._last_write_time = 0.0
        self._last_clamp_warn: Dict[str, float] = {}
        # 서보 불감대 보상 상태 (W6, 기본 off → 쓰는 값 = 램프 명령)
        self._db_state = new_deadband_comp_state(
            len(self._config.joint_names), self._config.deadband_comp
        )
        self._meas_fresh = False  # 직전 제어 틱 뒤 새 측정을 읽었는지 (보상 stall 판정용)
        # 틱 동기 (W8, 기본 off → 틱마다 compute_ramp_step, 기존과 같음)
        self._tick_seg = None
        self._ramp_vel, self._ramp_mode, self._ramp_group = ramp_limits(self._config)
        # 틱 소요 시간 통계 (W8 A2a, 측정·로그만)
        self._stat_busy: List[float] = []
        self._stat_read: List[float] = []
        self._stat_interval: List[float] = []
        self._stat_pending_read = 0.0
        self._stat_last_tick: Optional[float] = None
        self._stat_last_log = time.monotonic()

        # 이전 프로그램이 토크를 켠 채 종료되었을 수도 있으므로 실제 하드웨어에
        # 해제 명령을 보내고 나서 ROS 인터페이스를 시작한다.
        try:
            self._bus.disable_torque()
        except Exception as exc:
            raise RuntimeError(f"시작 시 토크 해제 실패: {exc}") from exc

        self._state_publisher = self.create_publisher(
            JointState,
            JOINT_STATE_TOPIC,
            10,
        )
        self._target_subscription = self.create_subscription(
            JointState,
            JOINT_TARGET_TOPIC,
            self._on_target,
            10,
        )
        self._torque_service = self.create_service(
            SetBool,
            TORQUE_SERVICE,
            self._on_set_torque,
        )

        # 상태 읽기와 목표 쓰기는 서로 다른 주기로 실행된다.
        self._read_timer = self.create_timer(
            1.0 / self._config.publish_hz,
            self._read_and_publish,
        )
        self._control_timer = self.create_timer(
            1.0 / self._config.control_hz,
            self._control_step,
        )

        self.get_logger().info(
            f"Publishing measured positions on {JOINT_STATE_TOPIC}"
        )
        self.get_logger().info(
            f"Subscribing to targets on {JOINT_TARGET_TOPIC}"
        )
        self.get_logger().info(f"Torque service: {TORQUE_SERVICE}")
        self.get_logger().info(
            f"Control loop: control_hz={self._config.control_hz:.1f}, "
            f"write_speed={self._config.write_speed}, "
            f"write_acceleration={self._config.write_acceleration}, "
            f"ramp_mode={self._config.ramp_mode}, "
            f"deadband_comp={self._config.deadband_comp.mode}, "
            f"tick_sync={self._config.tick_sync}, "
            f"tick_stats_log_s={self._config.tick_stats_log_s:.1f}"
        )
        self.get_logger().warning("Servo torque is disabled on startup")

    def _read_and_publish(self) -> None:
        """Read every servo and publish one JointState message."""
        t_read = time.monotonic()
        try:
            self._measured = self._bus.read_positions()
        except Exception as exc:
            self.get_logger().error(f"관절값 읽기 실패: {exc}")
            return
        finally:
            if self._config.tick_stats_log_s > 0.0:
                dur = time.monotonic() - t_read
                self._stat_pending_read += dur
                self._stat_read.append(dur)
        self._meas_fresh = True

        message = JointState()
        message.header.stamp = self.get_clock().now().to_msg()
        message.name = list(self._config.joint_names)
        message.position = list(self._measured)
        self._state_publisher.publish(message)

    def _on_set_torque(
        self,
        request: SetBool.Request,
        response: SetBool.Response,
    ) -> SetBool.Response:
        """Turn all servo torque on or off."""
        if request.data:
            if self._torque_enabled:
                response.success = True
                response.message = "실제 로봇 토크가 이미 켜져 있습니다."
                return response
            if self._measured is None:
                response.success = False
                response.message = (
                    "현재 관절값을 아직 읽지 못해 토크를 켤 수 없습니다."
                )
                return response

            # 토크를 켤 때 현재 자세를 첫 목표로 사용한다. 갑작스러운 이동을
            # 방지하고 현재 자세에서 그대로 힘이 들어가게 하기 위한 처리다.
            try:
                self._measured = self._bus.enable_torque_at_current_pose(
                    self._config.write_speed,
                    self._config.write_acceleration,
                )
            except Exception as exc:
                response.success = False
                response.message = f"토크 활성화 실패: {exc}"
                self.get_logger().error(response.message)
                return response

            self._commanded = list(self._measured)
            self._targets = dict(
                zip(self._config.joint_names, self._measured)
            )
            self._torque_enabled = True
            self._moving_to_target = False
            self._db_state = new_deadband_comp_state(
                len(self._config.joint_names), self._config.deadband_comp
            )
            self._tick_seg = None
            self._last_write_time = time.monotonic()
            response.success = True
            response.message = "현재 자세를 유지하며 실제 로봇 토크를 켰습니다."
            self.get_logger().info(response.message)
            return response

        if not self._torque_enabled:
            response.success = True
            response.message = "실제 로봇 토크가 이미 꺼져 있습니다."
            return response

        try:
            self._bus.disable_torque()
        except Exception as exc:
            response.success = False
            response.message = f"토크 해제 실패: {exc}"
            self.get_logger().error(response.message)
            return response

        self._torque_enabled = False
        self._commanded = None
        self._tick_seg = None
        self._targets.clear()
        self._moving_to_target = False
        response.success = True
        response.message = "실제 로봇 토크를 해제했습니다."
        self.get_logger().warning(response.message)
        return response

    def _on_target(self, message: JointState) -> None:
        """Validate a full or partial JointState target and save it."""
        if not self._torque_enabled:
            self.get_logger().warning(
                "토크가 꺼져 있어 /joint_targets 명령을 무시합니다."
            )
            return
        if not message.name or len(message.name) != len(message.position):
            self.get_logger().error("name과 position 배열을 확인하세요.")
            return
        if len(set(message.name)) != len(message.name):
            self.get_logger().error("같은 관절 이름을 중복해서 보낼 수 없습니다.")
            return

        accepted: Dict[str, float] = {}
        for name, raw_position in zip(message.name, message.position):
            if name not in self._config.joint_names:
                self.get_logger().error(f"알 수 없는 관절 이름: {name}")
                return
            position = float(raw_position)
            lower, upper = self._config.limit_rad[name]
            status, value = _validate_target(
                name, position, self._config.limit_rad, LIMIT_CLAMP_TOL_RAD
            )
            if status == "reject":
                self.get_logger().error(
                    f"{name}={position:.4f} rad 명령 거부; "
                    f"허용 범위=[{lower:.4f}, {upper:.4f}] rad"
                )
                return
            if status == "clamped":
                now = time.monotonic()
                if now - self._last_clamp_warn.get(name, -1e9) >= 1.0:
                    self._last_clamp_warn[name] = now
                    self.get_logger().warning(
                        f"{name}={position:.6f} rad 한계 초과; "
                        f"{value:.6f} rad 로 제한"
                    )
                position = value
            accepted[name] = position

        # 일부 관절만 들어오면 나머지 관절은 기존 목표를 유지한다.
        self._targets.update(accepted)
        self._moving_to_target = True
        if self._config.tick_sync == "time_interp" and self._commanded is not None:
            # 수신 시각부터 PC 주기 동안 선형 보간하는 새 구간 (hardware_interface.tick_sync_begin)
            full_target = [
                self._targets.get(name, self._commanded[index])
                for index, name in enumerate(self._config.joint_names)
            ]
            self._tick_seg = tick_sync_begin(
                self._tick_seg,
                self._commanded,
                full_target,
                time.monotonic(),
                tick_sync_period(self._config),
                self._ramp_vel,
                self._ramp_mode,
                self._ramp_group,
            )
        values = ", ".join(
            f"{name}={position:.3f}" for name, position in accepted.items()
        )
        self.get_logger().info(f"Accepted real-arm target: {values} rad")

    def _control_step(self) -> None:
        """Move the saved command toward the target within velocity limits."""
        if self._config.tick_stats_log_s <= 0.0:
            self._control_tick()
            return
        t_start = time.monotonic()
        try:
            self._control_tick()
        finally:
            self._record_tick(t_start, time.monotonic())

    def _record_tick(self, t_start: float, t_end: float) -> None:
        """틱 소요 시간 통계 누적·주기 로그 (W8 A2a). 제어 동작에는 영향 없음."""
        if self._stat_last_tick is not None:
            self._stat_interval.append(t_start - self._stat_last_tick)
        self._stat_last_tick = t_start
        self._stat_busy.append((t_end - t_start) + self._stat_pending_read)
        self._stat_pending_read = 0.0
        if t_end - self._stat_last_log >= self._config.tick_stats_log_s:
            summary = summarize_tick_times(
                self._stat_busy,
                self._stat_interval,
                1.0 / self._config.control_hz,
                self._stat_read,
            )
            self.get_logger().info(format_tick_stats(summary))
            self._stat_busy.clear()
            self._stat_read.clear()
            self._stat_interval.clear()
            self._stat_last_log = t_end

    def _control_tick(self) -> None:
        if not self._torque_enabled or self._commanded is None:
            return

        target = [
            self._targets.get(name, self._commanded[index])
            for index, name in enumerate(self._config.joint_names)
        ]
        now = time.monotonic()
        heartbeat_period = 1.0 / self._config.heartbeat_hz
        comp = self._config.deadband_comp
        if (
            not self._moving_to_target
            and now - self._last_write_time < heartbeat_period
            # 보상 모드는 도착 뒤에도 측정 오차가 남으면 매 틱 판단해야 한다 (off 이면 기존과 같음).
            and (comp.mode == "off" or self._measured is None)
        ):
            return

        if self._config.tick_sync == "time_interp" and self._tick_seg is not None:
            # 틱 동기(P2): 수신 시각 기준 연속 궤적을 표본화 (속도 제한은 구간 목표에서 한 번만 적용)
            next_command, reached, self._tick_seg = tick_sync_step(
                self._tick_seg,
                now,
                self._ramp_vel,
                self._ramp_mode,
                self._ramp_group,
                lead_s=tick_sync_lead(self._config),
            )
        else:
            # 한 제어 주기에 이동할 수 있는 최대 각도만큼 목표에 접근한다.
            next_command, reached = compute_ramp_step(
                self._commanded, target, self._config
            )
        # 불감대 보상(단일 소유자): 램프 명령은 그대로 두고 서보에 쓰는 값만 바꾼다.
        write_command = next_command
        if comp.mode != "off" and self._measured is not None:
            write_command, self._db_state = compute_deadband_comp(
                next_command,
                self._measured,
                self._db_state,
                comp,
                limits=[self._config.limit_rad[n] for n in self._config.joint_names],
                meas_fresh=self._meas_fresh,
            )
            self._meas_fresh = False
            if (
                not self._moving_to_target
                and not deadband_comp_active(self._db_state)
                and now - self._last_write_time < heartbeat_period
            ):
                return

        try:
            self._bus.write_positions(
                write_command,
                self._config.write_speed,
                self._config.write_acceleration,
            )
        except Exception as exc:
            self.get_logger().error(f"관절 목표 쓰기 실패: {exc}")
            return

        self._commanded = next_command
        self._last_write_time = now
        if reached and self._moving_to_target:
            self._moving_to_target = False
            self.get_logger().info("목표 명령에 도달해 현재 목표를 유지합니다.")

    def stop(self) -> None:
        """Release torque before closing the serial connection."""
        try:
            # 쓰기 도중의 부분 실패에서는 내부 bool과 실제 토크가 다를 수 있다.
            self._bus.disable_torque()
            if rclpy.ok():
                self.get_logger().warning("종료 전에 실제 로봇 토크를 해제했습니다.")
            else:
                print("종료 전에 실제 로봇 토크를 해제했습니다.", flush=True)
        except Exception as exc:
            message = f"종료 중 토크 해제 실패: {exc}"
            if rclpy.ok():
                self.get_logger().error(message)
            else:
                print(message, flush=True)
        finally:
            self._bus.close()


def main(args=None) -> None:
    """Load the joint configuration and run one ArmIoNode."""
    rclpy.init(args=args)
    bus = None
    node = None
    try:
        # 기본은 패키지에 설치된 config/joints.yaml.
        # 현장에서 포트만 다를 때: ARM_IO_DEVICE=/dev/ttyACM1 ros2 run termproject_hw arm_io
        config_path = os.environ.get("ARM_IO_CONFIG") or (
            get_package_share_directory("termproject_hw")
            + "/config/joints.yaml"
        )
        config = load_joint_config(config_path)
        if os.environ.get("ARM_IO_DEVICE"):
            config.device = os.environ["ARM_IO_DEVICE"]
        print(
            f"[arm_io] config={config_path} device={config.device} "
            f"control_hz={config.control_hz:.1f} "
            f"write_speed={config.write_speed} "
            f"write_acceleration={config.write_acceleration}",
            flush=True,
        )
        bus = FeetechBus(config)
        node = ArmIoNode(bus, config)
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # 중복 SIGINT가 Viewer·ROS·시리얼 정리를 중단하지 않도록 한다.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            if node is not None:
                node.stop()
            elif bus is not None:
                # 노드 초기화에 실패한 경우에도 시리얼 포트를 정리한다.
                try:
                    bus.disable_torque()
                finally:
                    bus.close()
        finally:
            if node is not None:
                node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == "__main__":
    main()
