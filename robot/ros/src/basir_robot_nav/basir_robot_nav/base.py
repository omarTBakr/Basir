"""The real robot's base (docs/60, docs/61), not used in simulation: Nav2's /cmd_vel to the ESP32, the GY-87 IMU,
the pan/tilt servos.

- **Driving:** /cmd_vel (geometry_msgs/Twist) -> side speeds (basir_robot.base.twist_to_sides) -> SPEED frames on
  the serial port at 20 Hz.
  - The ESP32 stops the motors 300 ms after the last frame, so a crashed node or a pulled cable stops the robot.
  - `invert_left`, `invert_right` and `swap_sides` undo wiring mistakes; the self-test finds them.
  - The ESP32's STATUS frames go out as /base/estop (std_msgs/Bool).
- **IMU:** the GY-87's MPU6050 over I2C (bus 1, 0x68) -> /imu (sensor_msgs/Imu, gyro and accelerometer) at 100 Hz.
  - The gyro offset is measured over the first 2 s while still, then subtracted (basir_robot.base.GyroBias).
  - Nothing is published until that is done, so the EKF never starts on a biased yaw rate.
  - `imu_mount_yaw` turns the axes if the board is not mounted x-forward.
- **Pan/tilt:** /pan_cmd and /tilt_cmd (std_msgs/Float64, radians) -> basir_robot.pantilt.PanTilt -> the PCA9685
  (0x40), ramped at 50 Hz.
  - /joint_states carries the estimated angles, so robot_state_publisher places the camera where it really is while
    it moves.
  - /pantilt/settled (std_msgs/Bool) turns true once both servos have arrived.
  - The trims are read from `pantilt_config` (default ~/.config/basir-robot/pantilt.json).
Needs pyserial and smbus2 on the Pi (robot/setup).
"""

from __future__ import annotations

from pathlib import Path
import time

from basir_robot.base import (
    STATUS,
    Decoder,
    GyroBias,
    imu_from_raw,
    parse_status,
    speed_frame,
    twist_to_sides,
    wire_sides,
)
from basir_robot.pantilt import PanTilt, PanTiltConfig, Pca9685
from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Bool, Float64

IMU_ADDRESS = 0x68
PANTILT_HZ = 50.0


class Base(Node):
    def __init__(self, serial_port: object | None = None, bus: object | None = None) -> None:
        super().__init__("basir_base")
        port = self.declare_parameter("port", "/dev/basir_esp32").value
        self.track = float(self.declare_parameter("track_m", 0.30).value)
        self.max_speed = float(self.declare_parameter("max_speed_mps", 0.48).value)  # 70 rpm, 130 mm wheels
        for name in ("invert_left", "invert_right", "swap_sides"):
            self.declare_parameter(name, False)
        self.mount_yaw = float(self.declare_parameter("imu_mount_yaw", 0.0).value)
        config_file = str(self.declare_parameter("pantilt_config", "").value)
        if serial_port is None:
            import serial  # pyserial

            serial_port = serial.Serial(port, 115200, timeout=0)
        if bus is None:
            from smbus2 import SMBus

            bus = SMBus(1)
        self.serial = serial_port
        self.bus = bus
        self.decoder = Decoder()
        self.twist = (0.0, 0.0)
        self.twist_at = 0.0
        self.last_status_at = 0.0
        self.bus.write_byte_data(IMU_ADDRESS, 0x6B, 0x00)  # type: ignore[attr-defined]  MPU6050 awake
        self.bus.write_byte_data(IMU_ADDRESS, 0x1A, 0x03)  # type: ignore[attr-defined]  44 Hz low-pass (motor buzz)
        self.bus.write_byte_data(IMU_ADDRESS, 0x1B, 0x08)  # type: ignore[attr-defined]  gyro +-500 deg/s
        self.bus.write_byte_data(IMU_ADDRESS, 0x1C, 0x00)  # type: ignore[attr-defined]  accel +-2 g
        self.gyro_bias = GyroBias()
        config = PanTiltConfig.load(Path(config_file) if config_file else None)
        self.pantilt = PanTilt(Pca9685(self.bus), config)
        self.pantilt.aim(0.0, 0.0)  # centre, slowly, from wherever the last shutdown left it
        self.imu_pub = self.create_publisher(Imu, "/imu", 20)
        self.estop_pub = self.create_publisher(Bool, "/base/estop", 10)
        self.joints_pub = self.create_publisher(JointState, "/joint_states", 10)
        self.settled_pub = self.create_publisher(Bool, "/pantilt/settled", 10)
        self.create_subscription(Twist, "/cmd_vel", self._on_twist, 10)
        self.create_subscription(Float64, "/pan_cmd", lambda m: self.pantilt.aim(pan=m.data), 10)
        self.create_subscription(Float64, "/tilt_cmd", lambda m: self.pantilt.aim(tilt=m.data), 10)
        self.create_timer(0.05, self._drive)
        self.create_timer(0.01, self._read_imu)
        self.create_timer(1.0 / PANTILT_HZ, self._move_servos)
        self.get_logger().info("hold the robot still for 2 s: measuring the gyro offset")

    def _on_twist(self, msg: Twist) -> None:
        self.twist, self.twist_at = (msg.linear.x, msg.angular.z), time.monotonic()

    def _drive(self) -> None:
        linear, angular = self.twist if time.monotonic() - self.twist_at < 0.5 else (0.0, 0.0)
        left, right = twist_to_sides(linear, angular, self.track, self.max_speed)
        # read each time: the self-test changes them live (ros2 param set) while it asks which wheels turned
        wiring = [bool(self.get_parameter(n).value) for n in ("invert_left", "invert_right", "swap_sides")]
        left, right = wire_sides(left, right, *wiring)
        self.serial.write(speed_frame(left, right))  # type: ignore[attr-defined]
        for cmd, payload in self.decoder.feed(self.serial.read(256)):  # type: ignore[attr-defined]
            if cmd == STATUS and len(payload) == 9:
                self.last_status_at = time.monotonic()
                self.estop_pub.publish(Bool(data=parse_status(payload).estop))

    def _move_servos(self) -> None:
        self.pantilt.step(1.0 / PANTILT_HZ)
        pan, tilt = self.pantilt.angles
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name, msg.position = ["pan_joint", "tilt_joint"], [pan, tilt]
        self.joints_pub.publish(msg)
        self.settled_pub.publish(Bool(data=self.pantilt.settled))

    def _read_imu(self) -> None:
        raw = self.bus.read_i2c_block_data(IMU_ADDRESS, 0x3B, 14)  # type: ignore[attr-defined]
        sample = imu_from_raw(raw, self.mount_yaw)
        had_bias = self.gyro_bias.bias is not None
        self.gyro_bias.add(sample.gyro)
        if self.gyro_bias.bias is None:
            return
        if not had_bias:
            bias = ", ".join(f"{b:+.4f}" for b in self.gyro_bias.bias)
            self.get_logger().info(f"gyro offset ({bias}) rad/s, {self.gyro_bias.restarts} restarts; IMU on")
        msg = Imu()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "imu_link"
        acc = msg.linear_acceleration
        acc.x, acc.y, acc.z = sample.accel
        w = msg.angular_velocity
        w.x, w.y, w.z = self.gyro_bias.correct(sample.gyro)
        msg.orientation_covariance[0] = -1.0  # this IMU gives no orientation
        msg.angular_velocity_covariance[8] = 0.0004  # (0.02 rad/s)^2 for the yaw rate the EKF uses
        msg.linear_acceleration_covariance[0] = msg.linear_acceleration_covariance[4] = 0.04
        msg.linear_acceleration_covariance[8] = 0.04
        self.imu_pub.publish(msg)

    def stop(self) -> None:
        self.serial.write(speed_frame(0.0, 0.0))  # type: ignore[attr-defined]
        self.pantilt.relax()


def main() -> None:
    rclpy.init()
    node = Base()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
