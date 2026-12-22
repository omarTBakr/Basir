"""The real robot's base (docs/60), not used in simulation: Nav2's /cmd_vel to the ESP32, the GY-87 IMU, the
pan/tilt servos.

- /cmd_vel (geometry_msgs/Twist) -> side speeds (basir_robot.base.twist_to_sides) -> SPEED frames on the serial
  port at 20 Hz. The ESP32 stops the motors 300 ms after the last frame, so a crashed node or a pulled cable stops
  the robot. Its STATUS frames go out as /base/estop (std_msgs/Bool).
- The GY-87's MPU6050 over I2C (bus 1, 0x68) -> /imu (sensor_msgs/Imu, gyro and accelerometer), 100 Hz.
- /pan_cmd and /tilt_cmd (std_msgs/Float64, radians) -> the PCA9685 (0x40) at 50 Hz, channels 0 and 1, and
  /joint_states for the pan/tilt so robot_state_publisher places the camera.
Needs pyserial and smbus2 on the Pi (robot/setup).
"""

from __future__ import annotations

import math
import time

from basir_robot.base import STATUS, Decoder, parse_status, speed_frame, twist_to_sides
from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Bool, Float64

G = 9.80665


class Pca9685:
    """Two hobby servos on a PCA9685: 0.5-2.5 ms pulses at 50 Hz, the centre (1.5 ms) at 0 rad."""

    def __init__(self, bus: object, address: int = 0x40) -> None:
        self.bus, self.address = bus, address
        self.bus.write_byte_data(address, 0x00, 0x10)  # type: ignore[attr-defined]  sleep, to set the prescaler
        self.bus.write_byte_data(address, 0xFE, 121)  # type: ignore[attr-defined]  25 MHz / (4096 * 50 Hz) - 1
        self.bus.write_byte_data(address, 0x00, 0x20)  # type: ignore[attr-defined]  wake, auto-increment
        time.sleep(0.005)

    def angle(self, channel: int, radians: float, limit: float = math.pi / 2) -> None:
        radians = max(-limit, min(limit, radians))
        pulse_ms = 1.5 + radians / (math.pi / 2)  # +-90 deg = 0.5 .. 2.5 ms
        counts = round(pulse_ms / 20.0 * 4096)
        base = 0x06 + 4 * channel
        self.bus.write_i2c_block_data(self.address, base, [0, 0, counts & 0xFF, counts >> 8])  # type: ignore[attr-defined]


class Base(Node):
    def __init__(self) -> None:
        super().__init__("basir_base")
        import serial  # pyserial
        from smbus2 import SMBus

        port = self.declare_parameter("port", "/dev/ttyUSB0").value
        self.track = self.declare_parameter("track_m", 0.30).value
        self.max_speed = self.declare_parameter("max_speed_mps", 0.48).value  # JGB37-545 70 rpm, 130 mm wheels
        self.serial = serial.Serial(port, 115200, timeout=0)
        self.decoder = Decoder()
        self.twist = (0.0, 0.0)
        self.twist_at = 0.0
        self.bus = SMBus(1)
        self.bus.write_byte_data(0x68, 0x6B, 0x00)  # MPU6050 awake
        self.bus.write_byte_data(0x68, 0x1B, 0x08)  # gyro +-500 deg/s
        self.bus.write_byte_data(0x68, 0x1C, 0x00)  # accel +-2 g
        self.servos = Pca9685(self.bus)
        self.pan = self.tilt = 0.0
        self.imu_pub = self.create_publisher(Imu, "/imu", 20)
        self.estop_pub = self.create_publisher(Bool, "/base/estop", 10)
        self.joints_pub = self.create_publisher(JointState, "/joint_states", 10)
        self.create_subscription(Twist, "/cmd_vel", self._on_twist, 10)
        self.create_subscription(Float64, "/pan_cmd", lambda m: self._servo(0, m.data), 10)
        self.create_subscription(Float64, "/tilt_cmd", lambda m: self._servo(1, m.data), 10)
        self.create_timer(0.05, self._drive)
        self.create_timer(0.01, self._read_imu)

    def _on_twist(self, msg: Twist) -> None:
        self.twist, self.twist_at = (msg.linear.x, msg.angular.z), time.monotonic()

    def _drive(self) -> None:
        linear, angular = self.twist if time.monotonic() - self.twist_at < 0.5 else (0.0, 0.0)
        self.serial.write(speed_frame(*twist_to_sides(linear, angular, self.track, self.max_speed)))
        for cmd, payload in self.decoder.feed(self.serial.read(256)):
            if cmd == STATUS and len(payload) == 9:
                self.estop_pub.publish(Bool(data=parse_status(payload).estop))
        self._publish_joints()

    def _servo(self, channel: int, radians: float) -> None:
        if channel == 0:
            self.pan = radians
        else:
            self.tilt = radians
        self.servos.angle(channel, radians)

    def _publish_joints(self) -> None:
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name, msg.position = ["pan_joint", "tilt_joint"], [self.pan, self.tilt]
        self.joints_pub.publish(msg)

    def _read_imu(self) -> None:
        raw = self.bus.read_i2c_block_data(0x68, 0x3B, 14)
        v = [int.from_bytes(bytes(raw[i : i + 2]), "big", signed=True) for i in range(0, 14, 2)]
        msg = Imu()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "imu_link"
        acc = msg.linear_acceleration
        acc.x, acc.y, acc.z = (a / 16384.0 * G for a in v[0:3])
        msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = (
            math.radians(w / 65.5) for w in v[4:7]
        )
        msg.orientation_covariance[0] = -1.0  # no orientation from this IMU
        self.imu_pub.publish(msg)


def main() -> None:
    rclpy.init()
    node = Base()
    try:
        rclpy.spin(node)
    finally:
        node.serial.write(speed_frame(0.0, 0.0))
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
