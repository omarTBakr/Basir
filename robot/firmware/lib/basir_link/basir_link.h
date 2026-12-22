// The Pi <-> ESP32 serial link and the motor watchdog (docs/60). Plain C++ so it is tested on the laptop.
//
// A frame:  0xAA  len  cmd  payload[len-1]  crc8
//   len counts cmd + payload (1..32); crc8 (polynomial 0x07, init 0) covers len, cmd and payload.
// Pi -> ESP32:
//   0x01 SPEED  int16 left, int16 right, little-endian, -1000..1000 (thousandths of full speed)
//   0x02 STOP
//   0x03 PING
// ESP32 -> Pi (every 100 ms and after PING):
//   0x81 STATUS uint8 flags (bit 0: e-stop pressed, bit 1: stopped by the watchdog), int16 left, int16 right,
//               uint32 milliseconds since boot
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace basir {

constexpr uint8_t kStart = 0xAA;
constexpr uint8_t kMaxLen = 32;
constexpr uint8_t kSpeed = 0x01, kStop = 0x02, kPing = 0x03, kStatus = 0x81;
constexpr uint32_t kWatchdogMs = 300;
constexpr int16_t kFull = 1000;

uint8_t crc8(const uint8_t* data, size_t n);

// Writes a frame into out (needs len + 3 bytes); returns its size, 0 if the payload is too long.
size_t encode(uint8_t cmd, const uint8_t* payload, uint8_t payload_len, uint8_t* out);

struct Frame {
  uint8_t cmd = 0;
  uint8_t len = 0;  // payload bytes
  uint8_t payload[kMaxLen] = {};
};

// Byte-at-a-time decoder: feed() returns true when a whole, valid frame is in frame(). Bad frames are dropped and
// counted; it resynchronises on the next 0xAA.
class Decoder {
 public:
  bool feed(uint8_t byte);
  const Frame& frame() const { return frame_; }
  uint32_t errors() const { return errors_; }

 private:
  enum State { kWaitStart, kLen, kBody, kCrc } state_ = kWaitStart;
  uint8_t len_ = 0, pos_ = 0;
  uint8_t buf_[kMaxLen + 1] = {};
  Frame frame_;
  uint32_t errors_ = 0;
};

// The speed the motors should run at now: the last command, held for kWatchdogMs, then zero; always zero while the
// e-stop is pressed. Each side ramps towards its target by at most `ramp_per_ms` thousandths per millisecond.
class Drive {
 public:
  explicit Drive(int16_t ramp_per_ms = 4) : ramp_per_ms_(ramp_per_ms) {}
  void command(int16_t left, int16_t right, uint32_t now_ms);
  void stop() { target_left_ = target_right_ = 0; }
  void update(uint32_t now_ms, bool estop);
  int16_t left() const { return left_; }
  int16_t right() const { return right_; }
  bool watchdog_stopped() const { return watchdog_stopped_; }

 private:
  static int16_t clamp(int32_t v);
  int16_t step(int16_t current, int16_t target, uint32_t dt) const;
  int16_t ramp_per_ms_;
  int16_t target_left_ = 0, target_right_ = 0, left_ = 0, right_ = 0;
  uint32_t last_command_ms_ = 0, last_update_ms_ = 0;
  bool commanded_ = false, watchdog_stopped_ = false;
};

int16_t read_i16(const uint8_t* p);
void write_i16(uint8_t* p, int16_t v);

}  // namespace basir
