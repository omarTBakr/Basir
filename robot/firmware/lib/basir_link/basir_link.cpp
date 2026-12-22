#include "basir_link.h"

namespace basir {

uint8_t crc8(const uint8_t* data, size_t n) {
  uint8_t crc = 0;
  for (size_t i = 0; i < n; ++i) {
    crc ^= data[i];
    for (int b = 0; b < 8; ++b) crc = (crc & 0x80) ? static_cast<uint8_t>((crc << 1) ^ 0x07) : static_cast<uint8_t>(crc << 1);
  }
  return crc;
}

size_t encode(uint8_t cmd, const uint8_t* payload, uint8_t payload_len, uint8_t* out) {
  if (payload_len + 1 > kMaxLen) return 0;
  out[0] = kStart;
  out[1] = static_cast<uint8_t>(payload_len + 1);
  out[2] = cmd;
  for (uint8_t i = 0; i < payload_len; ++i) out[3 + i] = payload[i];
  out[3 + payload_len] = crc8(out + 1, payload_len + 2);
  return payload_len + 4;
}

bool Decoder::feed(uint8_t byte) {
  switch (state_) {
    case kWaitStart:
      if (byte == kStart) state_ = kLen;
      return false;
    case kLen:
      if (byte == 0 || byte > kMaxLen) {
        ++errors_;
        state_ = byte == kStart ? kLen : kWaitStart;
        return false;
      }
      len_ = byte;
      buf_[0] = byte;
      pos_ = 0;
      state_ = kBody;
      return false;
    case kBody:
      buf_[1 + pos_++] = byte;
      if (pos_ == len_) state_ = kCrc;
      return false;
    case kCrc:
      state_ = kWaitStart;
      if (crc8(buf_, len_ + 1) != byte) {
        ++errors_;
        return false;
      }
      frame_.cmd = buf_[1];
      frame_.len = static_cast<uint8_t>(len_ - 1);
      for (uint8_t i = 0; i < frame_.len; ++i) frame_.payload[i] = buf_[2 + i];
      return true;
  }
  return false;
}

int16_t Drive::clamp(int32_t v) {
  if (v > kFull) return kFull;
  if (v < -kFull) return -kFull;
  return static_cast<int16_t>(v);
}

void Drive::command(int16_t left, int16_t right, uint32_t now_ms) {
  target_left_ = clamp(left);
  target_right_ = clamp(right);
  last_command_ms_ = now_ms;
  commanded_ = true;
  watchdog_stopped_ = false;
}

int16_t Drive::step(int16_t current, int16_t target, uint32_t dt) const {
  int32_t most = static_cast<int32_t>(ramp_per_ms_) * static_cast<int32_t>(dt);
  int32_t diff = static_cast<int32_t>(target) - current;
  if (diff > most) diff = most;
  if (diff < -most) diff = -most;
  return clamp(current + diff);
}

void Drive::update(uint32_t now_ms, bool estop) {
  uint32_t dt = now_ms - last_update_ms_;
  last_update_ms_ = now_ms;
  if (commanded_ && now_ms - last_command_ms_ > kWatchdogMs) {
    target_left_ = target_right_ = 0;
    commanded_ = false;
    watchdog_stopped_ = true;
  }
  if (estop) {  // no ramp down: the power is already cut, start again from zero
    target_left_ = target_right_ = left_ = right_ = 0;
    return;
  }
  left_ = step(left_, target_left_, dt);
  right_ = step(right_, target_right_, dt);
}

int16_t read_i16(const uint8_t* p) { return static_cast<int16_t>(p[0] | (p[1] << 8)); }

void write_i16(uint8_t* p, int16_t v) {
  p[0] = static_cast<uint8_t>(v & 0xFF);
  p[1] = static_cast<uint8_t>((static_cast<uint16_t>(v) >> 8) & 0xFF);
}

}  // namespace basir
