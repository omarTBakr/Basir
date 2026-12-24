// Basir robot base (docs/60): speed frames from the Pi over USB serial -> two MDD10A, four JGB37-545 motors.
//
// Wiring (change the pins below to match the build):
//   MDD10A #1: channel 1 = left front, channel 2 = left rear; MDD10A #2: channel 1 = right front, channel 2 = right
//   rear. Each channel takes PWM (speed) and DIR (direction), both 3.3 V logic. The MDD10A grounds tie to the ESP32's.
//   E-stop sense: the motor supply after the e-stop, through a divider (e.g. 100k/27k: 12.6 V -> 2.7 V) to ESTOP_SENSE.
//   The e-stop cuts the motor supply only; the Pi and this ESP32 stay powered.
#include <Arduino.h>

#include "basir_link.h"

namespace {

struct Channel {
  uint8_t pwm, dir, ledc;
  bool reversed;  // a motor mounted the other way round
};

// left front, left rear, right front, right rear
constexpr Channel kChannels[4] = {
    {25, 26, 0, false}, {27, 14, 1, false}, {32, 33, 2, true}, {18, 19, 3, true}};
constexpr uint8_t kEstopSense = 34;    // input only; LOW = no motor power = e-stop pressed
constexpr uint32_t kPwmHz = 20000;     // MDD10A: up to 20 kHz, inaudible
constexpr uint8_t kPwmBits = 10;
constexpr uint32_t kStatusEveryMs = 100;

basir::Decoder decoder;
basir::Drive drive;
uint32_t last_status = 0;

void set_channel(const Channel& c, int16_t speed) {
  if (c.reversed) speed = -speed;
  digitalWrite(c.dir, speed >= 0 ? HIGH : LOW);
  uint32_t duty = static_cast<uint32_t>(abs(speed)) * ((1u << kPwmBits) - 1) / basir::kFull;
  ledcWrite(c.ledc, duty);
}

void send_status(bool estop) {
  uint8_t payload[9];
  payload[0] = (estop ? 1 : 0) | (drive.watchdog_stopped() ? 2 : 0);
  basir::write_i16(payload + 1, drive.left());
  basir::write_i16(payload + 3, drive.right());
  uint32_t ms = millis();
  for (int i = 0; i < 4; ++i) payload[5 + i] = static_cast<uint8_t>((ms >> (8 * i)) & 0xFF);
  uint8_t out[basir::kMaxLen + 3];
  size_t n = basir::encode(basir::kStatus, payload, sizeof(payload), out);
  Serial.write(out, n);
}

}  // namespace

void setup() {
  Serial.begin(115200);
  pinMode(kEstopSense, INPUT);
  for (const Channel& c : kChannels) {
    pinMode(c.dir, OUTPUT);
    ledcSetup(c.ledc, kPwmHz, kPwmBits);
    ledcAttachPin(c.pwm, c.ledc);
    set_channel(c, 0);
  }
}

void loop() {
  uint32_t now = millis();
  while (Serial.available() > 0) {
    if (!decoder.feed(static_cast<uint8_t>(Serial.read()))) continue;
    const basir::Frame& f = decoder.frame();
    if (f.cmd == basir::kSpeed && f.len == 4) {
      drive.command(basir::read_i16(f.payload), basir::read_i16(f.payload + 2), now);
    } else if (f.cmd == basir::kStop) {
      drive.stop();
    } else if (f.cmd == basir::kPing) {
      send_status(digitalRead(kEstopSense) == LOW);
    }
  }
  bool estop = digitalRead(kEstopSense) == LOW;
  drive.update(now, estop);
  set_channel(kChannels[0], drive.left());
  set_channel(kChannels[1], drive.left());
  set_channel(kChannels[2], drive.right());
  set_channel(kChannels[3], drive.right());
  if (now - last_status >= kStatusEveryMs) {
    last_status = now;
    send_status(estop);
  }
}
