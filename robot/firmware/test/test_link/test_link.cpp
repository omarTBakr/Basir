#include <unity.h>

#include "basir_link.h"

using namespace basir;

void setUp() {}
void tearDown() {}

static bool feed_all(Decoder& d, const uint8_t* bytes, size_t n) {
  bool got = false;
  for (size_t i = 0; i < n; ++i) got = d.feed(bytes[i]) || got;
  return got;
}

void test_round_trip() {
  uint8_t payload[4];
  write_i16(payload, -500);
  write_i16(payload + 2, 1000);
  uint8_t out[40];
  size_t n = encode(kSpeed, payload, 4, out);
  TEST_ASSERT_EQUAL(8, n);
  Decoder d;
  TEST_ASSERT_TRUE(feed_all(d, out, n));
  TEST_ASSERT_EQUAL_HEX8(kSpeed, d.frame().cmd);
  TEST_ASSERT_EQUAL(-500, read_i16(d.frame().payload));
  TEST_ASSERT_EQUAL(1000, read_i16(d.frame().payload + 2));
}

void test_known_crc() {  // the Python side (basir_robot.base) must agree: crc8("123456789") = 0xF4
  const uint8_t check[] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
  TEST_ASSERT_EQUAL_HEX8(0xF4, crc8(check, 9));
}

void test_bad_crc_dropped_then_resyncs() {
  uint8_t out[40];
  size_t n = encode(kStop, nullptr, 0, out);
  out[n - 1] ^= 0xFF;
  Decoder d;
  TEST_ASSERT_FALSE(feed_all(d, out, n));
  TEST_ASSERT_EQUAL(1, d.errors());
  const uint8_t noise[] = {0x13, 0x00, 0x42};
  feed_all(d, noise, sizeof(noise));
  n = encode(kPing, nullptr, 0, out);
  TEST_ASSERT_TRUE(feed_all(d, out, n));
  TEST_ASSERT_EQUAL_HEX8(kPing, d.frame().cmd);
}

void test_watchdog_stops_after_300ms() {
  Drive drive(1000);  // no ramp limit, to see the watchdog alone
  drive.update(0, false);
  drive.command(800, 800, 0);
  drive.update(10, false);
  TEST_ASSERT_EQUAL(800, drive.left());
  drive.update(300, false);
  TEST_ASSERT_EQUAL(800, drive.left());
  drive.update(301, false);
  TEST_ASSERT_EQUAL(0, drive.left());
  TEST_ASSERT_TRUE(drive.watchdog_stopped());
}

void test_ramp_limits_acceleration() {
  Drive drive(4);
  drive.update(0, false);
  drive.command(1000, -1000, 0);
  drive.update(100, false);
  TEST_ASSERT_EQUAL(400, drive.left());
  TEST_ASSERT_EQUAL(-400, drive.right());
}

void test_estop_zeroes_at_once() {
  Drive drive(1000);
  drive.update(0, false);
  drive.command(900, 900, 0);
  drive.update(10, false);
  drive.update(20, true);
  TEST_ASSERT_EQUAL(0, drive.left());
  drive.update(30, false);  // released: stays stopped until a new command
  TEST_ASSERT_EQUAL(0, drive.left());
}

void test_speed_is_clamped() {
  Drive drive(10000);
  drive.update(0, false);
  drive.command(5000, -5000, 0);
  drive.update(1, false);
  TEST_ASSERT_EQUAL(kFull, drive.left());
  TEST_ASSERT_EQUAL(-kFull, drive.right());
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_round_trip);
  RUN_TEST(test_known_crc);
  RUN_TEST(test_bad_crc_dropped_then_resyncs);
  RUN_TEST(test_watchdog_stops_after_300ms);
  RUN_TEST(test_ramp_limits_acceleration);
  RUN_TEST(test_estop_zeroes_at_once);
  RUN_TEST(test_speed_is_clamped);
  return UNITY_END();
}
