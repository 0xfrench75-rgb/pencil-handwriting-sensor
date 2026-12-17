// PencilCap firmware for Seeed XIAO nRF52840 Sense
//
// Board core : "Seeed nRF52 mbed-enabled Boards" -> "Seeed XIAO BLE Sense - nRF52840"
// Libraries  : ArduinoBLE, Seeed Arduino LSM6DS3 (PDM ships with the board core)
//
// Streams 100 Hz IMU + pen-on-paper + button data over BLE using the Nordic UART
// Service (NUS) UUIDs, so nRF Connect / Bluefruit Connect can also see it.
// One 16-byte notification per sample, which fits the default 20-byte BLE payload,
// so it works without MTU negotiation.
//
// Packet (little-endian):
//   [0]     0xA5 sync
//   [1]     sequence number (wraps at 256, use it to detect dropped samples)
//   [2..13] int16 ax, ay, az, gx, gy, gz  (raw; see ACC_LSB_G / GYR_LSB_DPS)
//   [14]    flags: bit0 pen on paper, bit1 pencil still, bit2 button held
//   [15]    microphone scratch level, 0.5 dB per step above the noise floor
//
// Commands written to the RX characteristic (one ASCII byte):
//   'P' pause streaming, 'R' resume, 'Z' re-learn the microphone noise floor

#include <ArduinoBLE.h>
#include <LSM6DS3.h>
#include <PDM.h>
#include <Wire.h>

constexpr float ACC_LSB_G = 0.122e-3f;   // +-4 g range
constexpr float GYR_LSB_DPS = 17.5e-3f;  // +-500 dps range
constexpr uint32_t SAMPLE_US = 10000;    // 100 Hz

constexpr int BUTTON_PIN = D1;  // tactile switch from D1 to GND (optional)

// Pen detection: the scratch of graphite on paper travels up the pencil as broadband
// noise. These thresholds are starting points; tune them with tools/record.py.
constexpr float PEN_ON_DB = 9.0f;
constexpr float PEN_OFF_DB = 5.0f;
constexpr int PEN_HOLD_SAMPLES = 4;  // keep "pen down" through 40 ms gaps in the scratch

constexpr float STILL_GYRO_DPS = 3.0f;
constexpr float STILL_ACC_G = 0.03f;

LSM6DS3 imu(I2C_MODE, 0x6A);

BLEService uartService("6E400001-B5A3-F393-E0A9-E50E24DCCA9E");
BLECharacteristic rxChar("6E400002-B5A3-F393-E0A9-E50E24DCCA9E", BLEWrite | BLEWriteWithoutResponse, 20);
BLECharacteristic txChar("6E400003-B5A3-F393-E0A9-E50E24DCCA9E", BLENotify, 16);
BLEService batteryService("180F");
BLEUnsignedCharCharacteristic batteryLevel("2A19", BLERead | BLENotify);

// Filled by the PDM interrupt, drained once per IMU sample.
short pdmBuf[512];
volatile float micEnergySum = 0;
volatile uint32_t micCount = 0;
volatile short micLast = 0;

float micFloorDb = NAN;
bool penDown = false;
int penHold = 0;
bool streaming = true;
uint8_t seq = 0;
uint32_t nextSampleUs = 0;
uint32_t lastBatteryMs = 0;

void onPdmData() {
  int bytes = PDM.available();
  PDM.read(pdmBuf, bytes);
  int n = bytes / 2;
  float sum = 0;
  short prev = micLast;
  for (int i = 0; i < n; i++) {
    float d = pdmBuf[i] - prev;  // first difference = cheap high-pass, drops hum and handling thumps
    sum += d * d;
    prev = pdmBuf[i];
  }
  micLast = prev;
  micEnergySum += sum;
  micCount += n;
}

float readMicDb() {
  noInterrupts();
  float sum = micEnergySum;
  uint32_t n = micCount;
  micEnergySum = 0;
  micCount = 0;
  interrupts();
  if (n == 0) return NAN;
  return 10.0f * log10f(sum / n + 1.0f);
}

// Tracks the quiet level: drops instantly to quieter readings, creeps up slowly so
// that writing (loud) never becomes the new floor.
void updatePen(float db) {
  if (isnan(db)) return;
  if (isnan(micFloorDb) || db < micFloorDb) micFloorDb = db;
  else micFloorDb += 0.002f * (db - micFloorDb);

  float above = db - micFloorDb;
  if (above > PEN_ON_DB) {
    penDown = true;
    penHold = PEN_HOLD_SAMPLES;
  } else if (above < PEN_OFF_DB) {
    if (penHold > 0) penHold--;
    else penDown = false;
  }
}

void setLed(bool r, bool g, bool b) {  // the XIAO RGB LED is active-low
  digitalWrite(LED_RED, r ? LOW : HIGH);
  digitalWrite(LED_GREEN, g ? LOW : HIGH);
  digitalWrite(LED_BLUE, b ? LOW : HIGH);
}

uint8_t readBatteryPercent() {
#if defined(PIN_VBAT)
  // VBAT goes through a 1M/510k divider to P0.31. P0.14 (PIN_VBAT_ENABLE) is kept LOW all
  // the time: driving it HIGH while charging can put more than 3.6 V on P0.31.
  analogReadResolution(12);
  float v = analogRead(PIN_VBAT) * (3.3f / 4095.0f) * (1510.0f / 510.0f);
  float pct = (v - 3.3f) / (4.2f - 3.3f) * 100.0f;
  return (uint8_t)constrain(pct, 0.0f, 100.0f);
#else
  return 100;
#endif
}

void handleCommands() {
  if (!rxChar.written()) return;
  uint8_t cmd;
  if (rxChar.readValue(&cmd, 1) != 1) return;
  if (cmd == 'P') streaming = false;
  else if (cmd == 'R') streaming = true;
  else if (cmd == 'Z') micFloorDb = NAN;
}

void putI16(uint8_t* p, int16_t v) {
  p[0] = v & 0xFF;
  p[1] = (v >> 8) & 0xFF;
}

void setup() {
  pinMode(LED_RED, OUTPUT);
  pinMode(LED_GREEN, OUTPUT);
  pinMode(LED_BLUE, OUTPUT);
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  setLed(true, false, false);
#if defined(PIN_VBAT_ENABLE)
  pinMode(PIN_VBAT_ENABLE, OUTPUT);
  digitalWrite(PIN_VBAT_ENABLE, LOW);
#endif

  imu.settings.accelRange = 4;
  imu.settings.accelSampleRate = 208;  // sampled at 100 Hz, so each read is fresh
  imu.settings.gyroRange = 500;
  imu.settings.gyroSampleRate = 208;
  if (imu.begin() != 0) {
    while (true) {  // IMU missing: fast red blink
      setLed(true, false, false);
      delay(100);
      setLed(false, false, false);
      delay(100);
    }
  }

  PDM.onReceive(onPdmData);
  PDM.setBufferSize(sizeof(pdmBuf));
  if (!PDM.begin(1, 16000)) {
    // Keep running without pen detection; flags bit0 stays 0.
  }

  if (!BLE.begin()) {
    while (true) {  // BLE failed: slow red blink
      setLed(true, false, false);
      delay(500);
      setLed(false, false, false);
      delay(500);
    }
  }
  BLE.setLocalName("PencilCap");
  BLE.setDeviceName("PencilCap");
  BLE.setConnectionInterval(6, 12);  // 7.5-15 ms, enough for 100 notifications/s
  uartService.addCharacteristic(rxChar);
  uartService.addCharacteristic(txChar);
  batteryService.addCharacteristic(batteryLevel);
  BLE.addService(uartService);
  BLE.addService(batteryService);
  batteryLevel.writeValue(readBatteryPercent());
  BLE.setAdvertisedService(uartService);
  BLE.advertise();

  nextSampleUs = micros();
}

void loop() {
  BLE.poll();
  bool connected = BLE.connected();

  if ((int32_t)(micros() - nextSampleUs) < 0) return;
  nextSampleUs += SAMPLE_US;
  if ((int32_t)(micros() - nextSampleUs) > 5 * (int32_t)SAMPLE_US) nextSampleUs = micros();  // don't burst after a long stall

  int16_t ax = imu.readRawAccelX(), ay = imu.readRawAccelY(), az = imu.readRawAccelZ();
  int16_t gx = imu.readRawGyroX(), gy = imu.readRawGyroY(), gz = imu.readRawGyroZ();
  float micDb = readMicDb();
  updatePen(micDb);

  float gyroDps = sqrtf((float)gx * gx + (float)gy * gy + (float)gz * gz) * GYR_LSB_DPS;
  float accG = sqrtf((float)ax * ax + (float)ay * ay + (float)az * az) * ACC_LSB_G;
  bool still = gyroDps < STILL_GYRO_DPS && fabsf(accG - 1.0f) < STILL_ACC_G;
  bool button = digitalRead(BUTTON_PIN) == LOW;

  if (!connected) {
    setLed(false, false, (millis() / 500) % 2);  // blue blink: advertising
    return;
  }
  setLed(penDown, !penDown, false);  // green: connected, red: pen on paper

  handleCommands();
  if (millis() - lastBatteryMs > 60000) {
    lastBatteryMs = millis();
    batteryLevel.writeValue(readBatteryPercent());
  }
  if (!streaming || !txChar.subscribed()) return;

  uint8_t pkt[16];
  pkt[0] = 0xA5;
  pkt[1] = seq++;
  putI16(pkt + 2, ax);
  putI16(pkt + 4, ay);
  putI16(pkt + 6, az);
  putI16(pkt + 8, gx);
  putI16(pkt + 10, gy);
  putI16(pkt + 12, gz);
  pkt[14] = (penDown ? 1 : 0) | (still ? 2 : 0) | (button ? 4 : 0);
  float above = isnan(micDb) || isnan(micFloorDb) ? 0 : micDb - micFloorDb;
  pkt[15] = (uint8_t)constrain(above * 2.0f, 0.0f, 255.0f);
  txChar.writeValue(pkt, sizeof(pkt));
}
