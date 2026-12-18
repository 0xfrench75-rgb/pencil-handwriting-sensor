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
//           The gyro values are sent raw, offset included; the host removes the offset
//           using the still moments (see simulation/sim.py remove_gyro_bias).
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
constexpr uint32_t PEN_HOLD_MS = 40;  // keep "pen down" through 40 ms gaps in the scratch

// Stillness. The LSM6DS3TR-C's gyro reads up to about +-10 dps when not turning (its
// zero-rate offset), so comparing the raw rate to a fixed threshold could miss every still
// moment. Instead the firmware tests how much the readings vary over the last 100 ms, which the
// offset doesn't change, and learns the offset itself during still moments.
constexpr float STILL_GYRO_SD_DPS = 0.5f;  // gyro noise is ~0.07 dps rms, writing is far above
constexpr float STILL_ACC_SD_G = 0.01f;
constexpr float STILL_GYRO_DPS = 3.0f;     // after the learned offset is removed
constexpr int STILL_WINDOW = 10;           // samples (100 ms) the variance is measured over
constexpr float BIAS_ALPHA = 0.02f;        // offset learning rate while still

// LSM6DS3TR-C registers used for the burst read.
constexpr uint8_t REG_CTRL3_C = 0x12;
constexpr uint8_t CTRL3_C_BDU_IF_INC = 0x44;  // block data update + address auto-increment
constexpr uint8_t REG_OUTX_L_G = 0x22;        // gx, gy, gz, ax, ay, az follow (12 bytes)

LSM6DS3 imu(I2C_MODE, 0x6A);

BLEService uartService("6E400001-B5A3-F393-E0A9-E50E24DCCA9E");
BLECharacteristic rxChar("6E400002-B5A3-F393-E0A9-E50E24DCCA9E", BLEWrite | BLEWriteWithoutResponse, 20);
BLECharacteristic txChar("6E400003-B5A3-F393-E0A9-E50E24DCCA9E", BLENotify, 16);
BLEService batteryService("180F");
BLEUnsignedCharCharacteristic batteryLevel("2A19", BLERead | BLENotify);

// Filled by the PDM interrupt, drained once per IMU sample.
// The PDM library calls onPdmData once per full buffer, so the buffer size sets how often
// a new microphone level exists: 320 bytes = 160 samples = 10 ms at 16 kHz, one level per
// 100 Hz IMU sample. (1024 bytes gave a level only every 32 ms, so 2 of 3 packets had none.)
constexpr int PDM_BUFFER_BYTES = 320;
short pdmBuf[PDM_BUFFER_BYTES];  // room for twice the buffer, in case a callback runs late
volatile float micEnergySum = 0;
volatile uint32_t micCount = 0;
volatile short micLast = 0;

float micFloorDb = NAN;
float micLastDb = NAN;  // last valid level, sent when a sample has no fresh audio
bool penDown = false;
uint32_t lastLoudMs = 0;
bool streaming = true;
uint8_t seq = 0;
uint32_t nextSampleUs = 0;
uint32_t lastBatteryMs = 0;

// Last STILL_WINDOW samples, for the stillness test.
float gyroWin[STILL_WINDOW][3];
float accWin[STILL_WINDOW];
int winPos = 0, winFill = 0;
float gyroBias[3] = {0, 0, 0};
bool biasKnown = false;

// Adds a sample to the window, learns the gyro offset while still, returns the still flag.
bool updateStill(const float gDps[3], float accG) {
  for (int i = 0; i < 3; i++) gyroWin[winPos][i] = gDps[i];
  accWin[winPos] = accG;
  winPos = (winPos + 1) % STILL_WINDOW;
  if (winFill < STILL_WINDOW) winFill++;
  if (winFill < STILL_WINDOW) return false;

  float gMean[3] = {0, 0, 0}, aMean = 0;
  for (int k = 0; k < STILL_WINDOW; k++) {
    for (int i = 0; i < 3; i++) gMean[i] += gyroWin[k][i];
    aMean += accWin[k];
  }
  for (int i = 0; i < 3; i++) gMean[i] /= STILL_WINDOW;
  aMean /= STILL_WINDOW;
  float gVar = 0, aVar = 0;
  for (int k = 0; k < STILL_WINDOW; k++) {
    for (int i = 0; i < 3; i++) gVar += sq(gyroWin[k][i] - gMean[i]);
    aVar += sq(accWin[k] - aMean);
  }
  gVar /= STILL_WINDOW;
  aVar /= STILL_WINDOW;

  bool quiet = sqrtf(gVar) < STILL_GYRO_SD_DPS && sqrtf(aVar) < STILL_ACC_SD_G;
  if (quiet) {
    for (int i = 0; i < 3; i++) {
      if (!biasKnown) gyroBias[i] = gMean[i];
      else gyroBias[i] += BIAS_ALPHA * (gMean[i] - gyroBias[i]);
    }
    biasKnown = true;
  }
  float rate = 0;
  for (int i = 0; i < 3; i++) rate += sq(gDps[i] - gyroBias[i]);
  // A slow steady turn varies little too, so the offset-corrected rate must also be small.
  return quiet && sqrtf(rate) < STILL_GYRO_DPS;
}

// Reads gyro and accelerometer in one I2C transaction, so all six values come from the
// same sample (six separate reads could straddle a sensor update).
bool readImu(int16_t a[3], int16_t g[3]) {
  uint8_t b[12];
  if (imu.readRegisterRegion(b, REG_OUTX_L_G, sizeof(b)) != 0) return false;
  for (int i = 0; i < 3; i++) {
    g[i] = (int16_t)(b[2 * i] | (b[2 * i + 1] << 8));
    a[i] = (int16_t)(b[6 + 2 * i] | (b[6 + 2 * i + 1] << 8));
  }
  return true;
}

void onPdmData() {
  int bytes = PDM.available();
  if (bytes > (int)sizeof(pdmBuf)) bytes = sizeof(pdmBuf);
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

// Tracks the quiet level: drops instantly to quieter readings, and creeps up slowly only
// while the pen is up, so a long stretch of writing never becomes the new floor.
void updatePen(float db) {
  if (isnan(db)) return;
  micLastDb = db;
  if (isnan(micFloorDb) || db < micFloorDb) micFloorDb = db;
  else if (!penDown) micFloorDb += 0.002f * (db - micFloorDb);

  float above = db - micFloorDb;
  uint32_t now = millis();
  if (above > PEN_ON_DB) {
    penDown = true;
    lastLoudMs = now;
  } else if (above >= PEN_OFF_DB) {
    if (penDown) lastLoudMs = now;  // between the thresholds: stay down
  } else if (penDown && now - lastLoudMs > PEN_HOLD_MS) {
    penDown = false;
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

// A new connection always starts streaming, even if the last one paused it with 'P'.
void onConnect(BLEDevice central) {
  streaming = true;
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
  imu.writeRegister(REG_CTRL3_C, CTRL3_C_BDU_IF_INC);

  PDM.onReceive(onPdmData);
  PDM.setBufferSize(PDM_BUFFER_BYTES);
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
  BLE.setEventHandler(BLEConnected, onConnect);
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

  int16_t a[3], g[3];
  if (!readImu(a, g)) {  // skip this sample; bumping seq makes the host record it as lost
    seq++;
    return;
  }
  int16_t ax = a[0], ay = a[1], az = a[2];
  int16_t gx = g[0], gy = g[1], gz = g[2];
  float micDb = readMicDb();
  updatePen(micDb);

  float gDps[3] = {gx * GYR_LSB_DPS, gy * GYR_LSB_DPS, gz * GYR_LSB_DPS};
  float accG = sqrtf((float)ax * ax + (float)ay * ay + (float)az * az) * ACC_LSB_G;
  bool still = updateStill(gDps, accG);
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
  float level = isnan(micDb) ? micLastDb : micDb;
  float above = isnan(level) || isnan(micFloorDb) ? 0 : level - micFloorDb;
  pkt[15] = (uint8_t)constrain(above * 2.0f, 0.0f, 255.0f);
  txChar.writeValue(pkt, sizeof(pkt));
}
