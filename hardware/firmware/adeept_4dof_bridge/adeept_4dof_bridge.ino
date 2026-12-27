/*
 * Adeept 4-DOF Robotic Arm — USB Serial Bridge & Onboard Potentiometer Teleop
 * ===========================================================================
 * Hardware: Adeept Arm Drive Board (Arduino UNO / ATmega328P compatible)
 * Servos (Adeept AD002 open-loop PWM):
 *   D9 -> Joint 0: base_yaw       (Servo1)
 *   D6 -> Joint 1: shoulder_pitch (Servo2)
 *   D5 -> Joint 2: elbow_pitch    (Servo3)
 *   D3 -> Joint 3: gripper        (Servo4)
 *
 * Onboard Potentiometer Knobs (built-in teleoperation console):
 *   A0 -> Joint 0 (base_yaw)
 *   A1 -> Joint 1 (shoulder_pitch)
 *   A2 -> Joint 2 (elbow_pitch)
 *   A3 -> Joint 3 (gripper)
 *
 * Serial Protocol (115200 baud, newline-terminated ASCII):
 *   Host -> Arduino:
 *     P                      -> Ping (replies: PONG,ADEEPT4DOF)
 *     M,S                    -> Switch to SERIAL control mode (Python/VLA commands)
 *     M,T                    -> Switch to TELEOP mode (onboard pots A0-A3 drive servos)
 *     G,d0,d1,d2,d3          -> Set goal angles in degrees [0..180] (SERIAL mode)
 *     H                      -> Smoothly move to safe HOME pose
 *     Q                      -> Query state (replies: S,c0,c1,c2,c3,p0,p1,p2,p3)
 *
 * Safety Features:
 *   - Hardware-enforced degree clamping per joint
 *   - Smooth per-tick slew rate limiting (prevents acrylic stress & battery brownouts)
 *   - EMA low-pass filtering on potentiometer ADC reads to remove analog jitter
 */

#include <Servo.h>

static const uint8_t NUM_JOINTS = 4;

// Adeept Arm Drive Board servo pins (matching manual & README)
static const uint8_t SERVO_PINS[NUM_JOINTS] = {9, 6, 5, 3};

// Adeept Arm Drive Board onboard potentiometer analog pins
static const uint8_t POT_PINS[NUM_JOINTS] = {A0, A1, A2, A3};

// Safe default mechanical limits (degrees) — fine-tune in hardware/calibration.json too
static const float DEG_MIN[NUM_JOINTS]  = {10.0f, 25.0f, 25.0f, 35.0f};
static const float DEG_MAX[NUM_JOINTS]  = {170.0f, 155.0f, 155.0f, 145.0f};
static const float HOME_DEG[NUM_JOINTS] = {90.0f, 90.0f, 90.0f, 120.0f};

// Smooth motion loop timing: 50 Hz internal servo update (20 ms tick)
static const unsigned long TICK_MS = 20;
// Max 3.0 deg per 20 ms tick = 150 deg/sec (smooth, safe for AD002 servos + acrylic)
static const float MAX_DEG_PER_TICK = 3.0f;
// Exponential moving average factor for analog pots (lower = smoother)
static const float POT_EMA_ALPHA = 0.22f;

enum ControlMode {
  MODE_SERIAL = 0,
  MODE_TELEOP = 1
};

Servo servos[NUM_JOINTS];
ControlMode mode = MODE_SERIAL;

float curDeg[NUM_JOINTS];
float goalDeg[NUM_JOINTS];
float potFiltered[NUM_JOINTS];

unsigned long lastTickMs = 0;
char rxBuf[96];
uint8_t rxLen = 0;

float clampDeg(uint8_t idx, float deg) {
  if (deg < DEG_MIN[idx]) return DEG_MIN[idx];
  if (deg > DEG_MAX[idx]) return DEG_MAX[idx];
  return deg;
}

void sendStateLine() {
  // Format: S,c0,c1,c2,c3,p0,p1,p2,p3
  Serial.print("S");
  for (uint8_t i = 0; i < NUM_JOINTS; i++) {
    Serial.print(",");
    Serial.print(curDeg[i], 2);
  }
  for (uint8_t i = 0; i < NUM_JOINTS; i++) {
    Serial.print(",");
    Serial.print((int)potFiltered[i]);
  }
  Serial.println();
}

void handleCommand(char* line) {
  // Trim leading spaces
  while (*line == ' ' || *line == '\r' || *line == '\n') line++;
  if (*line == '\0') return;

  if (line[0] == 'P') {
    Serial.println("PONG,ADEEPT4DOF");
    return;
  }

  if (line[0] == 'Q') {
    sendStateLine();
    return;
  }

  if (line[0] == 'H') {
    mode = MODE_SERIAL;
    for (uint8_t i = 0; i < NUM_JOINTS; i++) {
      goalDeg[i] = HOME_DEG[i];
    }
    Serial.println("OK,HOME");
    return;
  }

  if (line[0] == 'M' && line[1] == ',') {
    if (line[2] == 'T') {
      mode = MODE_TELEOP;
      Serial.println("OK,MODE,TELEOP");
    } else if (line[2] == 'S') {
      mode = MODE_SERIAL;
      // Hold current pose seamlessly when leaving teleop
      for (uint8_t i = 0; i < NUM_JOINTS; i++) {
        goalDeg[i] = curDeg[i];
      }
      Serial.println("OK,MODE,SERIAL");
    } else {
      Serial.println("ERR,BAD_MODE");
    }
    return;
  }

  if (line[0] == 'G' && line[1] == ',') {
    // Parse G,d0,d1,d2,d3
    float parsed[NUM_JOINTS];
    char* tok = strtok(line + 2, ",");
    uint8_t count = 0;
    while (tok != NULL && count < NUM_JOINTS) {
      parsed[count++] = atof(tok);
      tok = strtok(NULL, ",");
    }
    if (count != NUM_JOINTS) {
      Serial.println("ERR,BAD_GOAL_ARGS");
      return;
    }
    mode = MODE_SERIAL;
    for (uint8_t i = 0; i < NUM_JOINTS; i++) {
      goalDeg[i] = clampDeg(i, parsed[i]);
    }
    sendStateLine();
    return;
  }

  Serial.println("ERR,UNKNOWN_CMD");
}

void pollSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      rxBuf[rxLen] = '\0';
      handleCommand(rxBuf);
      rxLen = 0;
    } else if (c != '\r') {
      if (rxLen < sizeof(rxBuf) - 1) {
        rxBuf[rxLen++] = c;
      } else {
        rxLen = 0;  // Reset on overflow
      }
    }
  }
}

void setup() {
  Serial.begin(115200);
  for (uint8_t i = 0; i < NUM_JOINTS; i++) {
    curDeg[i] = HOME_DEG[i];
    goalDeg[i] = HOME_DEG[i];
    potFiltered[i] = (float)analogRead(POT_PINS[i]);
    servos[i].attach(SERVO_PINS[i]);
    servos[i].write((int)round(curDeg[i]));
  }
  lastTickMs = millis();
  Serial.println("READY,ADEEPT4DOF");
}

void loop() {
  pollSerial();

  unsigned long now = millis();
  if (now - lastTickMs < TICK_MS) {
    return;
  }
  lastTickMs = now;

  // Always update EMA-filtered potentiometer readings (useful for Q telemetry & teleop)
  for (uint8_t i = 0; i < NUM_JOINTS; i++) {
    float raw = (float)analogRead(POT_PINS[i]);
    potFiltered[i] = POT_EMA_ALPHA * raw + (1.0f - POT_EMA_ALPHA) * potFiltered[i];
    if (mode == MODE_TELEOP) {
      float mapped = DEG_MIN[i] + (potFiltered[i] / 1023.0f) * (DEG_MAX[i] - DEG_MIN[i]);
      goalDeg[i] = clampDeg(i, mapped);
    }
  }

  // Smooth slew-rate step toward goalDeg for all 4 servos
  for (uint8_t i = 0; i < NUM_JOINTS; i++) {
    float diff = goalDeg[i] - curDeg[i];
    if (diff > MAX_DEG_PER_TICK) {
      curDeg[i] += MAX_DEG_PER_TICK;
    } else if (diff < -MAX_DEG_PER_TICK) {
      curDeg[i] -= MAX_DEG_PER_TICK;
    } else {
      curDeg[i] = goalDeg[i];
    }
    servos[i].write((int)round(curDeg[i]));
  }
}
