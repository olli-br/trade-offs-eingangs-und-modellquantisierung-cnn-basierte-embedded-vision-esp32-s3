// =============================================================================
// Bachelorarbeit | Embedded Vision auf dem ESP32-S3
// =============================================================================
//
// Arbeit:
//   Systematische Analyse der Trade-offs zwischen Eingangs- und
//   Modellquantisierung in einer CNN-basierten Embedded-Vision-Pipeline
//   auf einem ESP32-S3-Mikrocontroller
//
// Teilbereich:
//   Datenerfassung
//
// Projektpfad:
//   02_Datenerfassung/firmware/uno_r4_controller/uno_r4_controller.ino
//
// Autor:    Oliver Braun
// GitHub:   https://github.com/olli-br
// Webseite: http://olli-br.de
// Jahr:     2026
//
// Copyright (c) 2026 Oliver Braun
// SPDX-License-Identifier: MIT
// Lizenztext: LICENSE im Hauptordner des Repositorys
// =============================================================================



#include <Servo.h>
// Board: Arduino UNO R4 WiFi
// USB-Serial: 115200 Baud
constexpr int LED1_PIN = 3;
constexpr int LED2_PIN = 5;
constexpr int LED3_PIN = 6;
constexpr int LED4_PIN = 10;
constexpr int SERVO_PIN = 9;
constexpr int LED_PINS[4] = {LED1_PIN, LED2_PIN, LED3_PIN, LED4_PIN};
constexpr float GEAR_RATIO = 50.0f / 20.0f;   
constexpr float CALIBRATION_FACTOR = 1.02f;
constexpr float TABLE_SPEED_DEG_PER_SEC = 25.0f;
constexpr unsigned long UPDATE_MS = 15;
constexpr unsigned long FINAL_SETTLE_MS = 350;

Servo tableServo;
float currentTableAngle = 0.0f;
bool currentLedActive[4] = {false, false, false, false};
int currentLedPercent = 0;

float clampFloat(float v, float lo, float hi) {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

int clampInt(int v, int lo, int hi) {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

float smoothStep(float t) {
  t = clampFloat(t, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

float tableToServo(float tableAngle) {
  tableAngle = clampFloat(tableAngle, 0.0f, 360.0f);
  float servoAngle = (tableAngle / GEAR_RATIO) * CALIBRATION_FACTOR;
  return clampFloat(servoAngle, 0.0f, 180.0f);
}

void writeTableAngle(float angle) {
  tableServo.write((int)round(tableToServo(angle)));
}

void allLedsOff() {
  for (int i = 0; i < 4; ++i) {
    analogWrite(LED_PINS[i], 0);
    currentLedActive[i] = false;
  }
  currentLedPercent = 0;
}

int percentToPwm(int percent) {
  percent = clampInt(percent, 0, 100);
  return map(percent, 0, 100, 0, 255);
}

void setLedMask(bool active[4], int percent) {
  const int pwm = percentToPwm(percent);
  for (int i = 0; i < 4; ++i) {
    currentLedActive[i] = active[i];
    analogWrite(LED_PINS[i], active[i] ? pwm : 0);
  }
  currentLedPercent = percent;
}

void moveTableBlocking(float target) {
  target = clampFloat(target, 0.0f, 360.0f);
  const float start = currentTableAngle;
  const float distance = fabs(target - start);
  if (distance < 0.05f) {
    currentTableAngle = target;
    writeTableAngle(target);
    delay(FINAL_SETTLE_MS);
    return;
  }
  const unsigned long durationMs = (unsigned long)((distance / TABLE_SPEED_DEG_PER_SEC) * 1000.0f);
  const unsigned long startMs = millis();
  while (true) {
    const unsigned long elapsed = millis() - startMs;
    float t = durationMs > 0 ? (float)elapsed / (float)durationMs : 1.0f;
    if (t >= 1.0f) break;
    const float eased = smoothStep(t);
    const float angle = start + (target - start) * eased;
    writeTableAngle(angle);
    delay(UPDATE_MS);
  }
  currentTableAngle = target;
  writeTableAngle(target);
  delay(FINAL_SETTLE_MS);
}
bool parseLedList(String text, bool active[4]) {
  for (int i = 0; i < 4; ++i) active[i] = false;
  text.trim();
  if (text.length() == 0) return false;
  int start = 0;
  while (start < text.length()) {
    int comma = text.indexOf(',', start);
    String token = comma >= 0 ? text.substring(start, comma) : text.substring(start);
    token.trim();
    int led = token.toInt();
    if (led < 1 || led > 4) return false;
    active[led - 1] = true;
    if (comma < 0) break;
    start = comma + 1;
  }
  return true;
}

void processCommand(String cmd) {
  cmd.trim();
  if (cmd == "PING") {
    Serial.println("OK PING UNO_R4_DATASET_CONTROLLER");
    return;
  }
  if (cmd == "STATUS") {
    Serial.print("OK STATUS angle=");
    Serial.print(currentTableAngle, 1);
    Serial.print(" speed=");
    Serial.print(TABLE_SPEED_DEG_PER_SEC, 1);
    Serial.print(" calibration=");
    Serial.print(CALIBRATION_FACTOR, 3);
    Serial.print(" gear=");
    Serial.print(GEAR_RATIO, 3);
    Serial.print(" led_pins=3,5,6,10");
    Serial.print(" servo_pin=");
    Serial.print(SERVO_PIN);
    Serial.print(" leds=");
    bool anyLed = false;
    for (int i = 0; i < 4; ++i) {
      if (currentLedActive[i]) {
        if (anyLed) Serial.print(",");
        Serial.print(i + 1);
        anyLed = true;
      }
    }
    if (!anyLed) Serial.print("off");
    Serial.print(" pwm=");
    Serial.println(currentLedPercent);
    return;
  }
  if (cmd == "LEDS_OFF") {
    allLedsOff();
    Serial.println("OK LEDS_OFF");
    return;
  }
  if (cmd.startsWith("ANGLE ")) {
    float angle = cmd.substring(6).toFloat();
    if (angle < 0.0f || angle > 360.0f) {
      Serial.println("ERR ANGLE_RANGE");
      return;
    }
    allLedsOff();
    moveTableBlocking(angle);
    Serial.print("OK ANGLE table=");
    Serial.println(currentTableAngle, 1);
    return;
  }
  if (cmd.startsWith("LEDS ")) {
    String rest = cmd.substring(5);
    rest.trim();
    int space = rest.lastIndexOf(' ');
    if (space <= 0) {
      Serial.println("ERR LEDS_FORMAT");
      return;
    }
    String listText = rest.substring(0, space);
    String pwmText = rest.substring(space + 1);
    int percent = pwmText.toInt();
    if (percent < 0 || percent > 100) {
      Serial.println("ERR LEDS_PERCENT");
      return;
    }
    bool active[4];
    if (!parseLedList(listText, active)) {
      Serial.println("ERR LEDS_CHANNELS");
      return;
    }
    setLedMask(active, percent);
    Serial.print("OK LEDS channels=");
    Serial.print(listText);
    Serial.print(" percent=");
    Serial.println(percent);
    return;
  }
  if (cmd.length() > 0) {
    Serial.print("ERR UNKNOWN_COMMAND ");
    Serial.println(cmd);
  }
}

void setup() {
  Serial.begin(115200);
  delay(300);
  for (int i = 0; i < 4; ++i) {
    pinMode(LED_PINS[i], OUTPUT);
  }
  allLedsOff();
  tableServo.attach(SERVO_PIN);
  writeTableAngle(0.0f);
  delay(500);
  Serial.println("READY UNO_R4_DATASET_CONTROLLER");
  Serial.println("OK PING UNO_R4_DATASET_CONTROLLER");
}

void loop() {
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    processCommand(cmd);
  }
}