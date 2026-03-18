/*************************************************
 * PID Motor Control with L298N
 * Python GUI Compatible
 * Active-LOW Relay
 * ACS712 using Rob Tillaart Library
 * ±1% Deadband Power Gating with Hysteresis
 * Inrush-Current Protected
 * Fixed: Relay stays on long enough to reach setpoint
 *************************************************/

#include "ACS712.h"

// ---------- L298N Pins ----------
#define ENA_PIN 9
#define IN1_PIN 10
#define IN2_PIN 11

// ---------- Relay (ACTIVE-LOW) ----------
#define RELAY_PIN 7
#define RELAY_ON  HIGH  // Active LOW relay: HIGH = off
#define RELAY_OFF   LOW   // Active LOW relay: LOW = on

// ---------- ACS712 ----------
#define ACS_PIN A1
// 5A  -> 185
// 20A -> 100
// 30A -> 66
ACS712 ACS(ACS_PIN, 5.0, 1023, 66);   // ACS712-30A

// ---------- Deadband and Hysteresis ----------
#define DEAD_BAND_PERCENT 1.0    // ±1% tight band for turning off
#define HYSTERESIS_PERCENT 3.0   // ±3% wider band for turning back on
const unsigned long MIN_RELAY_ON_TIME = 2000;  // 2 seconds minimum on time
const unsigned long STARTUP_IGNORE_TIME = 1000; // Ignore deadband for 1s after setpoint

// ---------- PID Gains ----------
double Kp = 0.4;
double Ki = 0.0;
double Kd = 0.005;

// ---------- PID Variables ----------
double setpoint = 0.0;
double input = 0.0;
double output = 0.0;

double error = 0.0;
double lastError = 0.0;
double integral = 0.0;

// ---------- Timing ----------
unsigned long lastTime = 0;
unsigned long lastSetpointTime = 0;
unsigned long relayTurnedOnAt = 0;

// ---------- Limits ----------
const double OUTPUT_LIMIT = 255.0;
const double INTEGRAL_MIN = -300.0;
const double INTEGRAL_MAX =  300.0;

// ---------- Current Protection ----------
const double CURRENT_LIMIT_A = 2.0;        // Adjust later
const unsigned long INRUSH_IGNORE_MS = 300;

bool motorEnabled = false;
bool faultActive = false;
bool withinDeadband = false;

// ---------- Helper: Check if within band with hysteresis ----------
bool isWithinHysteresis(double value, double sp) {
  if (sp <= 0) return false;
  
  if (withinDeadband) {
    // When already within band, use wider hysteresis to prevent rapid toggling
    double tol = (HYSTERESIS_PERCENT / 100.0) * sp;
    return (value >= (sp - tol)) && (value <= (sp + tol));
  } else {
    // When outside band, use tight deadband to turn off precisely
    double tol = (DEAD_BAND_PERCENT / 100.0) * sp;
    return (value >= (sp - tol)) && (value <= (sp + tol));
  }
}

// ---------- Enable Motor ----------
void enableMotor() {
  if (!motorEnabled) {
    digitalWrite(RELAY_PIN, RELAY_ON);
    relayTurnedOnAt = millis();
    motorEnabled = true;
    faultActive = false;
    Serial.println("Motor ON");
  }
}

// ---------- Disable Motor ----------
void disableMotor() {
  if (motorEnabled) {
    digitalWrite(RELAY_PIN, RELAY_OFF);
    analogWrite(ENA_PIN, 0);
    motorEnabled = false;
    Serial.println("Motor OFF");
  }
}

// ---------- Motor Drive ----------
void driveMotor(double control) {
  if (!motorEnabled || faultActive) {
    analogWrite(ENA_PIN, 0);
    return;
  }

  int pwm = constrain(abs(control), 0, OUTPUT_LIMIT);

  if (control > 0) {
    digitalWrite(IN1_PIN, HIGH);
    digitalWrite(IN2_PIN, LOW);
    analogWrite(ENA_PIN, pwm);
  }
  else if (control < 0) {
    digitalWrite(IN1_PIN, LOW);
    digitalWrite(IN2_PIN, HIGH);
    analogWrite(ENA_PIN, pwm);
  }
  else {
    analogWrite(ENA_PIN, 0);
  }
}

// ---------- Setup ----------
void setup() {
  pinMode(ENA_PIN, OUTPUT);
  pinMode(IN1_PIN, OUTPUT);
  pinMode(IN2_PIN, OUTPUT);
  pinMode(RELAY_PIN, OUTPUT);

  // Initial state: everything off
  analogWrite(ENA_PIN, 0);
  digitalWrite(IN1_PIN, LOW);
  digitalWrite(IN2_PIN, LOW);
  digitalWrite(RELAY_PIN, RELAY_OFF);  // Relay off (HIGH for active-low)

  Serial.begin(9600);
  delay(2000);

  // ===== ACS712 CALIBRATION =====
  // Motor supply ON, relay OFF, no load
  ACS.autoMidPoint();
  Serial.println("ACS712 calibrated");
  Serial.println("Ready for commands");
}

// ---------- Main Loop ----------
void loop() {
  // ===== SERIAL COMMANDS (Python GUI) =====
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();

    if (cmd.startsWith("PID,")) {
      int a = cmd.indexOf(',') + 1;
      int b = cmd.indexOf(',', a);
      int c = cmd.indexOf(',', b + 1);
      if (a > 0 && b > a && c > b) {
        Kp = cmd.substring(a, b).toFloat();
        Ki = cmd.substring(b + 1, c).toFloat();
        Kd = cmd.substring(c + 1).toFloat();
        Serial.print("PID updated: Kp=");
        Serial.print(Kp);
        Serial.print(" Ki=");
        Serial.print(Ki);
        Serial.print(" Kd=");
        Serial.println(Kd);
      }
    }
    else if (cmd.startsWith("SET,")) {
      setpoint = cmd.substring(cmd.indexOf(',') + 1).toFloat();
      lastSetpointTime = millis();
      withinDeadband = false;  // Reset deadband state
      enableMotor();
      Serial.print("Setpoint set to: ");
      Serial.println(setpoint);
    }
  }

  // ===== CURRENT PROTECTION =====
  if (motorEnabled && !faultActive) {
    // Skip current check during inrush
    if (millis() - relayTurnedOnAt > INRUSH_IGNORE_MS) {
      double currentA = abs(ACS.mA_DC()) / 1000.0;
      if (currentA > CURRENT_LIMIT_A) {
        faultActive = true;
        disableMotor();
        Serial.print("Overcurrent fault: ");
        Serial.println(currentA);
      }
    }
  }

  // ===== LOAD CELL READ (Calibrated polynomial) =====
  int raw = analogRead(A0);
  // Calibration polynomial for load cell
  input = 0.006 * raw * raw
        + 24.521 * raw
        - 2319.569;

  // ===== DEAD BAND RELAY CONTROL with HYSTERESIS =====
  if (setpoint > 0 && motorEnabled) {
    // Skip deadband check during startup to allow motor to reach target
    if (millis() - lastSetpointTime > STARTUP_IGNORE_TIME) {
      
      // Also ensure minimum on time
      if (millis() - relayTurnedOnAt > MIN_RELAY_ON_TIME) {
        
        bool nowWithin = isWithinHysteresis(input, setpoint);
        
        // State transition logic
        if (nowWithin && !withinDeadband) {
          // Just entered the deadband - turn motor off
          disableMotor();
          withinDeadband = true;
          Serial.println("Target reached, motor off");
        }
        else if (!nowWithin && withinDeadband) {
          // Left the deadband - turn motor back on
          enableMotor();
          withinDeadband = false;
          Serial.println("Left target zone, motor on");
        }
      }
    }
  }

  // ===== PID TIMING =====
  unsigned long now = millis();
  double dt = (now - lastTime) / 1000.0;
  if (dt <= 0) dt = 0.001;

  // ===== PID COMPUTATION (only runs when motor is enabled) =====
  if (motorEnabled && !faultActive) {
    error = setpoint - input;

    // Anti-windup
    if (!((output >= OUTPUT_LIMIT && error > 0) ||
          (output <= -OUTPUT_LIMIT && error < 0))) {
      integral += error * dt;
    }

    integral = constrain(integral, INTEGRAL_MIN, INTEGRAL_MAX);
    double derivative = (error - lastError) / dt;

    output = Kp * error + Ki * integral + Kd * derivative;
    output = constrain(output, -OUTPUT_LIMIT, OUTPUT_LIMIT);

    // Drive motor with computed output
    driveMotor(output);
  } else {
    // Motor disabled or fault - ensure output is zero
    output = 0;
    driveMotor(0);
  }

  // ===== SERIAL OUTPUT (CSV for Python GUI) =====
  Serial.print(input);
  Serial.print(",");
  Serial.println(output);

  lastError = error;
  lastTime = now;

  delay(5);  // 200Hz loop
}
