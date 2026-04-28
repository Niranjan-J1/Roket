#include "controllers/PIDController.h"
#include <algorithm>
#include <cmath>

// ─── PIDLoop ──────────────────────────────────────────────────────────────────
PIDLoop::PIDLoop(float kp, float ki, float kd,
                 float outMin, float outMax,
                 float integralMax, float filterAlpha)
    : kp(kp), ki(ki), kd(kd)
    , integral(0.0f)
    , previousError(0.0f)
    , filteredDerivative(0.0f)
    , outputMin(outMin)
    , outputMax(outMax)
    , integralMax(integralMax)
    , filterAlpha(filterAlpha)
{
}

float PIDLoop::update(float setpoint, float measurement, float dt)
{
    if (dt <= 0.0f) return 0.0f;

    // ── Error ─────────────────────────────────────────────────────────────
    float error = setpoint - measurement;

    // ── Proportional ──────────────────────────────────────────────────────
    float proportional = kp * error;

    // ── Integral with anti-windup ─────────────────────────────────────────
    // Anti-windup: clamp the integral before it accumulates too much
    // Without this, if the rocket is far from target for a long time
    // the integral grows huge and causes massive overshoot when it finally
    // approaches the setpoint — the system oscillates wildly
    integral += error * dt;
    integral  = std::clamp(integral, -integralMax, integralMax);
    float integralTerm = ki * integral;

    // ── Derivative with low-pass filter ───────────────────────────────────
    // Raw derivative = (error - previousError) / dt
    // This amplifies any noise in the measurement — a tiny sensor jitter
    // becomes a huge spike when divided by a small dt
    // Solution: exponential moving average filter
    // filteredDerivative = alpha * rawDerivative + (1-alpha) * filteredDerivative
    // alpha near 1.0 = responsive but noisy
    // alpha near 0.0 = smooth but slow to respond
    float rawDerivative      = (error - previousError) / dt;
    filteredDerivative       = filterAlpha * rawDerivative
                             + (1.0f - filterAlpha) * filteredDerivative;
    float derivativeTerm     = kd * filteredDerivative;

    previousError = error;

    // ── Sum and clamp output ──────────────────────────────────────────────
    float output = proportional + integralTerm + derivativeTerm;
    return std::clamp(output, outputMin, outputMax);
}

void PIDLoop::reset()
{
    integral           = 0.0f;
    previousError      = 0.0f;
    filteredDerivative = 0.0f;
}

// ─── PIDController ────────────────────────────────────────────────────────────
PIDController::PIDController()
    : targetAltitude(0.0f)
    , targetVerticalVelocity(-2.0f)   // gentle 2 m/s descent by default
    // altitudeLoop: controls throttle
    // setpoint = desired vertical velocity, measurement = actual vertical velocity
    , altitudeLoop(
        1.2f,    // kp — strong proportional response to velocity error
        0.05f,   // ki — small integral to correct steady-state hover offset
        0.3f,    // kd — dampen oscillations around hover point
        0.0f,    // outputMin — throttle cannot be negative
        1.0f,    // outputMax — full throttle maximum
        2.0f,    // integralMax — prevent windup
        0.8f     // filterAlpha — moderate derivative filtering
    )
    // angleLoop: controls gimbal
    // setpoint = desired angle (from lateral loop), measurement = actual angle
    , angleLoop(
        2.5f,    // kp — aggressive angle correction
        0.01f,   // ki — very small, angle should not accumulate error
        0.8f,    // kd — heavy derivative to prevent oscillation
       -1.0f,    // outputMin — full left gimbal
        1.0f,    // outputMax — full right gimbal
        0.5f,    // integralMax
        0.7f     // filterAlpha
    )
    // lateralLoop: controls desired angle setpoint
    // setpoint = 0 lateral position (over the pad), measurement = x position
    , lateralLoop(
        0.02f,   // kp — gentle, large position errors → small angle commands
        0.001f,  // ki — very small integral
        0.1f,    // kd
       -0.3f,    // outputMin — max 0.3 rad tilt command (~17 degrees)
        0.3f,    // outputMax
        0.1f,    // integralMax
        0.9f     // filterAlpha
    )
{
}

// ─── Cascade Control Architecture ─────────────────────────────────────────────
//
// This is a three-loop cascade PID — a standard architecture in aerospace
//
// Loop 1 (outermost): Lateral position → desired angle
//   "I am 50m to the right of the pad, I should tilt left"
//
// Loop 2 (middle):    Desired angle → gimbal command
//   "I need to tilt left, deflect the nozzle right"
//
// Loop 3 (vertical):  Desired vertical velocity → throttle
//   "I am descending too fast, increase throttle"
//
// Each loop runs at the same rate but operates on different physical quantities
// The outer loop output becomes the inner loop setpoint — hence "cascade"
// This decouples lateral control from attitude control cleanly

ControlCommand PIDController::update(const RocketState& state, float dt)
{
    float throttle = computeThrottle(state, dt);
    float gimbal   = computeGimbal(state, dt);
    return { throttle, gimbal };
}

float PIDController::computeThrottle(const RocketState& state, float dt)
{
    // Desired vertical velocity depends on altitude
    // High up: descend at targetVerticalVelocity
    // Near ground: slow down further
    float desiredVY = targetVerticalVelocity;
    if (state.altitude < 20.0f)
    {
        // Linear interpolation: at 20m descend at targetVerticalVelocity
        // at 0m we want velocity = 0
        float t     = state.altitude / 20.0f;
        desiredVY   = targetVerticalVelocity * t;
    }

    // altitudeLoop: setpoint = desired vertical velocity
    //              measurement = actual vertical velocity
    float throttle = altitudeLoop.update(desiredVY, state.velocity.y, dt);

    // Gravity feedforward — add a base throttle to counteract gravity
    // Without this the integral has to wind up just to hover
    // With it the controller starts near the correct operating point
    // feedforward = mg / maxThrust — precomputed here as approximate value
    const float gravityFeedforward = 0.45f;
    throttle += gravityFeedforward;

    return std::clamp(throttle, 0.0f, 1.0f);
}

float PIDController::computeGimbal(const RocketState& state, float dt)
{
    // Outer loop: lateral position error → desired angle setpoint
    float desiredAngle = lateralLoop.update(
        0.0f,            // setpoint: be directly above the pad (x = 0)
        state.position.x, // measurement: current x position
        dt
    );

    // Inner loop: angle error → gimbal command
    float gimbal = angleLoop.update(
        desiredAngle,    // setpoint from outer loop
        state.angle,     // measurement: current body angle
        dt
    );

    return gimbal;
}

void PIDController::reset()
{
    altitudeLoop.reset();
    angleLoop.reset();
    lateralLoop.reset();
}