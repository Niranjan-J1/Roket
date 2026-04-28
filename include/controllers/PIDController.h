#pragma once
#include "controllers/IController.h"

// A single PID loop — one axis of control
// The rocket needs two: one for vertical velocity, one for angle
struct PIDLoop
{
    float kp;               // proportional gain
    float ki;               // integral gain
    float kd;               // derivative gain

    float integral;         // accumulated error
    float previousError;    // error from last frame
    float filteredDerivative; // low-pass filtered derivative

    float outputMin;        // clamp output to this range
    float outputMax;
    float integralMax;      // anti-windup clamp on integral term

    float filterAlpha;      // derivative low-pass filter coefficient 0-1
                            // 1.0 = no filtering, 0.0 = infinite smoothing

    PIDLoop(float kp, float ki, float kd,
            float outMin, float outMax,
            float integralMax, float filterAlpha);

    float update(float setpoint, float measurement, float dt);
    void  reset();
};

class PIDController : public IController
{
public:
    PIDController();

    ControlCommand update(const RocketState& state, float dt) override;
    void           reset() override;
    const char*    getName() const override { return "PID"; }

    // ── Tunable gains — exposed directly to UI sliders ────────────────────
    // Altitude / vertical velocity loop
    float targetAltitude;       // metres — where we want to hover/land
    float targetVerticalVelocity; // m/s — desired descent rate

    PIDLoop altitudeLoop;       // controls throttle via vertical velocity error
    PIDLoop angleLoop;          // controls gimbal via angle error
    PIDLoop lateralLoop;        // controls angle setpoint via lateral position error

private:
    // Cascade control architecture:
    // Outer loop: lateral position error → desired angle
    // Inner loop: angle error            → gimbal command
    // Vertical:   altitude error         → throttle command
    float computeThrottle(const RocketState& state, float dt);
    float computeGimbal(const RocketState& state, float dt);
};