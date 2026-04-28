#pragma once
#include "simulation/Rocket.h"

// The output of any controller — what it wants the rocket to do
struct ControlCommand
{
    float throttle;     // 0.0 to 1.0
    float gimbalAngle;  // radians, clamped by Rocket to maxGimbalAngle
};

// Abstract interface every controller must implement
// The simulation only ever talks to IController — never to concrete types
class IController
{
public:
    virtual ~IController() = default;

    // Called every frame with the current sensed rocket state
    // Returns the control command for this timestep
    virtual ControlCommand update(const RocketState& state, float dt) = 0;

    // Called when the simulation resets between episodes
    // Controllers must clear any internal state (integrators, history)
    virtual void reset() = 0;

    // Human-readable name shown in the UI
    virtual const char* getName() const = 0;
};