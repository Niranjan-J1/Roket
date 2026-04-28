#pragma once
#include "Vec2.h"

// Represents the complete state of a rigid body at one instant in time
// RK4 needs to create temporary copies of this state to evaluate
// intermediate derivatives without modifying the actual body
struct RigidBodyState
{
    Vec2  position;
    Vec2  velocity;
    float angle;
    float angularVelocity;
};

// Represents the derivative of the state — the rate of change
// dPosition/dt        = velocity
// dVelocity/dt        = acceleration (F/m)
// dAngle/dt           = angularVelocity
// dAngularVelocity/dt = angularAcceleration (τ/I)
struct RigidBodyDerivative
{
    Vec2  dPosition;         // rate of change of position = velocity
    Vec2  dVelocity;         // rate of change of velocity = acceleration
    float dAngle;            // rate of change of angle = angularVelocity
    float dAngularVelocity;  // rate of change of angularVelocity = torque/inertia
};

class Integrator
{
public:
    // Euler integration — first order, one derivative sample
    // Fast, simple, unstable at large timesteps
    static RigidBodyState euler(
        const RigidBodyState&      state,
        const RigidBodyDerivative& derivative,
        float dt
    );

    // Runge-Kutta 4 — fourth order, four derivative samples
    // Accurate, stable, the standard for physics simulation
    // requiresa callback that evaluates the derivative at any given state
    static RigidBodyState rk4(
        const RigidBodyState& state,
        float dt,
        RigidBodyDerivative (*evaluateDerivative)(const RigidBodyState&, float, float)
    );

    // Utility — advance a state by a scaled derivative
    // Used internally by RK4 to compute intermediate states
    static RigidBodyState advanceState(
        const RigidBodyState&      state,
        const RigidBodyDerivative& derivative,
        float dt
    );

    // Utility — combine two derivatives with a weight
    // Used internally by RK4 for the weighted average
    static RigidBodyDerivative scaleDerivative(
        const RigidBodyDerivative& d,
        float scale
    );

    static RigidBodyDerivative addDerivatives(
        const RigidBodyDerivative& a,
        const RigidBodyDerivative& b
    );
};