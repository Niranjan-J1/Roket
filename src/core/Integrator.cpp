#include "core/Integrator.h"

// ─── Euler ────────────────────────────────────────────────────────────────────
// The simplest possible integration scheme
// New state = old state + derivative * dt
// Error accumulates as O(dt) — halving the timestep halves the error
RigidBodyState Integrator::euler(
    const RigidBodyState&      state,
    const RigidBodyDerivative& derivative,
    float dt)
{
    RigidBodyState next;
    next.position        = state.position        + derivative.dPosition        * dt;
    next.velocity        = state.velocity        + derivative.dVelocity        * dt;
    next.angle           = state.angle           + derivative.dAngle           * dt;
    next.angularVelocity = state.angularVelocity + derivative.dAngularVelocity * dt;
    return next;
}

// ─── Advance State ────────────────────────────────────────────────────────────
// Moves a state forward by a scaled derivative
// Used by RK4 to compute the intermediate states k1 k2 k3 k4
RigidBodyState Integrator::advanceState(
    const RigidBodyState&      state,
    const RigidBodyDerivative& derivative,
    float dt)
{
    RigidBodyState advanced;
    advanced.position        = state.position        + derivative.dPosition        * dt;
    advanced.velocity        = state.velocity        + derivative.dVelocity        * dt;
    advanced.angle           = state.angle           + derivative.dAngle           * dt;
    advanced.angularVelocity = state.angularVelocity + derivative.dAngularVelocity * dt;
    return advanced;
}

// ─── Scale Derivative ─────────────────────────────────────────────────────────
RigidBodyDerivative Integrator::scaleDerivative(
    const RigidBodyDerivative& d,
    float scale)
{
    return {
        d.dPosition        * scale,
        d.dVelocity        * scale,
        d.dAngle           * scale,
        d.dAngularVelocity * scale
    };
}

// ─── Add Derivatives ──────────────────────────────────────────────────────────
RigidBodyDerivative Integrator::addDerivatives(
    const RigidBodyDerivative& a,
    const RigidBodyDerivative& b)
{
    return {
        a.dPosition        + b.dPosition,
        a.dVelocity        + b.dVelocity,
        a.dAngle           + b.dAngle,
        a.dAngularVelocity + b.dAngularVelocity
    };
}

// ─── RK4 ──────────────────────────────────────────────────────────────────────
// Fourth order Runge-Kutta integration
// Error accumulates as O(dt⁴) — vastly more accurate than Euler
//
// The key insight: instead of assuming the derivative is constant over the
// entire interval (Euler), RK4 samples the derivative at four points and
// computes a weighted average that accounts for the curvature of the solution
//
// k1 — derivative at the start of the interval
// k2 — derivative at the midpoint, using k1 to estimate the midpoint state
// k3 — derivative at the midpoint again, using k2 for a better midpoint estimate
// k4 — derivative at the end of the interval, using k3 to estimate the end state
//
// The weighted average (k1 + 2k2 + 2k3 + k4) / 6 gives Simpson's rule accuracy
// The midpoint samples are weighted double because they carry more information
// about the interval's behaviour than the endpoint samples
RigidBodyState Integrator::rk4(
    const RigidBodyState& state,
    float dt,
    RigidBodyDerivative (*evaluateDerivative)(const RigidBodyState&, float, float))
{
    // k1 — evaluate derivative at the start of the interval
    RigidBodyDerivative k1 = evaluateDerivative(state, 0.0f, dt);

    // k2 — advance to midpoint using k1, evaluate derivative there
    RigidBodyState state2 = advanceState(state, k1, dt * 0.5f);
    RigidBodyDerivative k2 = evaluateDerivative(state2, dt * 0.5f, dt);

    // k3 — advance to midpoint using k2 (better midpoint estimate), evaluate
    RigidBodyState state3 = advanceState(state, k2, dt * 0.5f);
    RigidBodyDerivative k3 = evaluateDerivative(state3, dt * 0.5f, dt);

    // k4 — advance to end of interval using k3, evaluate derivative there
    RigidBodyState state4 = advanceState(state, k3, dt);
    RigidBodyDerivative k4 = evaluateDerivative(state4, dt, dt);

    // Weighted average: midpoint samples (k2, k3) count double
    // This is Simpson's rule applied to derivative integration
    RigidBodyDerivative weighted;
    weighted.dPosition = (
        k1.dPosition +
        k2.dPosition * 2.0f +
        k3.dPosition * 2.0f +
        k4.dPosition
    ) * (1.0f / 6.0f);

    weighted.dVelocity = (
        k1.dVelocity +
        k2.dVelocity * 2.0f +
        k3.dVelocity * 2.0f +
        k4.dVelocity
    ) * (1.0f / 6.0f);

    weighted.dAngle = (
        k1.dAngle +
        k2.dAngle * 2.0f +
        k3.dAngle * 2.0f +
        k4.dAngle
    ) * (1.0f / 6.0f);

    weighted.dAngularVelocity = (
        k1.dAngularVelocity +
        k2.dAngularVelocity * 2.0f +
        k3.dAngularVelocity * 2.0f +
        k4.dAngularVelocity
    ) * (1.0f / 6.0f);

    // Advance the original state by the weighted average derivative
    return advanceState(state, weighted, dt);
}