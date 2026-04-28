#include "core/RigidBody.h"
#include <cmath>

RigidBody::RigidBody(float mass, float inertia)
    : position(0.0f, 0.0f)
    , velocity(0.0f, 0.0f)
    , forceAccum(0.0f, 0.0f)
    , mass(mass)
    , invMass(mass > 0.0f ? 1.0f / mass : 0.0f)
    , angle(0.0f)
    , angularVelocity(0.0f)
    , torqueAccum(0.0f)
    , inertia(inertia)
    , invInertia(inertia > 0.0f ? 1.0f / inertia : 0.0f)
    , isStatic(false)
{
}

void RigidBody::applyForce(const Vec2& force)
{
    forceAccum += force;
}

void RigidBody::applyTorque(float torque)
{
    torqueAccum += torque;
}

void RigidBody::applyForceAtPoint(const Vec2& force, const Vec2& worldPoint)
{
    // Apply the linear component of the force
    forceAccum += force;

    // Compute the moment arm — vector from centre of mass to the point of application
    Vec2 r = worldPoint - position;

    // The torque is the 2D cross product of the moment arm and the force
    // τ = r × F
    torqueAccum += r.cross(force);
}

void RigidBody::integrate(float dt)
{
    if (isStatic) return;

    // ── Linear integration ────────────────────────────────────────────────
    // Newton's second law: a = F / m = F * invMass
    Vec2 acceleration = forceAccum * invMass;

    // Symplectic Euler integration:
    // Update velocity first, then use the new velocity to update position
    // This is more energy-conserving than standard Euler
    velocity  += acceleration * dt;
    position  += velocity * dt;

    // ── Angular integration ───────────────────────────────────────────────
    // Rotational analogue: α = τ / I = τ * invInertia
    float angularAcceleration = torqueAccum * invInertia;

    angularVelocity += angularAcceleration * dt;
    angle           += angularVelocity * dt;

    // ── Clear accumulators for next frame ─────────────────────────────────
    clearAccumulators();
}

void RigidBody::clearAccumulators()
{
    forceAccum  = Vec2(0.0f, 0.0f);
    torqueAccum = 0.0f;
}

Vec2 RigidBody::localToWorld(const Vec2& localPoint) const
{
    // Rotate the local point by the body's current angle, then translate to world position
    return position + localPoint.rotate(angle);
}

Vec2 RigidBody::worldToLocal(const Vec2& worldPoint) const
{
    // Translate to body origin, then rotate by negative angle to undo world rotation
    return (worldPoint - position).rotate(-angle);
}