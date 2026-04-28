#pragma once
#include "Vec2.h"

struct RigidBody
{
    // ─── Linear (translation) ────────────────────────────────────────────
    Vec2  position;        // world-space position (metres)
    Vec2  velocity;        // metres per second
    Vec2  forceAccum;      // forces accumulated this frame, cleared after integration
    float mass;            // kg
    float invMass;         // 1/mass, precomputed — division is expensive

    // ─── Angular (rotation) ──────────────────────────────────────────────
    float angle;           // orientation in radians (0 = pointing up)
    float angularVelocity; // radians per second
    float torqueAccum;     // torques accumulated this frame, cleared after integration
    float inertia;         // moment of inertia (kg·m²)
    float invInertia;      // 1/inertia, precomputed

    // ─── State flags ─────────────────────────────────────────────────────
    bool  isStatic;        // if true, object does not move (used for landing pad)

    // ─── Constructor ─────────────────────────────────────────────────────
    RigidBody(float mass, float inertia);

    // ─── Force and torque application ────────────────────────────────────
    void applyForce(const Vec2& force);
    void applyTorque(float torque);
    void applyForceAtPoint(const Vec2& force, const Vec2& worldPoint);

    // ─── Integration ─────────────────────────────────────────────────────
    void integrate(float dt);

    // ─── Utility ─────────────────────────────────────────────────────────
    void  clearAccumulators();
    Vec2  localToWorld(const Vec2& localPoint) const;
    Vec2  worldToLocal(const Vec2& worldPoint) const;
};