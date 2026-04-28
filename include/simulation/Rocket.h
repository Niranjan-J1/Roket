#pragma once
#include "core/RigidBody.h"
#include "core/Vec2.h"

// Physical constants for the rocket
// Separating these as named constants makes tuning from the UI clean
struct RocketConfig
{
    float dryMass;          // kg — mass without fuel
    float fuelMass;         // kg — starting fuel load
    float maxThrust;        // newtons — maximum engine thrust
    float specificImpulse;  // seconds — engine efficiency (Isp)
                            // higher Isp = less fuel burned per newton of thrust
    float nozzleOffset;     // metres — distance from CoM to nozzle along body axis
    float maxGimbalAngle;   // radians — how far the nozzle can vector
    float width;            // metres — rocket body width (for rendering and inertia)
    float height;           // metres — rocket body height
};

// What the controller reads every frame to make decisions
// Isolating this into a struct means controllers never touch RigidBody directly
struct RocketState
{
    Vec2  position;          // world position in metres
    Vec2  velocity;          // metres per second
    float angle;             // radians from vertical — 0 = perfectly upright
    float angularVelocity;   // radians per second
    float altitude;          // metres above ground
    float fuelRemaining;     // kg
    float throttle;          // 0.0 to 1.0 — current throttle setting
    float gimbalAngle;       // radians — current nozzle angle
    bool  enginesRunning;    // whether thrust is being applied
};

class Rocket
{
public:
    explicit Rocket(const RocketConfig& config);

    // ─── Controller interface ─────────────────────────────────────────────
    // These are the only functions controllers should call
    void setThrottle(float throttle);      // 0.0 = off, 1.0 = full thrust
    void setGimbalAngle(float radians);    // signed angle from body axis
    void setEnginesRunning(bool running);

    // ─── Per-frame update ─────────────────────────────────────────────────
    // Called by the simulation loop after PhysicsWorld::step()
    // Applies thrust force, burns fuel, updates derived state
    void update(float dt);

    // ─── State access ─────────────────────────────────────────────────────
    RocketState    getState()         const;
    Vec2           getPosition()      const { return body.position; }
    Vec2           getVelocity()      const { return body.velocity; }
    float          getAngle()         const { return body.angle; }
    float          getAngularVelocity() const { return body.angularVelocity; }
    float          getAltitude()      const { return body.position.y; }
    float          getFuelRemaining() const { return fuelMass; }
    float          getThrottle()      const { return throttle; }
    float          getTotalMass()     const { return config.dryMass + fuelMass; }
    bool           isOutOfFuel()      const { return fuelMass <= 0.0f; }

    // Returns the thrust vector in world space — used by renderer to draw it
    Vec2           getThrustVector()  const;

    // Returns the nozzle position in world space — where thrust force is applied
    Vec2           getNozzlePosition() const;

    // ─── Reset ────────────────────────────────────────────────────────────
    void reset(Vec2 startPosition, float startAngle);

    // ─── Public body — PhysicsWorld needs direct access ───────────────────
    RigidBody body;

private:
    RocketConfig config;
    float        fuelMass;
    float        throttle;
    float        gimbalAngle;
    bool         enginesRunning;

    // Recomputes body mass and inertia when fuel changes
    void updateMassProperties();

    // Computes moment of inertia for a uniform rectangle
    // I = (1/12) * m * (w² + h²)
    float computeInertia(float mass) const;
};