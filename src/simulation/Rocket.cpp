#include "simulation/Rocket.h"
#include <cmath>
#include <algorithm>

Rocket::Rocket(const RocketConfig& config)
    : body(config.dryMass + config.fuelMass,
           0.0f)   // inertia computed below after mass is set
    , config(config)
    , fuelMass(config.fuelMass)
    , throttle(0.0f)
    , gimbalAngle(0.0f)
    , enginesRunning(false)
{
    updateMassProperties();
}

// ─── Controller Interface ──────────────────────────────────────────────────────

void Rocket::setThrottle(float t)
{
    // Clamp to valid range — controllers should not be trusted to do this themselves
    throttle = std::clamp(t, 0.0f, 1.0f);
}

void Rocket::setGimbalAngle(float radians)
{
    gimbalAngle = std::clamp(radians, -config.maxGimbalAngle, config.maxGimbalAngle);
}

void Rocket::setEnginesRunning(bool running)
{
    enginesRunning = running;
}

// ─── Per-Frame Update ──────────────────────────────────────────────────────────
void Rocket::update(float dt)
{
    if (!enginesRunning || fuelMass <= 0.0f || throttle <= 0.0f)
        return;

    // ── Thrust magnitude ──────────────────────────────────────────────────────
    // Actual thrust = max thrust scaled by throttle
    float thrustMagnitude = config.maxThrust * throttle;

    // ── Thrust direction in body space ────────────────────────────────────────
    // The nozzle points down along the body axis (-Y in body space)
    // Gimbal rotates the thrust direction by gimbalAngle around that axis
    // A positive gimbal angle deflects thrust to the left in body space,
    // which pushes the rocket to the right and creates clockwise torque
    //
    // In body space:
    //   body Y axis = up (nose direction)
    //   thrust exits the nozzle downward = (0, -1) before gimbal
    //   after gimbal rotation of angle θ:
    //   thrustDir = (sin(θ), -cos(θ)) in body space
    Vec2 thrustBodySpace(
        std::sin(gimbalAngle),
        -std::cos(gimbalAngle)
    );

    // ── Convert to world space ────────────────────────────────────────────────
    // The body is rotated by body.angle in the world
    // Rotating the body-space thrust vector by body.angle gives world-space thrust
    Vec2 thrustWorldSpace = thrustBodySpace.rotate(body.angle);

    // ── Apply force at nozzle position ────────────────────────────────────────
    // This produces both linear force and torque via applyForceAtPoint
    Vec2 thrustForce    = thrustWorldSpace * thrustMagnitude;
    Vec2 nozzleWorldPos = getNozzlePosition();
    body.applyForceAtPoint(thrustForce, nozzleWorldPos);

    // ── Fuel consumption ──────────────────────────────────────────────────────
    // Tsiolkovsky rocket equation gives mass flow rate:
    // ṁ = F / (Isp * g0)
    // where g0 = 9.81 m/s², F = thrust, Isp = specific impulse
    const float g0       = 9.81f;
    float massFlowRate   = thrustMagnitude / (config.specificImpulse * g0);
    fuelMass            -= massFlowRate * dt;
    fuelMass             = std::max(fuelMass, 0.0f);

    // ── Update mass properties after fuel burn ────────────────────────────────
    // As fuel depletes the rocket gets lighter and the inertia changes
    // This must be updated every frame during burn
    updateMassProperties();
}

// ─── State Access ──────────────────────────────────────────────────────────────
RocketState Rocket::getState() const
{
    return {
        body.position,
        body.velocity,
        body.angle,
        body.angularVelocity,
        body.position.y,      // altitude = world Y position
        fuelMass,
        throttle,
        gimbalAngle,
        enginesRunning
    };
}

Vec2 Rocket::getThrustVector() const
{
    // Returns the thrust direction in world space for the renderer to draw
    Vec2 thrustBodySpace(std::sin(gimbalAngle), -std::cos(gimbalAngle));
    return thrustBodySpace.rotate(body.angle) * (config.maxThrust * throttle);
}

Vec2 Rocket::getNozzlePosition() const
{
    // Nozzle is at the bottom of the rocket in body space
    // Body space: (0, -nozzleOffset) = directly below centre of mass
    Vec2 nozzleBodySpace(0.0f, -config.nozzleOffset);
    return body.localToWorld(nozzleBodySpace);
}

// ─── Reset ────────────────────────────────────────────────────────────────────
void Rocket::reset(Vec2 startPosition, float startAngle)
{
    body.position        = startPosition;
    body.velocity        = Vec2(0.0f, 0.0f);
    body.angle           = startAngle;
    body.angularVelocity = 0.0f;
    body.clearAccumulators();

    fuelMass       = config.fuelMass;
    throttle       = 0.0f;
    gimbalAngle    = 0.0f;
    enginesRunning = false;

    updateMassProperties();
}

// ─── Private ──────────────────────────────────────────────────────────────────
void Rocket::updateMassProperties()
{
    float totalMass   = config.dryMass + fuelMass;
    body.mass         = totalMass;
    body.invMass      = totalMass > 0.0f ? 1.0f / totalMass : 0.0f;
    float inertia     = computeInertia(totalMass);
    body.inertia      = inertia;
    body.invInertia   = inertia > 0.0f ? 1.0f / inertia : 0.0f;
}

float Rocket::computeInertia(float mass) const
{
    // Moment of inertia for a uniform solid rectangle rotating about its centre:
    // I = (1/12) * m * (w² + h²)
    // This is derived from integrating r² dm over the body
    // w and h are the rocket's width and height
    return (1.0f / 12.0f) * mass *
           (config.width * config.width + config.height * config.height);
}