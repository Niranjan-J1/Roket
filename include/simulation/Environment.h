#pragma once
#include "core/Vec2.h"
#include "simulation/Rocket.h"

// Configuration for the landing zone
struct LandingPad
{
    Vec2  position;       // world position of pad centre
    float width;          // metres
    float surfaceY;       // Y coordinate of the ground plane
};

// Disturbance configuration — injectable from the UI
struct DisturbanceConfig
{
    bool  windEnabled;          // lateral wind force active
    float windStrength;         // newtons
    float windAngle;            // radians

    bool  sensorNoiseEnabled;   // adds gaussian noise to state readings
    float sensorNoiseStdDev;    // standard deviation of noise in metres/radians

    bool  engineFailureEnabled; // randomly cuts engine power
    float engineFailureChance;  // probability per second of failure event

    bool  controlDelayEnabled;  // delays control signal by N frames
    int   controlDelayFrames;   // number of frames of delay
};

class Environment
{
public:
    LandingPad       landingPad;
    DisturbanceConfig disturbances;

    Environment();

    // ─── Per-frame update ─────────────────────────────────────────────────
    void update(Rocket& rocket, float dt);

    // ─── Collision detection ──────────────────────────────────────────────
    bool hasLanded(const Rocket& rocket)  const;
    bool hasCrashed(const Rocket& rocket) const;
    bool isOutOfBounds(const Rocket& rocket) const;

    // ─── Sensor model ─────────────────────────────────────────────────────
    // Returns the rocket state with noise applied if sensor noise is enabled
    // Controllers read this — not the clean state — to simulate real sensors
    RocketState getSensedState(const Rocket& rocket) const;

    // ─── Landing quality metrics ──────────────────────────────────────────
    float getLandingVelocity(const Rocket& rocket)  const;
    float getLandingAngleError(const Rocket& rocket) const;
    float getDistanceFromPad(const Rocket& rocket)  const;

    // ─── Configuration ────────────────────────────────────────────────────
    void setLandingPad(Vec2 position, float width);
    void setDisturbances(const DisturbanceConfig& config);
    void reset();

private:
    // Gaussian noise generator — Box-Muller transform
    float gaussianNoise(float stdDev) const;

    // Landing success thresholds
    static constexpr float MAX_LANDING_VELOCITY   = 5.0f;   // m/s
    static constexpr float MAX_LANDING_ANGLE      = 0.1745f; // 10 degrees in radians
    static constexpr float BOUNDS_X               = 500.0f;  // metres from origin
    static constexpr float BOUNDS_Y               = 1000.0f; // metres above ground
};