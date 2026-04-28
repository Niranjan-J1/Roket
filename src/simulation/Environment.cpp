#include "simulation/Environment.h"
#include <cmath>
#include <cstdlib>
#include <algorithm>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

Environment::Environment()
{
    // Default landing pad centred at origin at ground level
    landingPad.position = Vec2(0.0f, 0.0f);
    landingPad.width    = 20.0f;
    landingPad.surfaceY = 0.0f;

    // All disturbances off by default
    disturbances = {};
}

// ─── Per-Frame Update ──────────────────────────────────────────────────────────
void Environment::update(Rocket& rocket, float dt)
{
    // Wind is applied as a continuous force through PhysicsWorld
    // Sensor noise and control delay are applied at the controller interface level
    // Engine failure is a discrete event — check each frame

    if (disturbances.engineFailureEnabled)
    {
        // Probability of failure per frame = 1 - (1 - p_per_second)^dt
        // For small dt and small p this approximates to p_per_second * dt
        float failureChance = disturbances.engineFailureChance * dt;
        float roll = static_cast<float>(std::rand()) / RAND_MAX;
        if (roll < failureChance)
        {
            // Cut thrust to zero — engine has failed this frame
            rocket.setThrottle(0.0f);
            rocket.setEnginesRunning(false);
        }
    }
}

// ─── Collision Detection ───────────────────────────────────────────────────────
bool Environment::hasLanded(const Rocket& rocket) const
{
    // Rocket has landed if:
    // 1. It is at or below the landing pad surface
    // 2. Its velocity is within safe limits
    // 3. Its angle is within acceptable tilt
    // 4. It is horizontally within the pad boundaries

    float altitude     = rocket.getAltitude();
    float velocity     = rocket.getVelocity().magnitude();
    float angleError   = std::abs(rocket.getAngle());
    float distFromPad  = getDistanceFromPad(rocket);

    bool atGround      = altitude <= landingPad.surfaceY + 0.1f;
    bool slowEnough    = velocity  <= MAX_LANDING_VELOCITY;
    bool uprightEnough = angleError <= MAX_LANDING_ANGLE;
    bool onPad         = distFromPad <= landingPad.width * 0.5f;

    return atGround && slowEnough && uprightEnough && onPad;
}

bool Environment::hasCrashed(const Rocket& rocket) const
{
    float altitude   = rocket.getAltitude();
    float velocity   = rocket.getVelocity().magnitude();
    float angleError = std::abs(rocket.getAngle());

    bool atGround    = altitude <= landingPad.surfaceY + 0.1f;

    // Crashed if it hit the ground but conditions were not met for landing
    bool tooFast     = velocity  > MAX_LANDING_VELOCITY;
    bool tooTilted   = angleError > MAX_LANDING_ANGLE;

    return atGround && (tooFast || tooTilted);
}

bool Environment::isOutOfBounds(const Rocket& rocket) const
{
    Vec2 pos = rocket.getPosition();
    return std::abs(pos.x) > BOUNDS_X || pos.y > BOUNDS_Y || pos.y < -10.0f;
}

// ─── Sensor Model ─────────────────────────────────────────────────────────────
// In a real flight computer, sensors introduce noise
// This function corrupts the clean state with gaussian noise
// Controllers always read through this function — never directly from the rocket
RocketState Environment::getSensedState(const Rocket& rocket) const
{
    RocketState state = rocket.getState();

    if (!disturbances.sensorNoiseEnabled)
        return state;

    float sd = disturbances.sensorNoiseStdDev;

    // Corrupt position, velocity, and angle readings
    state.position.x      += gaussianNoise(sd);
    state.position.y      += gaussianNoise(sd);
    state.velocity.x      += gaussianNoise(sd * 0.5f);
    state.velocity.y      += gaussianNoise(sd * 0.5f);
    state.angle           += gaussianNoise(sd * 0.01f);
    state.angularVelocity += gaussianNoise(sd * 0.05f);
    state.altitude        += gaussianNoise(sd);

    return state;
}

// ─── Landing Quality ──────────────────────────────────────────────────────────
float Environment::getLandingVelocity(const Rocket& rocket) const
{
    return rocket.getVelocity().magnitude();
}

float Environment::getLandingAngleError(const Rocket& rocket) const
{
    return std::abs(rocket.getAngle());
}

float Environment::getDistanceFromPad(const Rocket& rocket) const
{
    return std::abs(rocket.getPosition().x - landingPad.position.x);
}

// ─── Configuration ────────────────────────────────────────────────────────────
void Environment::setLandingPad(Vec2 position, float width)
{
    landingPad.position = position;
    landingPad.width    = width;
}

void Environment::setDisturbances(const DisturbanceConfig& config)
{
    disturbances = config;
}

void Environment::reset()
{
    disturbances = {};
}

// ─── Gaussian Noise — Box-Muller Transform ────────────────────────────────────
// Converts two uniform random numbers into one gaussian-distributed number
// This is the standard method for generating gaussian noise without a library
//
// If U1 and U2 are uniform random variables on (0,1):
// Z = sqrt(-2 * ln(U1)) * cos(2π * U2)
// Z is gaussian distributed with mean 0 and standard deviation 1
// Multiply by stdDev to scale to the desired distribution
float Environment::gaussianNoise(float stdDev) const
{
    // Avoid log(0)
    float u1 = (static_cast<float>(std::rand()) + 1.0f) / (RAND_MAX + 1.0f);
    float u2 =  static_cast<float>(std::rand())         /  RAND_MAX;

    float z = std::sqrt(-2.0f * std::log(u1)) * std::cos(2.0f * M_PI * u2);
    return z * stdDev;
}