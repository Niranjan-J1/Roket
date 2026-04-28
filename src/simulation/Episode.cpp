#include "simulation/Episode.h"
#include <cmath>
#include <cstdlib>

int Episode::globalEpisodeCount = 0;

Episode::Episode(Rocket& rocket, Environment& environment)
    : rocket(rocket)
    , environment(environment)
    , terminated(false)
    , outcome(EpisodeOutcome::InProgress)
    , elapsedTime(0.0f)
    , stepCount(0)
    , totalReward(0.0f)
    , fuelUsed(0.0f)
    , initialFuel(0.0f)
    , episodeNumber(0)
{
}

// ─── Begin ────────────────────────────────────────────────────────────────────
void Episode::begin(Vec2 startPosition, float startAngle, float startVelocityX)
{
    rocket.reset(startPosition, startAngle);

    // Give the rocket a small random initial lateral velocity
    // This forces the controller to handle non-trivial starting conditions
    rocket.body.velocity = Vec2(startVelocityX, 0.0f);

    initialFuel  = rocket.getFuelRemaining();
    terminated   = false;
    outcome      = EpisodeOutcome::InProgress;
    elapsedTime  = 0.0f;
    stepCount    = 0;
    totalReward  = 0.0f;
    fuelUsed     = 0.0f;
    episodeNumber = ++globalEpisodeCount;

    transitions.clear();
}

// ─── Update ───────────────────────────────────────────────────────────────────
void Episode::update(float dt)
{
    if (terminated) return;

    elapsedTime += dt;
    stepCount++;
    fuelUsed = initialFuel - rocket.getFuelRemaining();

    // Accumulate per-step reward
    float stepReward = computeStepReward();
    totalReward += stepReward;

    // Check termination conditions in priority order
    if (environment.hasLanded(rocket))
    {
        terminate(EpisodeOutcome::SuccessfulLanding);
        totalReward += computeTerminalReward();
        return;
    }

    if (environment.hasCrashed(rocket))
    {
        terminate(EpisodeOutcome::Crashed);
        return;
    }

    if (rocket.isOutOfFuel())
    {
        terminate(EpisodeOutcome::OutOfFuel);
        return;
    }

    if (environment.isOutOfBounds(rocket))
    {
        terminate(EpisodeOutcome::OutOfBounds);
        return;
    }

    if (elapsedTime >= MAX_EPISODE_DURATION)
    {
        terminate(EpisodeOutcome::Timeout);
        return;
    }
}

void Episode::terminate(EpisodeOutcome o)
{
    terminated = true;
    outcome    = o;
}

void Episode::reset()
{
    terminated  = false;
    outcome     = EpisodeOutcome::InProgress;
    elapsedTime = 0.0f;
    stepCount   = 0;
    totalReward = 0.0f;
    fuelUsed    = 0.0f;
    transitions.clear();
}

// ─── Reward Functions ─────────────────────────────────────────────────────────
// Reward shaping is one of the most important and subtle parts of RL
// The reward function defines what behaviour the agent optimises toward
// A poorly shaped reward produces unexpected or degenerate behaviour

float Episode::computeTerminalReward() const
{
    // Terminal reward is only meaningful on successful landing
    if (outcome != EpisodeOutcome::SuccessfulLanding)
        return -100.0f;  // large penalty for all failure modes

    // Components of a good landing:
    float landingVelocity  = environment.getLandingVelocity(rocket);
    float angleError       = environment.getLandingAngleError(rocket);
    float distFromPad      = environment.getDistanceFromPad(rocket);
    float fuelEfficiency   = fuelUsed > 0.0f ? 1.0f / fuelUsed : 1.0f;

    // Each component contributes a penalty from its ideal value
    // Ideal landing: velocity = 0, angle = 0, distance = 0, fuel = minimum
    float velocityPenalty  = -10.0f  * landingVelocity;
    float anglePenalty     = -50.0f  * angleError;
    float distancePenalty  = -1.0f   * distFromPad;
    float fuelBonus        =  0.01f  * (initialFuel - fuelUsed);

    return 200.0f + velocityPenalty + anglePenalty + distancePenalty + fuelBonus;
}

float Episode::computeStepReward() const
{
    // Dense per-step reward guides the agent toward the goal incrementally
    // Without this the agent would only get signal at the very end of an episode
    // which makes learning extremely slow (sparse reward problem)

    RocketState state = rocket.getState();

    // Reward for moving toward the pad (reducing horizontal distance)
    float distFromPad    = environment.getDistanceFromPad(rocket);
    float distanceReward = -0.01f * distFromPad;

    // Reward for being upright (angle close to zero)
    float uprightReward  = -0.5f  * std::abs(state.angle);

    // Reward for low velocity near the ground (gentle descent)
    float altitudeFactor = std::max(0.0f, 1.0f - state.altitude / 200.0f);
    float velocityReward = -0.01f * state.velocity.magnitude() * altitudeFactor;

    // Small penalty per step to encourage efficiency
    float timePenalty    = -0.001f;

    return distanceReward + uprightReward + velocityReward + timePenalty;
}

// ─── Experience Recording ──────────────────────────────────────────────────────
void Episode::recordTransition(const Transition& t)
{
    transitions.push_back(t);
}