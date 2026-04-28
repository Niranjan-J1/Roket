#pragma once
#include "simulation/Rocket.h"
#include "simulation/Environment.h"
#include <vector>

// Outcome of a completed episode
// Used by the learning controller to compute gradients
enum class EpisodeOutcome
{
    InProgress,
    SuccessfulLanding,
    Crashed,
    OutOfFuel,
    OutOfBounds,
    Timeout
};

// A single timestep of experience
// Stored during the episode and used for policy gradient updates
struct Transition
{
    RocketState state;        // state before action
    float       action;       // throttle command issued
    float       reward;       // reward received after action
    RocketState nextState;    // state after action
    bool        done;         // whether this was the terminal step
};

class Episode
{
public:
    Episode(Rocket& rocket, Environment& environment);

    // ─── Episode control ──────────────────────────────────────────────────
    void begin(Vec2 startPosition, float startAngle, float startVelocityX = 0.0f);
    void update(float dt);
    void terminate(EpisodeOutcome outcome);
    void reset();

    // ─── Status ───────────────────────────────────────────────────────────
    bool          isTerminated()  const { return terminated; }
    EpisodeOutcome getOutcome()   const { return outcome; }
    float         getElapsedTime() const { return elapsedTime; }
    int           getStepCount()  const { return stepCount; }

    // ─── Reward ───────────────────────────────────────────────────────────
    // Final reward computed at episode termination
    // This is the signal the learning controller optimises toward
    float computeTerminalReward() const;

    // Per-step reward — dense reward signal given every frame
    // Guides the controller before it reaches the terminal state
    float computeStepReward()     const;

    // ─── Experience replay ────────────────────────────────────────────────
    void                          recordTransition(const Transition& t);
    const std::vector<Transition>& getTransitions() const { return transitions; }

    // ─── Statistics ───────────────────────────────────────────────────────
    float getTotalReward()    const { return totalReward; }
    float getFuelUsed()       const { return fuelUsed; }
    int   getEpisodeNumber()  const { return episodeNumber; }

    static int globalEpisodeCount;

private:
    Rocket&       rocket;
    Environment&  environment;

    bool          terminated;
    EpisodeOutcome outcome;
    float         elapsedTime;
    int           stepCount;
    float         totalReward;
    float         fuelUsed;
    float         initialFuel;
    int           episodeNumber;

    static constexpr float MAX_EPISODE_DURATION = 60.0f; // seconds

    std::vector<Transition> transitions;
};