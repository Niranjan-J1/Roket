#include "controllers/LearningController.h"
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <algorithm>

LearningController::LearningController()
    : network(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE)
    , policyGradient(0.001f, 0.99f, 0.99f)
    , isTraining(true)
    , explorationNoise(0.1f)
    , learningRate(0.001f)
    , discountFactor(0.99f)
    , episodeCount(0)
    , lastEpisodeReward(0.0f)
    , averageReward(0.0f)
{
}

// ─── Update ───────────────────────────────────────────────────────────────────
ControlCommand LearningController::update(const RocketState& state, float dt)
{
    // Step 1 — normalise the raw state into network-friendly range
    std::vector<float> normalisedState = normaliseState(state);

    // Step 2 — forward pass through the network
    std::vector<float> action = network.forward(normalisedState);

    // Step 3 — add exploration noise during training
    // Without noise the policy is deterministic and can get stuck
    // in local optima — it never tries anything new
    // With noise the agent occasionally takes suboptimal actions
    // which might reveal better trajectories
    float throttle = action[0];
    float gimbal   = action[1];

    if (isTraining)
    {
        throttle = std::clamp(throttle + addNoise(0.0f, explorationNoise), 0.0f, 1.0f);
        gimbal   = std::clamp(gimbal   + addNoise(0.0f, explorationNoise), -1.0f, 1.0f);
    }

    return { throttle, gimbal };
}

// ─── Episode End ──────────────────────────────────────────────────────────────
void LearningController::onEpisodeEnd(const std::vector<Transition>& trajectory)
{
    if (!isTraining || trajectory.empty()) return;

    // Run policy gradient update on this episode's experience
    policyGradient.update(network, trajectory);

    // Update statistics
    ++episodeCount;
    float totalReward = 0.0f;
    for (const Transition& t : trajectory)
        totalReward += t.reward;

    lastEpisodeReward = totalReward;

    rewardHistory.push_back(totalReward);
    if (static_cast<int>(rewardHistory.size()) > HISTORY_SIZE)
        rewardHistory.pop_front();

    // Exponential moving average of reward
    averageReward = 0.99f * averageReward + 0.01f * totalReward;

    // Decay exploration noise over time
    // Early training: explore widely
    // Later training: exploit learned policy
    explorationNoise = std::max(0.01f, explorationNoise * 0.999f);
}

void LearningController::reset()
{
    // Do not reset the network weights — the policy persists across episodes
    // Only reset per-episode state if needed
}

// ─── State Normalisation ──────────────────────────────────────────────────────
// Raw state values have very different scales:
//   position:         hundreds of metres
//   velocity:         tens of metres per second
//   angle:            -π to π radians
//   angularVelocity:  a few radians per second
//
// If we feed these directly into the network, the weight magnitudes
// needed to handle 500m position values are completely different from
// those needed for 0.1 rad/s angular velocity — the network struggles
// to learn both simultaneously
//
// Normalising each input to roughly [-1, 1] puts them all on equal footing
std::vector<float> LearningController::normaliseState(const RocketState& state) const
{
    return {
        state.position.x        / 200.0f,   // position: assume ±200m range
        state.position.y        / 500.0f,   // altitude: assume 0-500m range
        state.velocity.x        / 50.0f,    // lateral velocity: ±50 m/s
        state.velocity.y        / 50.0f,    // vertical velocity: ±50 m/s
        state.angle             / 3.14159f, // angle: normalise to [-1,1]
        state.angularVelocity   / 5.0f      // angular velocity: ±5 rad/s
    };
}

// ─── Exploration Noise ────────────────────────────────────────────────────────
// Box-Muller transform — same as in Environment.cpp
float LearningController::addNoise(float value, float stddev) const
{
    float u1 = (static_cast<float>(std::rand()) + 1.0f) / (RAND_MAX + 1.0f);
    float u2 =  static_cast<float>(std::rand()) / RAND_MAX;
    float z  = std::sqrt(-2.0f * std::log(u1)) * std::cos(2.0f * 3.14159f * u2);
    return value + z * stddev;
}