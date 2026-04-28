#pragma once
#include "controllers/IController.h"
#include "ai/NeuralNetwork.h"
#include "ai/PolicyGradient.h"
#include "simulation/Episode.h"
#include <vector>
#include <deque>

class LearningController : public IController
{
public:
    LearningController();

    // ── IController interface ─────────────────────────────────────────────
    ControlCommand update(const RocketState& state, float dt) override;
    void           reset() override;
    const char*    getName() const override { return "Learning"; }

    // ── Training ──────────────────────────────────────────────────────────
    // Call at the end of each episode with the recorded trajectory
    void onEpisodeEnd(const std::vector<Transition>& trajectory);

    // ── Exploration ───────────────────────────────────────────────────────
    // During training, add gaussian noise to actions to explore
    // During evaluation, use the clean network output
    bool  isTraining;
    float explorationNoise;   // standard deviation of action noise

    // ── Hyperparameters (exposed to UI) ───────────────────────────────────
    float learningRate;
    float discountFactor;

    // ── Statistics (read by telemetry UI) ─────────────────────────────────
    int   episodeCount;
    float lastEpisodeReward;
    float averageReward;
    std::deque<float> rewardHistory;   // last N episode rewards for plotting

    static constexpr int   INPUT_SIZE  = 6;  // position xy, velocity xy, angle, angularVel
    static constexpr int   HIDDEN_SIZE = 64;
    static constexpr int   OUTPUT_SIZE = 2;  // throttle, gimbal
    static constexpr int   HISTORY_SIZE = 200;

private:
    NeuralNetwork  network;
    PolicyGradient policyGradient;

    // Normalise state input to roughly zero mean unit variance
    // Raw physics units (metres, radians) have very different scales
    // which makes weight initialisation and learning rate choices difficult
    std::vector<float> normaliseState(const RocketState& state) const;

    // Add gaussian exploration noise to an action
    float addNoise(float value, float stddev) const;
};