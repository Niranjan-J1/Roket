#pragma once
#include "ai/NeuralNetwork.h"
#include "simulation/Episode.h"
#include <vector>
#include <deque>

class PolicyGradient
{
public:
    // ── Hyperparameters ───────────────────────────────────────────────────
    float learningRate;     // α — step size for gradient update
    float discountFactor;   // γ — how much future rewards are discounted
    float baselineDecay;    // exponential moving average decay for baseline

    PolicyGradient(float learningRate = 0.001f,
                   float discountFactor = 0.99f,
                   float baselineDecay = 0.99f);

    // Called at the end of each episode with the full trajectory
    // Computes returns, subtracts baseline, runs backprop, updates weights
    void update(NeuralNetwork& network, const std::vector<Transition>& trajectory);

    // Statistics for the UI
    float getBaseline()        const { return baseline; }
    float getLastPolicyLoss()  const { return lastPolicyLoss; }
    int   getUpdateCount()     const { return updateCount; }

private:
    float baseline;         // running average of returns for variance reduction
    float lastPolicyLoss;   // logged for the telemetry plot
    int   updateCount;

    // Compute discounted returns working backwards from episode end
    // G_t = r_t + γ*r_{t+1} + γ²*r_{t+2} + ...
    std::vector<float> computeReturns(const std::vector<Transition>& trajectory);

    // Normalise returns to zero mean unit variance
    // Further reduces gradient variance and stabilises learning
    void normaliseReturns(std::vector<float>& returns);

    // Compute the policy gradient for one transition
    // ∇log π(a|s) * (G_t - baseline)
    std::vector<float> computePolicyGradient(
        const std::vector<float>& action,
        float                     weightedReturn
    );
};