#include "ai/PolicyGradient.h"
#include <cmath>
#include <numeric>
#include <algorithm>
#include <cassert>

PolicyGradient::PolicyGradient(float learningRate,
                               float discountFactor,
                               float baselineDecay)
    : learningRate(learningRate)
    , discountFactor(discountFactor)
    , baselineDecay(baselineDecay)
    , baseline(0.0f)
    , lastPolicyLoss(0.0f)
    , updateCount(0)
{
}

// ─── Update ───────────────────────────────────────────────────────────────────
// This is the REINFORCE algorithm in full:
//
// For each episode trajectory {s_0,a_0,r_0, s_1,a_1,r_1, ..., s_T,a_T,r_T}:
//
// 1. Compute discounted returns G_t for each timestep t
// 2. Subtract baseline to reduce variance: advantage_t = G_t - b
// 3. For each timestep, compute ∇log π(a_t|s_t) * advantage_t
// 4. Sum gradients over all timesteps
// 5. Update θ ← θ + α * ∇J
void PolicyGradient::update(
    NeuralNetwork& network,
    const std::vector<Transition>& trajectory)
{
    if (trajectory.empty()) return;

    // Step 1 — compute discounted returns
    std::vector<float> returns = computeReturns(trajectory);

    // Step 2 — update baseline as exponential moving average of episode return
    float episodeReturn = returns[0]; // G_0 is the total episode return
    baseline = baselineDecay * baseline + (1.0f - baselineDecay) * episodeReturn;

    // Step 3 — normalise returns for stable gradients
    normaliseReturns(returns);

    // Step 4 — accumulate policy gradients over the trajectory
    network.zeroGradients();

    float totalLoss = 0.0f;

    for (int t = 0; t < static_cast<int>(trajectory.size()); ++t)
    {
        const Transition& trans = trajectory[t];

        // Re-run the forward pass to get the network outputs and cache
        // intermediate values needed for backprop
        // The network already ran this during the episode but we need
        // the internal state (preActivation, inputs per layer) to be set
        std::vector<float> stateVec = {
            trans.state.position.x,
            trans.state.position.y,
            trans.state.velocity.x,
            trans.state.velocity.y,
            trans.state.angle,
            trans.state.angularVelocity
        };
        std::vector<float> action = network.forward(stateVec);

        // Advantage = return - baseline
        // This answers: "was this episode better or worse than average?"
        float advantage = returns[t] - baseline;

        // Policy gradient for this timestep:
        // ∇log π(a|s) * advantage
        //
        // For a Gaussian policy: ∇log π = (a - μ) / σ²
        // For our deterministic network we treat the output as the mean
        // and use a fixed exploration noise σ
        // The gradient signal pushes the output toward or away from the
        // action taken, scaled by how good that action turned out to be
        std::vector<float> policyGradient =
            computePolicyGradient(action, advantage);

        // Accumulate gradients via backprop
        network.backward(policyGradient);

        totalLoss += advantage;
    }

    lastPolicyLoss = totalLoss / trajectory.size();

    // Step 5 — apply accumulated gradients
    // Divide learning rate by trajectory length to average the gradient
    // over the episode rather than summing it
    network.applyGradients(learningRate / trajectory.size());

    ++updateCount;
}

// ─── Discounted Returns ───────────────────────────────────────────────────────
std::vector<float> PolicyGradient::computeReturns(
    const std::vector<Transition>& trajectory)
{
    int T = static_cast<int>(trajectory.size());
    std::vector<float> returns(T, 0.0f);

    // Work backwards from the end of the episode:
    // G_T     = r_T
    // G_{t}   = r_t + γ * G_{t+1}
    //
    // This is more efficient than computing each G_t independently
    // (which would be O(T²)) — backwards accumulation is O(T)
    float runningReturn = 0.0f;
    for (int t = T - 1; t >= 0; --t)
    {
        runningReturn    = trajectory[t].reward + discountFactor * runningReturn;
        returns[t]       = runningReturn;
    }

    return returns;
}

// ─── Normalise Returns ────────────────────────────────────────────────────────
void PolicyGradient::normaliseReturns(std::vector<float>& returns)
{
    // Compute mean
    float mean = std::accumulate(returns.begin(), returns.end(), 0.0f)
               / returns.size();

    // Compute standard deviation
    float variance = 0.0f;
    for (float r : returns)
        variance += (r - mean) * (r - mean);
    variance /= returns.size();
    float stddev = std::sqrt(variance + 1e-8f);  // 1e-8 prevents division by zero

    // Normalise: (r - mean) / stddev
    // After this, returns have mean 0 and std 1
    // This means roughly half the actions get positive advantage
    // and half get negative — a balanced gradient signal
    for (float& r : returns)
        r = (r - mean) / stddev;
}

// ─── Policy Gradient Computation ──────────────────────────────────────────────
std::vector<float> PolicyGradient::computePolicyGradient(
    const std::vector<float>& action,
    float weightedReturn)
{
    // For a policy that outputs a deterministic action with additive
    // Gaussian exploration noise N(0, σ²):
    //
    // log π(a|s) = -0.5 * ((a - μ)² / σ²) + constant
    // ∇_μ log π  = (a - μ) / σ²
    //
    // Since during the episode we added noise to the action and observed
    // the noisy action's outcome, the gradient points from the network's
    // clean output (μ) toward the noisy action taken — scaled by the return
    //
    // In practice with a fixed σ=1, this simplifies to:
    // gradient = action * weightedReturn
    // (pushing the output in the direction of the action if return > 0,
    //  away from it if return < 0)
    //
    // This is the score function estimator — the core of REINFORCE
    std::vector<float> gradient(action.size());
    for (int i = 0; i < static_cast<int>(action.size()); ++i)
        gradient[i] = action[i] * weightedReturn;

    return gradient;
}