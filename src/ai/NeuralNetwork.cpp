#include "ai/NeuralNetwork.h"
#include <cmath>
#include <cassert>
#include <fstream>
#include <stdexcept>
#include <cstdlib>
#include <numeric>
#include <algorithm>

// ─── Activation Functions ─────────────────────────────────────────────────────

float NeuralNetwork::relu(float x)
{
    return x > 0.0f ? x : 0.0f;
}

float NeuralNetwork::reluDerivative(float x)
{
    // Gradient is 1 where input was positive, 0 where it was negative
    // At exactly 0 the derivative is undefined — we use 0 by convention
    return x > 0.0f ? 1.0f : 0.0f;
}

float NeuralNetwork::sigmoid(float x)
{
    // Numerically stable sigmoid:
    // For large negative x, e^x is tiny and 1/(1+e^-x) overflows
    // Clamp input to prevent overflow
    x = std::clamp(x, -20.0f, 20.0f);
    return 1.0f / (1.0f + std::exp(-x));
}

float NeuralNetwork::sigmoidDerivative(float x)
{
    float s = sigmoid(x);
    return s * (1.0f - s);
}

float NeuralNetwork::tanhActivation(float x)
{
    return std::tanh(x);
}

float NeuralNetwork::tanhDerivative(float x)
{
    float t = std::tanh(x);
    return 1.0f - t * t;
}

// ─── Layer ────────────────────────────────────────────────────────────────────

Layer::Layer(int inputSize, int outputSize)
    : inputSize(inputSize)
    , outputSize(outputSize)
{
    weights.resize(outputSize * inputSize, 0.0f);
    biases.resize(outputSize, 0.0f);
    weightGradients.resize(outputSize * inputSize, 0.0f);
    biasGradients.resize(outputSize, 0.0f);
    input.resize(inputSize, 0.0f);
    preActivation.resize(outputSize, 0.0f);
    output.resize(outputSize, 0.0f);

    initialiseWeights();
}

void Layer::initialiseWeights()
{
    // Xavier (Glorot) initialisation:
    // Weights drawn from uniform distribution [-limit, limit]
    // limit = sqrt(6 / (inputSize + outputSize))
    //
    // The intuition: as the network gets deeper, activations can
    // explode (grow huge) or vanish (shrink to zero) if weights are
    // too large or too small. Xavier scales weights so the variance
    // of activations stays roughly constant across layers.
    // This makes training dramatically more stable.
    float limit = std::sqrt(6.0f / (inputSize + outputSize));

    for (float& w : weights)
    {
        float r = static_cast<float>(std::rand()) / RAND_MAX;
        w = (r * 2.0f - 1.0f) * limit;
    }

    // Biases start at zero — they will be learned from data
    std::fill(biases.begin(), biases.end(), 0.0f);
}

// ─── Layer Forward Pass ───────────────────────────────────────────────────────
std::vector<float> Layer::forward(
    const std::vector<float>& inputVec,
    std::function<float(float)> activationFn)
{
    assert(static_cast<int>(inputVec.size()) == inputSize);

    // Cache input for backprop — we need it to compute dL/dW
    input = inputVec;

    // z = W * x + b
    // For each output neuron i:
    // z[i] = sum over j of (weights[i*inputSize + j] * input[j]) + bias[i]
    for (int i = 0; i < outputSize; ++i)
    {
        float sum = biases[i];
        for (int j = 0; j < inputSize; ++j)
            sum += weights[i * inputSize + j] * input[j];
        preActivation[i] = sum;
    }

    // a = activation(z) — applied elementwise
    for (int i = 0; i < outputSize; ++i)
        output[i] = activationFn(preActivation[i]);

    return output;
}

// ─── Layer Backward Pass ──────────────────────────────────────────────────────
std::vector<float> Layer::backward(
    const std::vector<float>& upstreamGradient,
    std::function<float(float)> activationDerivativeFn)
{
    assert(static_cast<int>(upstreamGradient.size()) == outputSize);

    // Step 1: dL/dz = dL/da * activation'(z)
    // The upstream gradient tells us how loss changes with the layer output
    // The activation derivative tells us how output changes with pre-activation
    // Chain rule multiplies them together elementwise
    std::vector<float> dz(outputSize);
    for (int i = 0; i < outputSize; ++i)
        dz[i] = upstreamGradient[i] * activationDerivativeFn(preActivation[i]);

    // Step 2: dL/dW[i][j] = dL/dz[i] * input[j]
    // The weight connecting input j to output i contributed dz[i] * input[j]
    // to the output. Accumulate (+=) because we sum gradients over a batch.
    for (int i = 0; i < outputSize; ++i)
        for (int j = 0; j < inputSize; ++j)
            weightGradients[i * inputSize + j] += dz[i] * input[j];

    // Step 3: dL/db[i] = dL/dz[i]
    // Bias gradient equals the pre-activation gradient directly
    for (int i = 0; i < outputSize; ++i)
        biasGradients[i] += dz[i];

    // Step 4: dL/dx[j] = sum over i of (W[i][j] * dL/dz[i])
    // This is the gradient passed to the layer below
    // It tells the previous layer how changing its output affects total loss
    std::vector<float> dx(inputSize, 0.0f);
    for (int i = 0; i < outputSize; ++i)
        for (int j = 0; j < inputSize; ++j)
            dx[j] += weights[i * inputSize + j] * dz[i];

    return dx;
}

void Layer::applyGradients(float learningRate)
{
    // Gradient ascent: θ ← θ + α * ∇J
    // We are maximising reward so we add the gradient
    for (int i = 0; i < static_cast<int>(weights.size()); ++i)
        weights[i] += learningRate * weightGradients[i];

    for (int i = 0; i < outputSize; ++i)
        biases[i] += learningRate * biasGradients[i];
}

void Layer::zeroGradients()
{
    std::fill(weightGradients.begin(), weightGradients.end(), 0.0f);
    std::fill(biasGradients.begin(), biasGradients.end(), 0.0f);
}

// ─── NeuralNetwork ────────────────────────────────────────────────────────────

NeuralNetwork::NeuralNetwork(int inputSize, int hiddenSize, int outputSize)
{
    // Three layers:
    // input → hidden1 (ReLU)
    // hidden1 → hidden2 (ReLU)
    // hidden2 → output (sigmoid for throttle, tanh for gimbal)
    layers.emplace_back(inputSize,  hiddenSize);
    layers.emplace_back(hiddenSize, hiddenSize);
    layers.emplace_back(hiddenSize, outputSize);
}

// ─── NeuralNetwork Forward Pass ───────────────────────────────────────────────
std::vector<float> NeuralNetwork::forward(const std::vector<float>& input)
{
    std::vector<float> activation = input;

    // Hidden layers — ReLU activation
    for (int i = 0; i < static_cast<int>(layers.size()) - 1; ++i)
        activation = layers[i].forward(activation, relu);

    // Output layer — mixed activations
    // We need elementwise control: sigmoid for throttle, tanh for gimbal
    // So we compute the pre-activation manually and apply per-neuron
    Layer& outputLayer = layers.back();
    outputLayer.forward(activation,
        [](float x) { return x; } );
