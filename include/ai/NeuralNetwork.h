#pragma once
#include <vector>
#include <functional>
#include <string>

// A single layer in the network
// Stores weights, biases, and the intermediate values needed for backprop
struct Layer
{
    // ── Parameters (what gets learned) ────────────────────────────────────
    // weights[i][j] = weight from input neuron j to output neuron i
    // stored as flat vector row-major: index = i * inputSize + j
    std::vector<float> weights;
    std::vector<float> biases;

    // ── Gradients (accumulated during backprop) ────────────────────────────
    std::vector<float> weightGradients;
    std::vector<float> biasGradients;

    // ── Intermediate values (cached during forward pass for backprop) ──────
    std::vector<float> input;        // x — input to this layer
    std::vector<float> preActivation; // z = Wx + b — before activation
    std::vector<float> output;       // a = activation(z) — after activation

    int inputSize;
    int outputSize;

    Layer(int inputSize, int outputSize);

    // Forward pass through this layer
    // activationFn applied elementwise to z
    std::vector<float> forward(
        const std::vector<float>& input,
        std::function<float(float)> activationFn
    );

    // Backward pass through this layer
    // upstreamGradient = dL/da from the layer above
    // activationDerivative applied elementwise
    // returns dL/dx to pass to the layer below
    std::vector<float> backward(
        const std::vector<float>& upstreamGradient,
        std::function<float(float)> activationDerivativeFn
    );

    // Add accumulated gradients to parameters (gradient ascent)
    void applyGradients(float learningRate);

    // Zero out accumulated gradients before a new episode
    void zeroGradients();

    // Xavier initialisation — sets weights to small random values
    // scaled by sqrt(1/inputSize) to keep activations in a good range
    void initialiseWeights();
};

class NeuralNetwork
{
public:
    // Network architecture:
    // inputSize  → hidden1 → hidden2 → outputSize
    // ReLU          ReLU      ReLU     sigmoid/tanh
    NeuralNetwork(int inputSize, int hiddenSize, int outputSize);

    // ── Forward pass ──────────────────────────────────────────────────────
    // Returns output vector [throttle, gimbal] both in (0,1) / (-1,1)
    std::vector<float> forward(const std::vector<float>& input);

    // ── Backward pass ─────────────────────────────────────────────────────
    // outputGradient = dL/d(output) — the policy gradient signal
    void backward(const std::vector<float>& outputGradient);

    // ── Parameter update ──────────────────────────────────────────────────
    void applyGradients(float learningRate);
    void zeroGradients();

    // ── Utility ───────────────────────────────────────────────────────────
    int getInputSize()  const { return layers[0].inputSize; }
    int getOutputSize() const { return layers.back().outputSize; }

    // Save and load weights — for persisting a trained policy
    void saveWeights(const std::string& filepath) const;
    void loadWeights(const std::string& filepath);

private:
    std::vector<Layer> layers;

    // Activation functions and their derivatives
    static float relu(float x);
    static float reluDerivative(float x);
    static float sigmoid(float x);
    static float sigmoidDerivative(float x);
    static float tanhActivation(float x);
    static float tanhDerivative(float x);
};