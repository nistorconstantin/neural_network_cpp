#include "Network.h"

#include <cmath>
#include <stdexcept>

Network::Network(
    const std::vector<std::size_t>& layerSizes,
    double learningRate
):
    layers_(),
    learningRate_(learningRate),
    lastLoss_(0.0) 
{
    if (layerSizes.size() < 2) 
    {
        throw std::invalid_argument(
            "A neural network needs at least an input and output layer"
        );
    }

    std::mt19937 generator(42);

    layers_.reserve(layerSizes.size() - 1);

    for (std::size_t i = 1; i < layerSizes.size(); ++i) {
        layers_.emplace_back(
            layerSizes[i],
            layerSizes[i - 1],
            generator
        );
    }
}

Network::Network(
    const std::vector<std::size_t>& layerSizes,
    double learningRate, 
    const std::vector<ActivationType>& layerActivations
):
    layers_(),
    learningRate_(learningRate),
    lastLoss_(0.0)
{
    if (layerSizes.size() < 2)
    {
        throw std::invalid_argument(
            "A neural network needs at least an input and output layer"
        );
    }
    std::mt19937 generator(42);

    for (std::size_t i = 1; i < layerSizes.size(); ++i) {
        // layerActivations can map to hidden + output layers (size = layerSizes.size() - 1)
        ActivationType act = (i - 1 < layerActivations.size())
            ? layerActivations[i - 1]
            : ActivationType::Sigmoid;

        layers_.emplace_back(
            layerSizes[i],
            layerSizes[i - 1],
            generator,
            act
        );
    }
}

std::vector<double> Network::predict(
    const std::vector<double>& input
) {
    std::vector<double> activations = input;

    for (Layer& layer : layers_) {
        activations = layer.forward(activations);
    }

    return activations;
}

double Network::train(const std::vector<double>& input, const std::vector<double>& target ) {
    const std::vector<double> output = predict(input);

    lastLoss_ = meanSquaredError(output, target);

    // Compute output-layer delta.
    std::vector<double> nextDelta =
        computeOutputDelta(output, target);

    // Store the delta for every trainable layer.
    std::vector<std::vector<double>> deltas(layers_.size());
    deltas.back() = std::move(nextDelta);

    // Backpropagate deltas only; do not update weights yet.
    for (std::size_t layerIndex = layers_.size() - 1; layerIndex > 0; --layerIndex) {
        const Layer& currentLayer = layers_[layerIndex];
        Layer& previousLayer = layers_[layerIndex - 1];

        deltas[layerIndex - 1] = computeHiddenDelta(
            previousLayer,
            currentLayer,
            deltas[layerIndex]
        );
    }

    // Now update all layers using their correct deltas.
    std::vector<double> currentInputs = input;

    for (std::size_t layerIndex = 0; layerIndex < layers_.size(); ++layerIndex) {
        updateLayer(
            layers_[layerIndex],
            currentInputs,
            deltas[layerIndex]
        );

        currentInputs = layers_[layerIndex].activations();
    }

    return lastLoss_;
}

double Network::lastLoss() const {
    return lastLoss_;
}

double Network::sigmoid(double value) {
    return 1.0 / (1.0 + std::exp(-value));
}

double Network::sigmoidDerivativeFromOutput(double output) {
    return output * (1.0 - output);
}

double Network::meanSquaredError(
    const std::vector<double>& predicted,
    const std::vector<double>& target
) {
    if (predicted.size() != target.size()) {
        throw std::invalid_argument(
            "Prediction and target sizes do not match"
        );
    }

    double loss = 0.0;

    for (std::size_t i = 0; i < predicted.size(); ++i) {
        double difference = target[i] - predicted[i];
        loss += difference * difference;
    }

    return loss / static_cast<double>(predicted.size());
}

std::vector<double> Network::computeOutputDelta(
    const std::vector<double>& output,
    const std::vector<double>& target
) {
    if (output.size() != target.size()) {
        throw std::invalid_argument(
            "Output and target sizes do not match"
        );
    }

    const Layer& outputLayer = layers_.back();
    std::vector<double> delta(output.size());

    for (std::size_t i = 0; i < output.size(); ++i) {
        double error = target[i] - output[i];

        delta[i] = error * outputLayer.neurons()[i].activationDerivative();
    }

    return delta;
}

std::vector<double> Network::computeHiddenDelta(
    const Layer& currentLayer,
    const Layer& nextLayer,
    const std::vector<double>& nextDelta
) {
    std::vector<double> delta(currentLayer.size(), 0.0);

    for (std::size_t currentNeuron = 0;
        currentNeuron < currentLayer.size();
        ++currentNeuron) {

        double weightedError = 0.0;

        for (std::size_t nextNeuron = 0;
            nextNeuron < nextLayer.size();
            ++nextNeuron) {

            weightedError +=
                nextDelta[nextNeuron] *
                nextLayer.neurons()[nextNeuron]
                .weights()[currentNeuron];
        }

        delta[currentNeuron] =
            weightedError *
            sigmoidDerivativeFromOutput(
                currentLayer.activations()[currentNeuron]
            );
    }

    return delta;
}

void Network::updateLayer(
    Layer& layer,
    const std::vector<double>& inputs,
    const std::vector<double>& deltas
) {
    if (layer.size() != deltas.size()) {
        throw std::invalid_argument(
            "Layer size and delta size do not match"
        );
    }

    for (std::size_t neuronIndex = 0;
        neuronIndex < layer.size();
        ++neuronIndex) {
        Neuron& neuron = layer.neurons()[neuronIndex];

        neuron.updateWeights(
            inputs,
            deltas[neuronIndex],
            learningRate_
        );

        neuron.updateBias(
            deltas[neuronIndex],
            learningRate_
        );
    }
}