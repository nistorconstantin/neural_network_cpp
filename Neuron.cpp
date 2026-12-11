#include "Neuron.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

Neuron::Neuron(
    std::size_t inputCount,
    std::mt19937& generator,
    ActivationType activationType
):
    weights_(inputCount, 0.0),
    bias_(0.0),
    activationType_(activationType),
    weightedSum_(0.0),
    output_(0.0) {
    if (inputCount == 0) {
        throw std::invalid_argument(
            "A neuron must have at least one input"
        );
    }

    std::uniform_real_distribution<double> distribution(-1.0, 1.0);

    for (double& weight : weights_) {
        weight = distribution(generator);
    }
}

double Neuron::activate(const std::vector<double>& inputs) {
    if (inputs.size() != weights_.size()) {
        throw std::invalid_argument(
            "Input size does not match neuron weight count"
        );
    }

    weightedSum_ = bias_;

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        weightedSum_ += weights_[i] * inputs[i];
    }

    output_ = applyActivation(weightedSum_);

    return output_;
}

double Neuron::activationDerivative() const
{
    switch (activationType_) {
    case ActivationType::Sigmoid:
        return output_ * (1.0 - output_);
    case ActivationType::ReLU:
        return weightedSum_ > 0.0 ? 1.0 : 0.0;
    case ActivationType::Tanh:
        return 1.0 - (output_ * output_);
    case ActivationType::Linear:
        return 1.0;
    }

    return 0.0;
}

double Neuron::output() const {
    return output_;
}

double Neuron::weightedSum() const {
    return weightedSum_;
}

ActivationType Neuron::activationType() const
{
    return activationType_;
}

const std::vector<double>& Neuron::weights() const {
    return weights_;
}

double Neuron::bias() const {
    return bias_;
}

void Neuron::updateWeights(
    const std::vector<double>& inputs,
    double delta,
    double learningRate
) {
    if (inputs.size() != weights_.size()) {
        throw std::invalid_argument(
            "Input size does not match neuron weight count"
        );
    }

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        weights_[i] += learningRate * delta * inputs[i];
    }
}

void Neuron::updateBias(double delta, double learningRate) {
    bias_ += learningRate * delta;
}

void Neuron::applyWeightGradients(
    const std::vector<double>& weightGradients,
    double learningRate)
{
    if (weightGradients.size() != weights_.size()) {
        throw std::invalid_argument(
            "Weight gradient count does not match neuron weight count"
        );
    }

    for (std::size_t i = 0; i < weights_.size(); ++i) {
        weights_[i] += learningRate * weightGradients[i];
    }
}

double Neuron::sigmoid(double value) {
    constexpr double kMaxExpArg = 500.0;
    double clamped = std::clamp(value, -kMaxExpArg, kMaxExpArg);
    return 1.0 / (1.0 + std::exp(-clamped));
}

double Neuron::applyActivation(double value) const
{
    switch (activationType_) {
    case ActivationType::Sigmoid:
        return sigmoid(value);
    case ActivationType::ReLU:
        return std::max(0.0, value);
    case ActivationType::Tanh:
        return std::tanh(value);
    case ActivationType::Linear:
        return value;
    }

    return value;
}
