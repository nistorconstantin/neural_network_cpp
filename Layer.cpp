#include "Layer.h"

Layer::Layer(
    std::size_t neuronCount,
    std::size_t inputCount, 
    std::mt19937& generator,
    ActivationType activationType
) :
    neurons_(),
    activations_(neuronCount, 0.0)
{
    neurons_.reserve(neuronCount);
    for (std::size_t i = 0; i < neuronCount; ++i) {
        neurons_.emplace_back(inputCount, generator, activationType);
    }
}

std::vector<double> Layer::forward(
    const std::vector<double>& inputs
) {
    for (std::size_t i = 0; i < neurons_.size(); ++i) {
        activations_[i] = neurons_[i].activate(inputs);
    }

    return activations_;
}

const std::vector<double>& Layer::activations() const {
    return activations_;
}

const std::vector<Neuron>& Layer::neurons() const {
    return neurons_;
}

std::vector<Neuron>& Layer::neurons() {
    return neurons_;
}

std::size_t Layer::size() const {
    return neurons_.size();
}