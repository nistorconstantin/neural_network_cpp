#pragma once

#include "Neuron.h"

#include <vector>
#include <cstddef>
#include <random>

class Layer {
public:
    Layer(
        std::size_t neuronCount,
        std::size_t inputCount,
        std::mt19937& generator,
        ActivationType activationType = ActivationType::Sigmoid
    );

    std::vector<double> forward(const std::vector<double>& inputs);

    const std::vector<double>& activations() const;

    const std::vector<Neuron>& neurons() const;
    std::vector<Neuron>& neurons();

    std::size_t size() const;

private:
    std::vector<Neuron> neurons_;
    std::vector<double> activations_;
};