#pragma once
#include <vector>
#include <cstddef>
#include <random>

enum class ActivationType {
    Sigmoid,
    ReLU,
    Tanh,
    Linear
};

class Neuron {
public:
    Neuron(std::size_t inputCount, std::mt19937& generator,
        ActivationType activationType
    );

    double activate(const std::vector<double>& inputs);
    double activationDerivative() const;

    double output() const;
    double weightedSum() const;
    ActivationType activationType() const;

    const std::vector<double>& weights() const;
    double bias() const;

    void updateWeights(
        const std::vector<double>& inputs,
        double delta,
        double learningRate
    );

    void updateBias(double delta, double learningRate);

    void applyWeightGradients(
        const std::vector<double>& weightGradients,
        double learningRate
    );

private:
    std::vector<double> weights_;
    double bias_;
    ActivationType activationType_;

    double weightedSum_;
    double output_;

    static double sigmoid(double value);
    double applyActivation(double value) const;
};