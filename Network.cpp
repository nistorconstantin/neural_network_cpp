#include "Network.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace {

    double computeSampleLoss(
        const LossConfig& cfg,
        double predicted,
        double target
    ) {
        switch (cfg.type) {
        case ErrorFunctionType::MAE:
            return std::fabs(target - predicted);
        case ErrorFunctionType::BCE: {
            constexpr double kEps = 1e-7;
            double p = std::clamp(predicted, kEps, 1.0 - kEps);
            double y = std::clamp(target, 0.0, 1.0);
            return -(y * std::log(p) + (1.0 - y) * std::log(1.0 - p));
        }
        case ErrorFunctionType::Huber: {
            double err = std::fabs(target - predicted);
            double delta = std::max(1e-6, cfg.huberDelta);
            if (err <= delta) {
                return 0.5 * err * err;
            }
            return delta * (err - 0.5 * delta);
        }
        case ErrorFunctionType::MSE:
        default: {
            double diff = target - predicted;
            return diff * diff;
        }
        }
    }

    // Returns -d(loss)/d(predicted), matching existing `error = target - output` sign convention.
    double computeNegLossWrtPrediction(
        const LossConfig& cfg,
        double predicted,
        double target
    ) {
        switch (cfg.type) {
        case ErrorFunctionType::MAE: {
            double diff = target - predicted;
            if (diff > 0.0) return 1.0;
            if (diff < 0.0) return -1.0;
            return 0.0;
        }
        case ErrorFunctionType::BCE: {
            constexpr double kEps = 1e-7;
            double p = std::clamp(predicted, kEps, 1.0 - kEps);
            double y = std::clamp(target, 0.0, 1.0);
            return (y / p) - ((1.0 - y) / (1.0 - p));
        }
        case ErrorFunctionType::Huber: {
            double diff = target - predicted;
            double absErr = std::fabs(diff);
            double delta = std::max(1e-6, cfg.huberDelta);
            if (absErr <= delta) {
                return diff;
            }
            return (diff > 0.0) ? delta : -delta;
        }
        case ErrorFunctionType::MSE:
        default:
            return 2.0 * (target - predicted);
        }
    }

    double computeMeanLoss(
        const std::vector<double>& predicted,
        const std::vector<double>& target,
        const LossConfig& cfg
    ) {
        if (predicted.size() != target.size()) {
            throw std::invalid_argument(
                "Prediction and target sizes do not match"
            );
        }
        double total = 0.0;
        for (std::size_t i = 0; i < predicted.size(); ++i) {
            total += computeSampleLoss(cfg, predicted[i], target[i]);
        }
        return total / static_cast<double>(predicted.size());
    }

} // namespace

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

double Network::train(
    const std::vector<double>& input,
    const std::vector<double>& target,
    const LossConfig& lossConfig)
{
    const std::vector<double> output = predict(input);

    lastLoss_ = computeMeanLoss(output, target, lossConfig);

    std::vector<double> nextDelta =
        computeOutputDelta(output, target, lossConfig);

    std::vector<std::vector<double>> deltas(layers_.size());
    deltas.back() = std::move(nextDelta);

    for (std::size_t layerIndex = layers_.size() - 1; layerIndex > 0; --layerIndex) {
        const Layer& currentLayer = layers_[layerIndex];
        Layer& previousLayer = layers_[layerIndex - 1];

        deltas[layerIndex - 1] = computeHiddenDelta(
            previousLayer,
            currentLayer,
            deltas[layerIndex]
        );
    }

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

double Network::trainBatch(
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& targets,
    const LossConfig& lossConfig)
{
    if (inputs.empty() || inputs.size() != targets.size()) {
        throw std::invalid_argument(
            "Batch inputs and targets must be non-empty and equal in size"
        );
    }

    const std::size_t numLayers = layers_.size();
    std::vector<std::vector<std::vector<double>>> weightGradAcc(numLayers);
    std::vector<std::vector<double>> biasGradAcc(numLayers);

    for (std::size_t l = 0; l < numLayers; ++l) {
        biasGradAcc[l].assign(layers_[l].size(), 0.0);
        weightGradAcc[l].resize(layers_[l].size());
        for (std::size_t n = 0; n < layers_[l].size(); ++n) {
            weightGradAcc[l][n].assign(layers_[l].neurons()[n].weights().size(), 0.0);
        }
    }

    double totalLoss = 0.0;
    for (std::size_t s = 0; s < inputs.size(); ++s) {
        const std::vector<double> output = predict(inputs[s]);
        totalLoss += computeMeanLoss(output, targets[s], lossConfig);

        std::vector<std::vector<double>> deltas(numLayers);
        deltas.back() = computeOutputDelta(output, targets[s], lossConfig);
        for (std::size_t l = numLayers - 1; l > 0; --l) {
            deltas[l - 1] = computeHiddenDelta(layers_[l - 1], layers_[l], deltas[l]);
        }

        std::vector<double> curIn = inputs[s];
        for (std::size_t l = 0; l < numLayers; ++l) {
            for (std::size_t n = 0; n < layers_[l].size(); ++n) {
                const double d = deltas[l][n];
                biasGradAcc[l][n] += d;
                for (std::size_t w = 0; w < curIn.size(); ++w) {
                    weightGradAcc[l][n][w] += d * curIn[w];
                }
            }
            curIn = layers_[l].activations();
        }
    }

    const double invN = 1.0 / static_cast<double>(inputs.size());
    for (std::size_t l = 0; l < numLayers; ++l) {
        for (std::size_t n = 0; n < layers_[l].size(); ++n) {
            Neuron& nrn = layers_[l].neurons()[n];
            nrn.updateBias(biasGradAcc[l][n] * invN, learningRate_);

            const std::size_t wCount = nrn.weights().size();
            std::vector<double> avgGradW(wCount, 0.0);
            for (std::size_t w = 0; w < wCount; ++w) {
                avgGradW[w] = weightGradAcc[l][n][w] * invN;
            }
            nrn.applyWeightGradients(avgGradW, learningRate_);
        }
    }

    lastLoss_ = totalLoss * invN;
    return lastLoss_;
}

double Network::lastLoss() const {
    return lastLoss_;
}

double Network::sigmoid(double value) {
    return 1.0 / (1.0 + std::exp(-value));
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
    const std::vector<double>& target, 
    const LossConfig& lossConfig)
{
    if (output.size() != target.size()) {
        throw std::invalid_argument(
            "Output and target sizes do not match"
        );
    }

    const Layer& outputLayer = layers_.back();
    std::vector<double> delta(output.size());

    for (std::size_t i = 0; i < output.size(); ++i) {
        double negGradWrtOut = computeNegLossWrtPrediction(
            lossConfig,
            output[i],
            target[i]
        );
        delta[i] = negGradWrtOut * outputLayer.neurons()[i].activationDerivative();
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
            currentLayer.neurons()[currentNeuron].activationDerivative();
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