#pragma once
#include "Layer.h"

#include <vector>
#include <cstddef>
#include <random>

enum class ErrorFunctionType {
    MSE,
    MAE,
    BCE,
    Huber
};

struct LossConfig {
    ErrorFunctionType type = ErrorFunctionType::MSE;
    double huberDelta = 0.5;
};

class Network {
public:
    Network(
        const std::vector<std::size_t>& layerSizes,
        double learningRate);
    Network(
        const std::vector<std::size_t>& layerSizes,
        double learningRate,
        const std::vector<ActivationType>& layerActivations = {}
    );

    std::vector<double> predict(const std::vector<double>& input);

    double train(
        const std::vector<double>& input,
        const std::vector<double>& target,
        const LossConfig& lossConfig = {}
    );

    double trainBatch(
        const std::vector<std::vector<double>>& inputs,
        const std::vector<std::vector<double>>& targets,
        const LossConfig& lossConfig = {}
    );

    double lastLoss() const;

    const std::vector<Layer>& layers() const { return layers_; }

private:
    std::vector<Layer> layers_;
    double learningRate_;
    double lastLoss_;

    static double sigmoid(double value);

    static double meanSquaredError(
        const std::vector<double>& predicted,
        const std::vector<double>& target
    );
    std::vector<double> computeOutputDelta(
        const std::vector<double>& output,
        const std::vector<double>& target,
        const LossConfig& lossConfig
    );
    std::vector<double> computeHiddenDelta(
        const Layer& currentLayer,
        const Layer& nextLayer,
        const std::vector<double>& nextDelta
    );

    void updateLayer(
        Layer& layer,
        const std::vector<double>& inputs,
        const std::vector<double>& deltas
    );
};