#pragma once

#include "Network.h"

#include <SDL3/SDL.h>

#include <cstddef>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace solid_xor_gui {

    enum class ErrorFunctionType {
        MSE,
        MAE,
        BCE,
        Huber
    };

    const char* errorFunctionName(ErrorFunctionType fn);
    double computeErrorValue(ErrorFunctionType fn, double predicted, double target, double huberDelta = 0.5);

    struct TruthTableRow {
        std::size_t index = 0;
        std::vector<double> inputs; // 4 bits
        double target = 0.0;
        double predicted = 0.0;
        double error = 0.0;
    };

    class XorDataset {
    public:
        static std::vector<std::pair<std::vector<double>, std::vector<double>>> build4BitTable();
    };

    struct SimulationSnapshot {
        std::vector<std::size_t> layerSizes;
        std::vector<ActivationType> activations;
        ErrorFunctionType errorFunction = ErrorFunctionType::MSE;
        double learningRate = 0.5;
        int currentEpoch = 0;
        int targetEpochs = 15000;
        int stepsPerFrame = 80;
        double currentLoss = 0.0;
        bool autoTrain = false;
        std::vector<double> liveInputs{ 0.0, 0.0, 0.0, 0.0 };
        std::vector<double> lossHistory;
        const Network* network = nullptr;
    };

    class IStateProvider {
    public:
        virtual ~IStateProvider() = default;
        virtual SimulationSnapshot snapshot() const = 0;
        virtual double predict(const std::vector<double>& inputs) const = 0;
        virtual std::vector<TruthTableRow> evaluateTruthTable() const = 0;
    };

    class ITrainingControl {
    public:
        virtual ~ITrainingControl() = default;
        virtual void toggleAutoTrain() = 0;
        virtual void setAutoTrain(bool enabled) = 0;
        virtual void stepEpochs(int count) = 0;
        virtual void reset() = 0;
        virtual void toggleLiveBit(std::size_t index) = 0;
        virtual void setLiveInputs(const std::vector<double>& inputs) = 0;
        virtual void tick() = 0;
    };

    class ITopologyControl {
    public:
        virtual ~ITopologyControl() = default;
        virtual void applyTopology(
            const std::vector<std::size_t>& newLayerSizes,
            const std::vector<ActivationType>& newActivations,
            double newLearningRate
        ) = 0;
    };

    class IErrorControl {
    public:
        virtual ~IErrorControl() = default;
        virtual void setErrorFunction(ErrorFunctionType fn) = 0;
    };

    class XorTrainerController final
        : public IStateProvider,
        public ITrainingControl,
        public ITopologyControl,
        public IErrorControl {
    public:
        XorTrainerController(
            std::vector<std::size_t> hiddenAndOutSizes,
            std::vector<ActivationType> activations,
            double learningRate,
            int targetEpochs,
            int stepsPerFrame,
            ErrorFunctionType errorFunction = ErrorFunctionType::MSE
        );

        void reset() override;
        void stepEpochs(int count) override;
        void toggleAutoTrain() override;
        void setAutoTrain(bool enabled) override;
        void toggleLiveBit(std::size_t index) override;
        void setLiveInputs(const std::vector<double>& inputs) override;
        void tick() override;
        void applyTopology(
            const std::vector<std::size_t>& newLayerSizes,
            const std::vector<ActivationType>& newActivations,
            double newLearningRate
        ) override;
        void setErrorFunction(ErrorFunctionType fn) override;

        SimulationSnapshot snapshot() const override;
        double predict(const std::vector<double>& inputs) const override;
        std::vector<TruthTableRow> evaluateTruthTable() const override;

    private:
        double computeDatasetError() const;
        std::vector<std::size_t> fitIoDimensions(const std::vector<std::size_t>& candidateSizes) const;
        std::vector<ActivationType> normalizeActivations(
            std::size_t numLayers,
            const std::vector<ActivationType>& candidate
        ) const;

        std::vector<std::size_t> layerSizes_;
        std::vector<ActivationType> activations_;
        ErrorFunctionType errorFunction_;
        double learningRate_;
        int targetEpochs_;
        int stepsPerFrame_;
        int currentEpoch_ = 0;
        double currentLoss_ = 0.0;
        bool autoTrain_ = false;

        std::vector<double> liveInputs_{ 0.0, 0.0, 0.0, 0.0 };
        std::vector<double> lossHistory_;
        std::vector<std::pair<std::vector<double>, std::vector<double>>> dataset_;
        std::unique_ptr<Network> net_;
        std::mt19937 rng_{ 123 };
        std::vector<std::size_t> indices_;
    };

    struct PointerState {
        float x = 0.0f;
        float y = 0.0f;
    };

    class IRenderPanel {
    public:
        virtual ~IRenderPanel() = default;
        virtual void render(
            SDL_Renderer* renderer,
            const SDL_FRect& bounds,
            const IStateProvider& state,
            const PointerState& pointer
        ) = 0;
    };

    class NetworkGraphPanel final : public IRenderPanel {
    public:
        void render(
            SDL_Renderer* renderer,
            const SDL_FRect& bounds,
            const IStateProvider& state,
            const PointerState& pointer
        ) override;
    };

    class LossChartPanel final : public IRenderPanel {
    public:
        void render(
            SDL_Renderer* renderer,
            const SDL_FRect& bounds,
            const IStateProvider& state,
            const PointerState& pointer
        ) override;
    };

    class TruthTablePanel final : public IRenderPanel {
    public:
        const std::vector<std::pair<SDL_FRect, std::vector<double>>>& clickableRows() const;

        void render(
            SDL_Renderer* renderer,
            const SDL_FRect& bounds,
            const IStateProvider& state,
            const PointerState& pointer
        ) override;

    private:
        std::vector<std::pair<SDL_FRect, std::vector<double>>> rowHitboxes_;
    };

    class ErrorFunctionDropdown final {
    public:
        static constexpr ErrorFunctionType kOptions[4]{
            ErrorFunctionType::MSE,
            ErrorFunctionType::MAE,
            ErrorFunctionType::BCE,
            ErrorFunctionType::Huber
        };

        bool isOpen() const;
        void setOpen(bool open);
        void toggleOpen();

        void renderHeader(SDL_Renderer* renderer, const SDL_FRect& anchor, ErrorFunctionType selected) const;
        void renderPopup(SDL_Renderer* renderer, const SDL_FRect& anchor, ErrorFunctionType selected) const;
        bool handleClick(float mx, float my, const SDL_FRect& anchor, IErrorControl& errorControl);

    private:
        bool open_ = false;
        SDL_FRect optionRect(const SDL_FRect& anchor, std::size_t idx) const;
    };

    class TopologyMenuPanel final {
    public:
        static constexpr std::size_t kMinHiddenLayers = 1;
        static constexpr std::size_t kMaxHiddenLayers = 5;
        static constexpr std::size_t kMinNeurons = 1;
        static constexpr std::size_t kMaxNeurons = 32;
        static constexpr double kMinLr = 0.01;
        static constexpr double kMaxLr = 2.00;
        static constexpr double kLrStep = 0.05;

        bool isOpen() const;
        void setOpen(bool open);
        void toggleOpen();
        void syncFromSnapshot(const SimulationSnapshot& snap);

        void render(SDL_Renderer* renderer, const SDL_FRect& menuRect) const;
        bool handleClick(
            float mx,
            float my,
            const SDL_FRect& menuRect,
            ITopologyControl& topologyControl,
            ITrainingControl& trainingControl
        );

    private:
        bool open_ = false;
        std::vector<std::size_t> draftLayers_{ 4, 8, 4, 1 };
        std::vector<ActivationType> draftActivations_{
            ActivationType::Tanh, ActivationType::Tanh, ActivationType::Sigmoid
        };
        double draftLearningRate_ = 0.5;

        static ActivationType cycleActivation(ActivationType current);
        void ensureDraftActivationsMatch();

        SDL_FRect lrMinusRect(const SDL_FRect& menu) const;
        SDL_FRect lrPlusRect(const SDL_FRect& menu) const;
        SDL_FRect layerMinusRect(const SDL_FRect& menu) const;
        SDL_FRect layerPlusRect(const SDL_FRect& menu) const;
        SDL_FRect neuronMinusRect(const SDL_FRect& menu, std::size_t hiddenIdx) const;
        SDL_FRect neuronPlusRect(const SDL_FRect& menu, std::size_t hiddenIdx) const;
        SDL_FRect hiddenActRect(const SDL_FRect& menu, std::size_t hiddenIdx) const;
        SDL_FRect outputActRect(const SDL_FRect& menu) const;
        SDL_FRect applyRect(const SDL_FRect& menu) const;
        SDL_FRect cancelRect(const SDL_FRect& menu) const;
    };

    struct UiLayout {
        SDL_FRect btnTrain{};
        SDL_FRect btnStep100{};
        SDL_FRect btnStep4000{};
        SDL_FRect btnReset{};
        SDL_FRect btnTopology{};
        SDL_FRect errorDropdown{};
        SDL_FRect bitButtons[4]{};
        SDL_FRect netPanel{};
        SDL_FRect lossPanel{};
        SDL_FRect tablePanel{};
        SDL_FRect topologyMenu{};
        float rightX = 0.0f;
    };

    UiLayout computeLayout(int winW, int winH);

    class SdlEventDispatcher {
    public:
        void processEvents(
            bool& running,
            PointerState& pointer,
            const UiLayout& layout,
            const TruthTablePanel& tablePanel,
            TopologyMenuPanel& topologyMenu,
            ErrorFunctionDropdown& errorDropdown,
            const IStateProvider& provider,
            ITrainingControl& trainingControl,
            ITopologyControl& topologyControl,
            IErrorControl& errorControl
        ) const;

    private:
        void handleLeftClick(
            float mx,
            float my,
            const UiLayout& layout,
            const TruthTablePanel& tablePanel,
            TopologyMenuPanel& topologyMenu,
            ErrorFunctionDropdown& errorDropdown,
            const IStateProvider& provider,
            ITrainingControl& trainingControl,
            ITopologyControl& topologyControl,
            IErrorControl& errorControl
        ) const;
    };

    namespace gfx {
        bool containsPoint(const SDL_FRect& rect, float px, float py);
        const char* activationName(ActivationType act);
        void drawPanelBox(SDL_Renderer* r, const SDL_FRect& box);
        void drawButton(SDL_Renderer* r, const SDL_FRect& rect, const char* label, bool active);
        void drawFilledCircle(SDL_Renderer* r, float cx, float cy, float rad, Uint8 cr, Uint8 cg, Uint8 cb, Uint8 ca);
        void drawCircleRing(SDL_Renderer* r, float cx, float cy, float rad, Uint8 cr, Uint8 cg, Uint8 cb, Uint8 ca);
    } // namespace gfx

} // namespace solid_xor_gui