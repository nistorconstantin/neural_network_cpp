#pragma once

#include "Network.h"

#include <SDL3/SDL.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace solid_xor_gui {

    enum class ErrorFunctionType {
        MSE,
        MAE,
        BCE,
        Huber
    };

    enum class SystemRegimeType {
        Damped,
        Oscillatory,
        Unstable
    };

    enum class ControlScheduleType {
        Constant,
        SineWave,
        StepImpulse
    };

    struct ControlScheduleParams {
        double sineAmp = 0.75;
        double sineFreq = 0.45;
        std::size_t impulseStartStep = 4;
        double impulseJump = 0.90;
    };

    const char* errorFunctionName(ErrorFunctionType fn);
    const char* systemRegimeName(SystemRegimeType regime);
    const char* controlScheduleName(ControlScheduleType sched);
    double computeErrorValue(ErrorFunctionType fn, double predicted, double target, double huberDelta = 0.5);

    struct TrajectorySample {
        std::size_t step = 0;
        std::vector<double> state;     // x_t
        std::vector<double> control;   // u_t at timeStep
        std::vector<double> nextState; // x_{t+1} (true target)
        std::vector<double> predicted; // y_hat_{t+1}
        double error = 0.0;
    };

    struct NeuronSnapshot {
        double output = 0.0;
        double weightedSum = 0.0;
        double bias = 0.0;
        std::vector<double> weights;
    };

    struct LayerSnapshot {
        std::vector<NeuronSnapshot> neurons;
    };

    struct NetworkGraphSnapshot {
        std::vector<LayerSnapshot> layers;
    };

    class ControlSchedule {
    public:
        explicit ControlSchedule(
            ControlScheduleType type = ControlScheduleType::Constant,
            ControlScheduleParams params = {}
        );

        ControlScheduleType type() const { return type_; }
        void setType(ControlScheduleType type) { type_ = type; }
        ControlScheduleType nextType() const;

        const ControlScheduleParams& params() const { return params_; }
        void setParams(const ControlScheduleParams& params);

        std::vector<double> evaluate(
            const std::vector<double>& baseControl,
            std::size_t timeStep
        ) const;

    private:
        ControlScheduleType type_ = ControlScheduleType::Constant;
        ControlScheduleParams params_{};
    };

    class IDynamicsModel {
    public:
        virtual ~IDynamicsModel() = default;
        virtual std::size_t stateDim() const = 0;
        virtual std::size_t controlDim() const = 0;
        virtual std::vector<double> step(
            const std::vector<double>& state,
            const std::vector<double>& control,
            std::size_t timeStep
        ) const = 0;
        virtual std::vector<std::pair<std::vector<double>, std::vector<double>>> generateDataset(
            std::size_t numTrajectories,
            std::size_t horizon,
            const ControlSchedule& schedule,
            std::mt19937& rng
        ) const = 0;
    };

    // Discrete-time controlled linear system: x_{t+1} = A * x_t + B * u_t + b
    class ControlledLinearDynamics final : public IDynamicsModel {
    public:
        ControlledLinearDynamics(
            std::vector<std::vector<double>> matrixA,
            std::vector<std::vector<double>> matrixB,
            std::vector<double> biasVec = {}
        );

        static ControlledLinearDynamics fromRegime(SystemRegimeType regime);

        std::size_t stateDim() const override;
        std::size_t controlDim() const override;
        std::vector<double> step(
            const std::vector<double>& state,
            const std::vector<double>& control,
            std::size_t timeStep
        ) const override;
        std::vector<std::pair<std::vector<double>, std::vector<double>>> generateDataset(
            std::size_t numTrajectories,
            std::size_t horizon,
            const ControlSchedule& schedule,
            std::mt19937& rng
        ) const override;

        static std::vector<double> packInput(
            const std::vector<double>& state,
            const std::vector<double>& control
        );

    private:
        std::vector<std::vector<double>> A_; // n x n
        std::vector<std::vector<double>> B_; // n x m
        std::vector<double> b_;              // n
    };

    class DynamicsEvaluator {
    public:
        std::vector<TrajectorySample> rolloutClosedLoop(
            Network& net,
            const IDynamicsModel& dynamics,
            const std::vector<double>& initialState,
            const std::vector<double>& baseControl,
            const ControlSchedule& schedule,
            std::size_t steps,
            ErrorFunctionType errFn
        ) const;
    };

    struct SimulationSnapshot {
        std::vector<std::size_t> layerSizes;
        std::vector<ActivationType> activations;
        ErrorFunctionType errorFunction = ErrorFunctionType::MSE;
        SystemRegimeType regime = SystemRegimeType::Damped;
        ControlScheduleType scheduleType = ControlScheduleType::Constant;
        ControlScheduleParams scheduleParams{};
        double learningRate = 0.015;
        int currentEpoch = 0;
        int targetEpochs = 15000;
        int stepsPerFrame = 60;
        std::size_t rolloutSteps = 16;
        double currentLoss = 0.0;
        bool autoTrain = false;
        std::vector<double> liveState;
        std::vector<double> liveBaseControl;
        std::vector<double> liveScheduledControl;
        std::vector<double> lossHistory;
        NetworkGraphSnapshot graphSnapshot;
        const ControlledLinearDynamics* dynamics = nullptr;
    };

    class IStateProvider {
    public:
        virtual ~IStateProvider() = default;
        virtual SimulationSnapshot snapshot() const = 0;
        virtual std::size_t rolloutSteps() const = 0;
        virtual std::vector<double> predictNextState(
            const std::vector<double>& state,
            const std::vector<double>& control
        ) const = 0;
        virtual std::vector<TrajectorySample> rolloutFromLiveState(std::size_t steps) const = 0;
    };

    class ITrainingControl {
    public:
        virtual ~ITrainingControl() = default;
        virtual void toggleAutoTrain() = 0;
        virtual void setAutoTrain(bool enabled) = 0;
        virtual void stepEpochs(int count) = 0;
        virtual void reset() = 0;
        virtual void setLiveStateCoord(std::size_t index, double value) = 0;
        virtual void setLiveState(const std::vector<double>& state) = 0;
        virtual void setLiveControlCoord(std::size_t index, double value) = 0;
        virtual void cycleControlSchedule() = 0;
        virtual void setRolloutSteps(std::size_t steps) = 0;
        virtual void tick() = 0;
    };

    class ITopologyControl {
    public:
        virtual ~ITopologyControl() = default;
        virtual void applyTopology(
            const std::vector<std::size_t>& newLayerSizes,
            const std::vector<ActivationType>& newActivations,
            double newLearningRate,
            SystemRegimeType newRegime
        ) = 0;
    };

    class IErrorControl {
    public:
        virtual ~IErrorControl() = default;
        virtual void setErrorFunction(ErrorFunctionType fn) = 0;
    };

    class IScheduleControl {
    public:
        virtual ~IScheduleControl() = default;
        virtual void applySchedule(ControlScheduleType type, const ControlScheduleParams& params) = 0;
    };

    class ControlledDynamicsController final
        : public IStateProvider,
        public ITrainingControl,
        public ITopologyControl,
        public IErrorControl,
        public IScheduleControl {
    public:
        static constexpr std::size_t kMinRolloutSteps = 4;
        static constexpr std::size_t kMaxRolloutSteps = 32;
        static constexpr std::size_t kDefaultRolloutSteps = 16;

        ControlledDynamicsController(
            std::vector<std::size_t> hiddenAndOutSizes,
            std::vector<ActivationType> activations,
            double learningRate,
            int targetEpochs,
            int stepsPerFrame,
            SystemRegimeType regime = SystemRegimeType::Damped,
            ErrorFunctionType errorFunction = ErrorFunctionType::MSE,
            ControlScheduleType scheduleType = ControlScheduleType::Constant,
            ControlScheduleParams scheduleParams = {},
            std::size_t rolloutSteps = kDefaultRolloutSteps
        );

        ~ControlledDynamicsController() override;

        void reset() override;
        void stepEpochs(int count) override;
        void toggleAutoTrain() override;
        void setAutoTrain(bool enabled) override;
        void setLiveStateCoord(std::size_t index, double value) override;
        void setLiveState(const std::vector<double>& state) override;
        void setLiveControlCoord(std::size_t index, double value) override;
        void cycleControlSchedule() override;
        void setRolloutSteps(std::size_t steps) override;
        void tick() override;
        void applyTopology(
            const std::vector<std::size_t>& newLayerSizes,
            const std::vector<ActivationType>& newActivations,
            double newLearningRate,
            SystemRegimeType newRegime
        ) override;
        void setErrorFunction(ErrorFunctionType fn) override;
        void applySchedule(ControlScheduleType type, const ControlScheduleParams& params) override;

        SimulationSnapshot snapshot() const override;
        std::size_t rolloutSteps() const override;
        std::vector<double> predictNextState(
            const std::vector<double>& state,
            const std::vector<double>& control
        ) const override;
        std::vector<TrajectorySample> rolloutFromLiveState(std::size_t steps) const override;

    private:
        void workerLoop();
        void rebuildDatasetLocked();
        void resetLocked();
        double computeDatasetErrorLocked() const;
        std::vector<std::size_t> fitIoDimensions(const std::vector<std::size_t>& candidateSizes) const;
        std::vector<ActivationType> normalizeActivations(
            std::size_t numLayers,
            const std::vector<ActivationType>& candidate
        ) const;

        mutable std::mutex mtx_;
        std::condition_variable cv_;
        std::atomic<bool> stopWorker_{ false };
        int queuedEpochs_ = 0;

        SystemRegimeType regime_;
        ControlSchedule schedule_;
        ControlledLinearDynamics dynamics_;
        std::vector<std::size_t> layerSizes_;
        std::vector<ActivationType> activations_;
        ErrorFunctionType errorFunction_;
        double learningRate_;
        int targetEpochs_;
        int stepsPerFrame_;
        std::size_t rolloutSteps_ = kDefaultRolloutSteps;
        int currentEpoch_ = 0;
        double currentLoss_ = 0.0;
        bool autoTrain_ = false;

        std::vector<double> liveState_{ 1.0, -0.5, 0.5, 0.25 };
        std::vector<double> liveBaseControl_{ 0.5, -0.25 };
        std::vector<double> lossHistory_;
        std::vector<std::pair<std::vector<double>, std::vector<double>>> dataset_;
        std::unique_ptr<Network> net_;
        std::mt19937 rng_{ 123 };
        std::vector<std::size_t> indices_;
        DynamicsEvaluator evaluator_;
        std::thread worker_;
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

    class TrajectoryPlotPanel final : public IRenderPanel {
    public:
        void render(
            SDL_Renderer* renderer,
            const SDL_FRect& bounds,
            const IStateProvider& state,
            const PointerState& pointer
        ) override;
    };

    class TrajectoryPanel final : public IRenderPanel {
    public:
        const std::vector<std::pair<SDL_FRect, std::vector<double>>>& clickableSamples() const;

        void render(
            SDL_Renderer* renderer,
            const SDL_FRect& bounds,
            const IStateProvider& state,
            const PointerState& pointer
        ) override;

    private:
        std::vector<std::pair<SDL_FRect, std::vector<double>>> sampleHitboxes_;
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

    class ScheduleMenuPanel final {
    public:
        static constexpr double kMinAmp = 0.05;
        static constexpr double kMaxAmp = 2.00;
        static constexpr double kAmpStep = 0.05;
        static constexpr double kMinFreq = 0.05;
        static constexpr double kMaxFreq = 1.50;
        static constexpr double kFreqStep = 0.05;
        static constexpr std::size_t kMaxImpulseStep = 15;

        bool isOpen() const;
        void setOpen(bool open);
        void toggleOpen();
        void syncFromSnapshot(const SimulationSnapshot& snap);

        void render(SDL_Renderer* renderer, const SDL_FRect& menuRect) const;
        bool handleClick(float mx, float my, const SDL_FRect& menuRect, IScheduleControl& scheduleControl);

    private:
        bool open_ = false;
        ControlScheduleType draftType_ = ControlScheduleType::SineWave;
        ControlScheduleParams draftParams_{};

        static ControlScheduleType cycleType(ControlScheduleType t);

        SDL_FRect typeRect(const SDL_FRect& menu) const;
        SDL_FRect ampMinusRect(const SDL_FRect& menu) const;
        SDL_FRect ampPlusRect(const SDL_FRect& menu) const;
        SDL_FRect freqMinusRect(const SDL_FRect& menu) const;
        SDL_FRect freqPlusRect(const SDL_FRect& menu) const;
        SDL_FRect stepMinusRect(const SDL_FRect& menu) const;
        SDL_FRect stepPlusRect(const SDL_FRect& menu) const;
        SDL_FRect applyRect(const SDL_FRect& menu) const;
        SDL_FRect closeRect(const SDL_FRect& menu) const;
    };

    class TopologyMenuPanel final {
    public:
        static constexpr std::size_t kMinHiddenLayers = 1;
        static constexpr std::size_t kMaxHiddenLayers = 5;
        static constexpr std::size_t kMinNeurons = 1;
        static constexpr std::size_t kMaxNeurons = 32;
        static constexpr double kMinLr = 0.001;
        static constexpr double kMaxLr = 0.200;
        static constexpr double kLrStep = 0.005;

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
        SystemRegimeType draftRegime_ = SystemRegimeType::Damped;
        std::vector<std::size_t> draftLayers_{ 6, 16, 16, 4 };
        std::vector<ActivationType> draftActivations_{
            ActivationType::Linear, ActivationType::Linear, ActivationType::Linear
        };
        double draftLearningRate_ = 0.015;

        static ActivationType cycleActivation(ActivationType current);
        static SystemRegimeType cycleRegime(SystemRegimeType current);
        void ensureDraftActivationsMatch();

        SDL_FRect regimeCycleRect(const SDL_FRect& menu) const;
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
        SDL_FRect stateAdjustButtons[8]{};    // - / + for x0..x3
        SDL_FRect controlAdjustButtons[4]{};  // - / + for base u0..u1
        SDL_FRect rolloutAdjustButtons[2]{};  // - / + for rollout step count
        SDL_FRect btnSchedule{};              // Cycle Constant / SineWave / StepImpulse
        SDL_FRect btnScheduleMenu{};          // Open schedule parameter menu
        SDL_FRect netPanel{};
        SDL_FRect lossPanel{};
        SDL_FRect trajPlotPanel{};            // Visual plot of u_t and x_t over time
        SDL_FRect trajPanel{};                // Step-by-step rollout rows
        SDL_FRect topologyMenu{};
        SDL_FRect scheduleMenu{};
        float rightX = 0.0f;
    };

    UiLayout computeLayout(int winW, int winH);

    class SdlEventDispatcher {
    public:
        void processEvents(
            bool& running,
            PointerState& pointer,
            const UiLayout& layout,
            const TrajectoryPanel& trajPanel,
            TopologyMenuPanel& topologyMenu,
            ScheduleMenuPanel& scheduleMenu,
            ErrorFunctionDropdown& errorDropdown,
            const IStateProvider& provider,
            ITrainingControl& trainingControl,
            ITopologyControl& topologyControl,
            IErrorControl& errorControl,
            IScheduleControl& scheduleControl
        ) const;

    private:
        void handleLeftClick(
            float mx,
            float my,
            const UiLayout& layout,
            const TrajectoryPanel& trajPanel,
            TopologyMenuPanel& topologyMenu,
            ScheduleMenuPanel& scheduleMenu,
            ErrorFunctionDropdown& errorDropdown,
            const IStateProvider& provider,
            ITrainingControl& trainingControl,
            ITopologyControl& topologyControl,
            IErrorControl& errorControl,
            IScheduleControl& scheduleControl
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