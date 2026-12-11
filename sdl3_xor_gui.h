#pragma once

#include "Layer.h"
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

    // Uses global ::ErrorFunctionType and ::LossConfig from Network.h so
    // both the core network and GUI layer share a single enum/config type.
    using ::ErrorFunctionType;
    using ::LossConfig;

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
        double sineAmp = 0.35;
        double sineFreq = 0.45;
        std::size_t impulseStartStep = 4;
        double impulseJump = 0.80;
    };

    const char* errorFunctionName(ErrorFunctionType fn);
    const char* systemRegimeName(SystemRegimeType regime);
    const char* controlScheduleName(ControlScheduleType sched);

    double computeErrorValue(
        ErrorFunctionType fn,
        double predicted,
        double target,
        double huberDelta = 0.5
    );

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

    struct TrajectorySample {
        std::size_t step = 0;
        std::vector<double> state;     // predCur (closed-loop predicted x_t)
        std::vector<double> trueState; // trueCur (ground-truth x_t)
        std::vector<double> control;   // u_t at timeStep
        std::vector<double> nextState; // trueNext (x_{t+1})
        std::vector<double> predicted; // predNext (y_hat_{t+1})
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
    };

    class ControlledLinearDynamics : public IDynamicsModel {
    public:
        ControlledLinearDynamics(
            std::vector<std::vector<double>> matrixA,
            std::vector<std::vector<double>> matrixB,
            std::vector<double> biasVec = {}
        );

        static ControlledLinearDynamics fromRegime(SystemRegimeType regime);

        static std::vector<double> packInput(
            const std::vector<double>& state,
            const std::vector<double>& control
        );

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
        ) const;

    private:
        std::vector<std::vector<double>> A_;
        std::vector<std::vector<double>> B_;
        std::vector<double> b_;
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
        double learningRate = 0.01;
        int currentEpoch = 0;
        int targetEpochs = 4000;
        int stepsPerFrame = 1;
        std::size_t rolloutSteps = 12;
        double currentLoss = 0.0;
        bool autoTrain = false;
        std::vector<double> liveState;
        std::vector<double> liveBaseControl;
        std::vector<double> liveScheduledControl;
        std::vector<double> lossHistory;
        std::vector<TrajectorySample> liveRollout;
        NetworkGraphSnapshot graphSnapshot;
        const IDynamicsModel* dynamicsModel = nullptr;
    };

    struct PointerState {
        float x = -1.0f;
        float y = -1.0f;
        bool leftDown = false;
        bool leftPressedThisFrame = false;
        bool leftReleasedThisFrame = false;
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
        virtual void reset() = 0;
        virtual void stepEpochs(int count) = 0;
        virtual void toggleAutoTrain() = 0;
        virtual void setAutoTrain(bool enabled) = 0;
        virtual void cycleControlSchedule() = 0;
        virtual void setRolloutSteps(std::size_t steps) = 0;
        virtual void setLiveStateCoord(std::size_t index, double value) = 0;
        virtual void setLiveState(const std::vector<double>& state) = 0;
        virtual void setLiveControlCoord(std::size_t index, double value) = 0;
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
        virtual void applySchedule(
            ControlScheduleType type,
            const ControlScheduleParams& params
        ) = 0;
    };

    class ControlledDynamicsController final
        : public IStateProvider
        , public ITrainingControl
        , public ITopologyControl
        , public IErrorControl
        , public IScheduleControl {
    public:
        static constexpr std::size_t kMinRolloutSteps = 4;
        static constexpr std::size_t kMaxRolloutSteps = 32;

        ControlledDynamicsController(
            std::vector<std::size_t> hiddenAndOutSizes = { 16, 4 },
            std::vector<ActivationType> activations = { ActivationType::Linear, ActivationType::Linear },
            double learningRate = 0.01,
            int targetEpochs = 4000,
            int stepsPerFrame = 1,
            SystemRegimeType regime = SystemRegimeType::Damped,
            ErrorFunctionType errorFunction = ErrorFunctionType::MSE,
            ControlScheduleType scheduleType = ControlScheduleType::Constant,
            ControlScheduleParams scheduleParams = {},
            std::size_t rolloutSteps = 12
        );

        ~ControlledDynamicsController() override;

        ControlledDynamicsController(const ControlledDynamicsController&) = delete;
        ControlledDynamicsController& operator=(const ControlledDynamicsController&) = delete;

        void reset() override;
        void stepEpochs(int count) override;
        void toggleAutoTrain() override;
        void setAutoTrain(bool enabled) override;
        void cycleControlSchedule() override;
        void setRolloutSteps(std::size_t steps) override;
        std::size_t rolloutSteps() const override;
        void setLiveStateCoord(std::size_t index, double value) override;
        void setLiveState(const std::vector<double>& state) override;
        void setLiveControlCoord(std::size_t index, double value) override;
        void tick();

        void applyTopology(
            const std::vector<std::size_t>& newLayerSizes,
            const std::vector<ActivationType>& newActivations,
            double newLearningRate,
            SystemRegimeType newRegime
        ) override;

        void setErrorFunction(ErrorFunctionType fn) override;

        void applySchedule(
            ControlScheduleType type,
            const ControlScheduleParams& params
        ) override;

        SimulationSnapshot snapshot() const override;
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

        SystemRegimeType regime_;
        ControlSchedule schedule_;
        ControlledLinearDynamics dynamics_;
        DynamicsEvaluator evaluator_;

        std::vector<std::size_t> layerSizes_;
        std::vector<ActivationType> activations_;
        ErrorFunctionType errorFunction_;
        double learningRate_;
        int targetEpochs_;
        int stepsPerFrame_;
        std::size_t rolloutSteps_;

        mutable std::mutex mtx_;
        std::condition_variable cv_;
        std::thread worker_;
        std::atomic<bool> stopWorker_{ false };

        std::unique_ptr<Network> net_;
        std::vector<std::pair<std::vector<double>, std::vector<double>>> dataset_;
        std::vector<std::size_t> indices_;
        std::mt19937 rng_{ 123 };

        int currentEpoch_ = 0;
        int queuedEpochs_ = 0;
        bool autoTrain_ = false;
        double currentLoss_ = 0.0;
        std::vector<double> lossHistory_;
        std::vector<double> liveState_;
        std::vector<double> liveBaseControl_;
    };

    namespace gfx {
        bool containsPoint(const SDL_FRect& rect, float px, float py);
        const char* activationName(ActivationType act);
        void drawPanelBox(SDL_Renderer* r, const SDL_FRect& box);
        void drawButton(SDL_Renderer* r, const SDL_FRect& rect, const char* label, bool active);
        void drawFilledCircle(
            SDL_Renderer* r,
            float cx,
            float cy,
            float rad,
            Uint8 cr,
            Uint8 cg,
            Uint8 cb,
            Uint8 ca = 255
        );
        void drawCircleRing(
            SDL_Renderer* r,
            float cx,
            float cy,
            float rad,
            Uint8 cr,
            Uint8 cg,
            Uint8 cb,
            Uint8 ca = 255
        );
        void drawVerticalScrollbar(
            SDL_Renderer* r,
            const SDL_FRect& panel,
            float scrollOffset,
            float maxScroll
        );
    } // namespace gfx

    class IRenderPanel {
    public:
        virtual ~IRenderPanel() = default;
        virtual void render(
            SDL_Renderer* r,
            const SDL_FRect& panel,
            const IStateProvider& state,
            const PointerState& pointer
        ) = 0;
        virtual void scrollVerticalBy(float /*deltaPixels*/) {}
    };

    class NetworkGraphPanel : public IRenderPanel {
    public:
        void scrollVerticalBy(float deltaPixels) override;
        void render(
            SDL_Renderer* r,
            const SDL_FRect& panel,
            const IStateProvider& state,
            const PointerState& pointer
        ) override;

    private:
        float verticalScroll_ = 0.0f;
        float maxVerticalScroll_ = 0.0f;
    };

    class LossChartPanel : public IRenderPanel {
    public:
        void scrollVerticalBy(float deltaPixels) override;
        void render(
            SDL_Renderer* r,
            const SDL_FRect& panel,
            const IStateProvider& state,
            const PointerState& pointer
        ) override;

    private:
        float verticalScroll_ = 0.0f;
        float maxVerticalScroll_ = 0.0f;
    };

    class TrajectoryPlotPanel : public IRenderPanel {
    public:
        static constexpr std::size_t kDefaultVisibleSteps = 12;

        void scrollBy(int deltaSteps, std::size_t totalSteps);
        void scrollVerticalBy(float deltaPixels) override;
        void resetScroll();

        bool isDraggingScrollbar() const { return draggingScrollbar_; }
        bool beginScrollbarDrag(float mx, float my, const SDL_FRect& panel, std::size_t totalSteps);
        void updateScrollbarDrag(float mx, const SDL_FRect& panel, std::size_t totalSteps);
        void endScrollbarDrag();

        void render(
            SDL_Renderer* r,
            const SDL_FRect& panel,
            const IStateProvider& state,
            const PointerState& pointer
        ) override;

    private:
        SDL_FRect scrollbarTrackRect(const SDL_FRect& panel) const;
        SDL_FRect scrollbarThumbRect(const SDL_FRect& panel, std::size_t totalSteps) const;

        std::size_t scrollOffset_ = 0;
        float verticalScroll_ = 0.0f;
        float maxVerticalScroll_ = 0.0f;
        bool draggingScrollbar_ = false;
        float dragGrabOffsetX_ = 0.0f;
    };

    class TrajectoryPanel : public IRenderPanel {
    public:
        const std::vector<std::pair<SDL_FRect, std::vector<double>>>& clickableSamples() const;
        void scrollVerticalBy(float deltaPixels) override;
        void render(
            SDL_Renderer* r,
            const SDL_FRect& panel,
            const IStateProvider& state,
            const PointerState& pointer
        ) override;

    private:
        std::vector<std::pair<SDL_FRect, std::vector<double>>> sampleHitboxes_;
        float verticalScroll_ = 0.0f;
        float maxVerticalScroll_ = 0.0f;
    };

    class ErrorFunctionDropdown {
    public:
        static constexpr ErrorFunctionType kOptions[4] = {
            ErrorFunctionType::MSE,
            ErrorFunctionType::MAE,
            ErrorFunctionType::BCE,
            ErrorFunctionType::Huber
        };

        bool isOpen() const;
        void setOpen(bool open);
        void toggleOpen();

        SDL_FRect optionRect(const SDL_FRect& anchor, std::size_t idx) const;
        void renderHeader(SDL_Renderer* r, const SDL_FRect& anchor, ErrorFunctionType selected) const;
        void renderPopup(SDL_Renderer* r, const SDL_FRect& anchor, ErrorFunctionType selected) const;
        bool handleClick(float mx, float my, const SDL_FRect& anchor, IErrorControl& errorControl);

    private:
        bool open_ = false;
    };

    class ScheduleMenuPanel {
    public:
        static constexpr double kMinAmp = 0.0;
        static constexpr double kMaxAmp = 2.0;
        static constexpr double kAmpStep = 0.05;
        static constexpr double kMinFreq = 0.05;
        static constexpr double kMaxFreq = 2.0;
        static constexpr double kFreqStep = 0.05;
        static constexpr std::size_t kMaxImpulseStep = 11;

        static ControlScheduleType cycleType(ControlScheduleType t);

        bool isOpen() const;
        void setOpen(bool open);
        void toggleOpen();
        void syncFromSnapshot(const SimulationSnapshot& snap);

        SDL_FRect typeRect(const SDL_FRect& menu) const;
        SDL_FRect ampMinusRect(const SDL_FRect& menu) const;
        SDL_FRect ampPlusRect(const SDL_FRect& menu) const;
        SDL_FRect freqMinusRect(const SDL_FRect& menu) const;
        SDL_FRect freqPlusRect(const SDL_FRect& menu) const;
        SDL_FRect stepMinusRect(const SDL_FRect& menu) const;
        SDL_FRect stepPlusRect(const SDL_FRect& menu) const;
        SDL_FRect applyRect(const SDL_FRect& menu) const;
        SDL_FRect closeRect(const SDL_FRect& menu) const;

        void render(SDL_Renderer* r, const SDL_FRect& menu) const;
        bool handleClick(
            float mx,
            float my,
            const SDL_FRect& menu,
            IScheduleControl& scheduleControl
        );

    private:
        bool open_ = false;
        ControlScheduleType draftType_ = ControlScheduleType::Constant;
        ControlScheduleParams draftParams_{};
    };

    class TopologyMenuPanel {
    public:
        static constexpr std::size_t kMinHiddenLayers = 0;
        static constexpr std::size_t kMaxHiddenLayers = 4;
        static constexpr std::size_t kMinNeurons = 2;
        static constexpr std::size_t kMaxNeurons = 32;
        static constexpr double kMinLr = 0.001;
        static constexpr double kMaxLr = 0.200;
        static constexpr double kLrStep = 0.005;

        static ActivationType cycleActivation(ActivationType current);
        static SystemRegimeType cycleRegime(SystemRegimeType current);

        bool isOpen() const;
        void setOpen(bool open);
        void toggleOpen();
        void syncFromSnapshot(const SimulationSnapshot& snap);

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

        void render(SDL_Renderer* r, const SDL_FRect& menu) const;
        bool handleClick(
            float mx,
            float my,
            const SDL_FRect& menu,
            ITopologyControl& topologyControl,
            ITrainingControl& trainingControl
        );

    private:
        void ensureDraftActivationsMatch();

        bool open_ = false;
        std::vector<std::size_t> draftLayers_{ 6, 16, 4 };
        std::vector<ActivationType> draftActivations_{ ActivationType::Linear, ActivationType::Linear };
        double draftLearningRate_ = 0.01;
        SystemRegimeType draftRegime_ = SystemRegimeType::Damped;
    };

    struct UiLayout {
        SDL_FRect btnTrain{};
        SDL_FRect btnStep100{};
        SDL_FRect btnStep4000{};
        SDL_FRect btnReset{};
        SDL_FRect btnTopology{};
        SDL_FRect errorDropdown{};

        float rightX = 0.0f;
        SDL_FRect stateAdjustButtons[8]{};
        SDL_FRect controlAdjustButtons[4]{};
        SDL_FRect btnSchedule{};
        SDL_FRect btnScheduleMenu{};
        SDL_FRect rolloutAdjustButtons[2]{};

        SDL_FRect netPanel{};
        SDL_FRect lossPanel{};
        SDL_FRect trajPlotPanel{};
        SDL_FRect trajPanel{};
        SDL_FRect topologyMenu{};
        SDL_FRect scheduleMenu{};
    };

    UiLayout computeLayout(int winW, int winH);

    class SdlEventDispatcher {
    public:
        void processEvents(
            bool& running,
            PointerState& pointer,
            const UiLayout& layout,
            NetworkGraphPanel& graphPanel,
            LossChartPanel& lossPanel,
            TrajectoryPlotPanel& trajPlotPanel,
            TrajectoryPanel& trajPanel,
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

} // namespace solid_xor_gui