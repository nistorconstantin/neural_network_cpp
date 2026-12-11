#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "sdl3_xor_gui.h"
#include "Layer.h"
#include "Network.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace solid_xor_gui {

    namespace {

        SDL_Rect toSdlRect(const SDL_FRect& r) {
            return SDL_Rect{
                static_cast<int>(std::floor(r.x)),
                static_cast<int>(std::floor(r.y)),
                static_cast<int>(std::ceil(r.w)),
                static_cast<int>(std::ceil(r.h))
            };
        }

        bool rectsIntersect(const SDL_FRect& a, const SDL_FRect& b) {
            return (a.x < b.x + b.w) && (a.x + a.w > b.x) &&
                (a.y < b.y + b.h) && (a.y + a.h > b.y);
        }

    } // namespace

    constexpr ErrorFunctionType ErrorFunctionDropdown::kOptions[4];

    const char* errorFunctionName(ErrorFunctionType fn) {
        switch (fn) {
        case ErrorFunctionType::MAE:   return "MAE";
        case ErrorFunctionType::BCE:   return "BCE";
        case ErrorFunctionType::Huber: return "Huber";
        case ErrorFunctionType::MSE:
        default:                       return "MSE";
        }
    }

    const char* systemRegimeName(SystemRegimeType regime) {
        switch (regime) {
        case SystemRegimeType::Oscillatory: return "Oscillatory";
        case SystemRegimeType::Unstable:    return "Unstable";
        case SystemRegimeType::Damped:
        default:                            return "Damped";
        }
    }

    const char* controlScheduleName(ControlScheduleType sched) {
        switch (sched) {
        case ControlScheduleType::SineWave:    return "Sine";
        case ControlScheduleType::StepImpulse: return "Step";
        case ControlScheduleType::Constant:
        default:                               return "Const";
        }
    }

    double computeErrorValue(ErrorFunctionType fn, double predicted, double target, double huberDelta) {
        switch (fn) {
        case ErrorFunctionType::MAE: {
            return std::fabs(target - predicted);
        }
        case ErrorFunctionType::BCE: {
            constexpr double kEps = 1e-7;
            double p = std::clamp(predicted, kEps, 1.0 - kEps);
            double y = std::clamp(target, 0.0, 1.0);
            return -(y * std::log(p) + (1.0 - y) * std::log(1.0 - p));
        }
        case ErrorFunctionType::Huber: {
            double err = std::fabs(target - predicted);
            double delta = (std::max)(1e-6, huberDelta);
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

    ControlSchedule::ControlSchedule(ControlScheduleType type, ControlScheduleParams params)
        : type_(type) {
        setParams(params);
    }

    ControlScheduleType ControlSchedule::nextType() const {
        switch (type_) {
        case ControlScheduleType::Constant:    return ControlScheduleType::SineWave;
        case ControlScheduleType::SineWave:    return ControlScheduleType::StepImpulse;
        case ControlScheduleType::StepImpulse:
        default:                               return ControlScheduleType::Constant;
        }
    }

    void ControlSchedule::setParams(const ControlScheduleParams& params) {
        params_.sineAmp = std::clamp(params.sineAmp, ScheduleMenuPanel::kMinAmp, ScheduleMenuPanel::kMaxAmp);
        params_.sineFreq = std::clamp(params.sineFreq, ScheduleMenuPanel::kMinFreq, ScheduleMenuPanel::kMaxFreq);
        params_.impulseStartStep = (std::min)(params.impulseStartStep, ScheduleMenuPanel::kMaxImpulseStep);
        params_.impulseJump = std::clamp(params.impulseJump, -2.5, 2.5);
    }

    std::vector<double> ControlSchedule::evaluate(
        const std::vector<double>& baseControl,
        std::size_t timeStep
    ) const {
        std::vector<double> u = baseControl;
        double t = static_cast<double>(timeStep);

        for (std::size_t k = 0; k < u.size(); ++k) {
            double phase = static_cast<double>(k) * 0.85;
            if (type_ == ControlScheduleType::SineWave) {
                u[k] += params_.sineAmp * std::sin(params_.sineFreq * t + phase);
            }
            else if (type_ == ControlScheduleType::StepImpulse) {
                if (timeStep >= params_.impulseStartStep) {
                    double dir = (k % 2 == 0) ? 1.0 : -0.8;
                    u[k] += params_.impulseJump * dir;
                }
            }
        }
        return u;
    }

    ControlledLinearDynamics::ControlledLinearDynamics(
        std::vector<std::vector<double>> matrixA,
        std::vector<std::vector<double>> matrixB,
        std::vector<double> biasVec
    )
        : A_(std::move(matrixA)), B_(std::move(matrixB)), b_(std::move(biasVec)) {
        std::size_t n = A_.size();
        std::size_t m = B_.empty() ? 0 : B_[0].size();
        for (auto& row : A_) {
            row.resize(n, 0.0);
        }
        B_.resize(n, std::vector<double>(m, 0.0));
        for (auto& row : B_) {
            row.resize(m, 0.0);
        }
        b_.resize(n, 0.0);
    }

    ControlledLinearDynamics ControlledLinearDynamics::fromRegime(SystemRegimeType regime) {
        double alpha = 0.88;
        double omega1 = 0.25;
        double omega2 = 0.16;

        if (regime == SystemRegimeType::Oscillatory) {
            alpha = 0.995;
            omega1 = 0.42;
            omega2 = 0.28;
        }
        else if (regime == SystemRegimeType::Unstable) {
            alpha = 1.035;
            omega1 = 0.22;
            omega2 = 0.14;
        }

        double c1 = alpha * std::cos(omega1);
        double s1 = alpha * std::sin(omega1);
        double c2 = alpha * std::cos(omega2);
        double s2 = alpha * std::sin(omega2);

        std::vector<std::vector<double>> A = {
            { c1,  -s1, 0.04, 0.0 },
            { s1,   c1, 0.0,  0.03 },
            { -0.02, 0.0,  c2, -s2 },
            { 0.0, -0.02, s2,  c2 }
        };

        std::vector<std::vector<double>> B = {
            { 0.35, 0.05 },
            { 0.15, 0.10 },
            { 0.05, 0.35 },
            { 0.10, 0.20 }
        };

        return ControlledLinearDynamics{ std::move(A), std::move(B),{ 0.0, 0.0, 0.0, 0.0 } };
    }

    std::size_t ControlledLinearDynamics::stateDim() const {
        return A_.size();
    }

    std::size_t ControlledLinearDynamics::controlDim() const {
        return B_.empty() ? 0 : B_[0].size();
    }

    std::vector<double> ControlledLinearDynamics::packInput(
        const std::vector<double>& state,
        const std::vector<double>& control
    ) {
        std::vector<double> packed;
        packed.reserve(state.size() + control.size());
        packed.insert(packed.end(), state.begin(), state.end());
        packed.insert(packed.end(), control.begin(), control.end());
        return packed;
    }

    std::vector<double> ControlledLinearDynamics::step(
        const std::vector<double>& state,
        const std::vector<double>& control,
        std::size_t /*timeStep*/
    ) const {
        std::size_t n = stateDim();
        std::size_t m = controlDim();
        std::vector<double> next(n, 0.0);

        for (std::size_t i = 0; i < n; ++i) {
            double acc = b_[i];
            for (std::size_t j = 0; j < n; ++j) {
                double xj = (j < state.size()) ? state[j] : 0.0;
                acc += A_[i][j] * xj;
            }
            for (std::size_t k = 0; k < m; ++k) {
                double uk = (k < control.size()) ? control[k] : 0.0;
                acc += B_[i][k] * uk;
            }
            next[i] = acc;
        }
        return next;
    }

    std::vector<std::pair<std::vector<double>, std::vector<double>>>
        ControlledLinearDynamics::generateDataset(
            std::size_t numTrajectories,
            std::size_t horizon,
            const ControlSchedule& schedule,
            std::mt19937& rng
        ) const {
        std::vector<std::pair<std::vector<double>, std::vector<double>>> pairs;
        std::size_t n = stateDim();
        std::size_t m = controlDim();
        if (n == 0 || numTrajectories == 0 || horizon == 0) return pairs;

        pairs.reserve(numTrajectories * horizon);
        std::uniform_real_distribution<double> stateDist(-1.0, 1.0);
        std::uniform_real_distribution<double> ctrlDist(-0.5, 0.5);

        for (std::size_t tr = 0; tr < numTrajectories; ++tr) {
            std::vector<double> x(n, 0.0);
            for (std::size_t d = 0; d < n; ++d) {
                x[d] = stateDist(rng);
            }
            std::vector<double> baseU(m, 0.0);
            for (std::size_t k = 0; k < m; ++k) {
                baseU[k] = ctrlDist(rng);
            }

            for (std::size_t t = 0; t < horizon; ++t) {
                std::vector<double> uT = schedule.evaluate(baseU, t);
                std::vector<double> xNext = step(x, uT, t);
                pairs.emplace_back(packInput(x, uT), std::move(xNext));
                x = pairs.back().second;
            }
        }
        return pairs;
    }

    std::vector<TrajectorySample> DynamicsEvaluator::rolloutClosedLoop(
        Network& net,
        const IDynamicsModel& dynamics,
        const std::vector<double>& initialState,
        const std::vector<double>& baseControl,
        const ControlSchedule& schedule,
        std::size_t steps,
        ErrorFunctionType errFn
    ) const {
        std::vector<TrajectorySample> traj;
        traj.reserve(steps);
        std::vector<double> trueCur = initialState;
        std::vector<double> predCur = initialState;

        for (std::size_t t = 0; t < steps; ++t) {
            std::vector<double> uT = schedule.evaluate(baseControl, t);
            std::vector<double> trueNext = dynamics.step(trueCur, uT, t);
            std::vector<double> predNext = net.predict(
                ControlledLinearDynamics::packInput(predCur, uT)
            );

            double stepErr = 0.0;
            std::size_t dim = (std::max)(trueNext.size(), predNext.size());
            for (std::size_t d = 0; d < dim; ++d) {
                double yHat = (d < predNext.size()) ? predNext[d] : 0.0;
                double yTrue = (d < trueNext.size()) ? trueNext[d] : 0.0;
                stepErr += computeErrorValue(errFn, yHat, yTrue);
            }
            if (dim > 0) stepErr /= static_cast<double>(dim);

            traj.push_back(TrajectorySample{ t, predCur, trueCur, uT, trueNext, predNext, stepErr });
            trueCur = std::move(trueNext);
            predCur = predNext.empty() ? std::vector<double>(dynamics.stateDim(), 0.0) : std::move(predNext);
        }
        return traj;
    }

    ControlledDynamicsController::ControlledDynamicsController(
        std::vector<std::size_t> hiddenAndOutSizes,
        std::vector<ActivationType> activations,
        double learningRate,
        int targetEpochs,
        int stepsPerFrame,
        SystemRegimeType regime,
        ErrorFunctionType errorFunction,
        ControlScheduleType scheduleType,
        ControlScheduleParams scheduleParams,
        std::size_t rolloutSteps
    )
        : regime_(regime),
        schedule_(scheduleType, scheduleParams),
        dynamics_(ControlledLinearDynamics::fromRegime(regime)),
        layerSizes_(fitIoDimensions(hiddenAndOutSizes)),
        activations_(std::move(activations)),
        errorFunction_(errorFunction),
        learningRate_(learningRate),
        targetEpochs_(targetEpochs),
        stepsPerFrame_(stepsPerFrame),
        rolloutSteps_(std::clamp(rolloutSteps, kMinRolloutSteps, kMaxRolloutSteps)) {
        activations_ = normalizeActivations(layerSizes_.size(), activations_);
        liveState_.resize(dynamics_.stateDim(), 0.0);
        liveBaseControl_.resize(dynamics_.controlDim(), 0.0);
        {
            std::lock_guard<std::mutex> lock(mtx_);
            resetLocked();
        }
        worker_ = std::thread(&ControlledDynamicsController::workerLoop, this);
    }

    ControlledDynamicsController::~ControlledDynamicsController() {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            stopWorker_.store(true);
            queuedEpochs_ = 0;
            autoTrain_ = false;
        }
        cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    void ControlledDynamicsController::workerLoop() {
        std::vector<std::vector<double>> batchInputs;
        std::vector<std::vector<double>> batchTargets;

        while (true) {
            bool didWork = false;
            {
                std::unique_lock<std::mutex> lock(mtx_);
                cv_.wait(lock, [this] {
                    return stopWorker_.load() ||
                        (currentEpoch_ < targetEpochs_ && (queuedEpochs_ > 0 || autoTrain_));
                    });
                if (stopWorker_.load()) return;

                if (currentEpoch_ >= targetEpochs_ || dataset_.empty() || !net_) {
                    autoTrain_ = false;
                    queuedEpochs_ = 0;
                    continue;
                }

                if (queuedEpochs_ > 0) {
                    --queuedEpochs_;
                    didWork = true;
                }
                else if (autoTrain_) {
                    didWork = true;
                }

                if (didWork) {
                    ++currentEpoch_;
                    std::shuffle(indices_.begin(), indices_.end(), rng_);

                    LossConfig lossCfg;
                    lossCfg.type = errorFunction_;
                    lossCfg.huberDelta = 0.5;

                    batchInputs.clear();
                    batchTargets.clear();
                    batchInputs.reserve(indices_.size());
                    batchTargets.reserve(indices_.size());
                    for (std::size_t idx : indices_) {
                        batchInputs.push_back(dataset_[idx].first);
                        batchTargets.push_back(dataset_[idx].second);
                    }
                    net_->trainBatch(batchInputs, batchTargets, lossCfg);

                    bool isMilestone = (currentEpoch_ == 1) ||
                        (currentEpoch_ % 25 == 0) ||
                        (currentEpoch_ >= targetEpochs_);
                    if (isMilestone) {
                        currentLoss_ = computeDatasetErrorLocked();
                        if (currentEpoch_ % 50 == 0 || currentEpoch_ == targetEpochs_ || currentEpoch_ == 1) {
                            lossHistory_.push_back(currentLoss_);
                        }
                    }

                    if (currentEpoch_ >= targetEpochs_) {
                        autoTrain_ = false;
                        queuedEpochs_ = 0;
                    }
                }
            }

            if (didWork) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    }

    std::vector<std::size_t> ControlledDynamicsController::fitIoDimensions(
        const std::vector<std::size_t>& candidateSizes
    ) const {
        std::size_t n = (std::max)(std::size_t{ 1 }, dynamics_.stateDim());
        std::size_t inDim = n + dynamics_.controlDim();
        if (candidateSizes.size() < 2) {
            return { inDim, 16, n };
        }
        std::vector<std::size_t> fitted = candidateSizes;
        fitted.front() = inDim;
        fitted.back() = n;
        return fitted;
    }

    std::vector<ActivationType> ControlledDynamicsController::normalizeActivations(
        std::size_t numLayers,
        const std::vector<ActivationType>& candidate
    ) const {
        if (numLayers < 2) return {};
        std::size_t needed = numLayers - 1;
        std::vector<ActivationType> result(needed, ActivationType::Linear);
        for (std::size_t i = 0; i < (std::min)(needed, candidate.size()); ++i) {
            result[i] = candidate[i];
        }
        return result;
    }

    void ControlledDynamicsController::applyTopology(
        const std::vector<std::size_t>& newLayerSizes,
        const std::vector<ActivationType>& newActivations,
        double newLearningRate,
        SystemRegimeType newRegime
    ) {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (newRegime != regime_) {
                regime_ = newRegime;
                dynamics_ = ControlledLinearDynamics::fromRegime(regime_);
            }
            layerSizes_ = fitIoDimensions(newLayerSizes);
            activations_ = normalizeActivations(layerSizes_.size(), newActivations);
            learningRate_ = std::clamp(newLearningRate, TopologyMenuPanel::kMinLr, TopologyMenuPanel::kMaxLr);
            resetLocked();
        }
        cv_.notify_one();
    }

    void ControlledDynamicsController::setErrorFunction(ErrorFunctionType fn) {
        std::lock_guard<std::mutex> lock(mtx_);
        if (errorFunction_ == fn) return;
        errorFunction_ = fn;
        currentLoss_ = computeDatasetErrorLocked();
        if (!lossHistory_.empty()) {
            lossHistory_.back() = currentLoss_;
        }
        else {
            lossHistory_.push_back(currentLoss_);
        }
    }

    void ControlledDynamicsController::cycleControlSchedule() {
        std::lock_guard<std::mutex> lock(mtx_);
        schedule_.setType(schedule_.nextType());
        rebuildDatasetLocked();
        currentLoss_ = computeDatasetErrorLocked();
        if (!lossHistory_.empty()) {
            lossHistory_.back() = currentLoss_;
        }
    }

    void ControlledDynamicsController::setRolloutSteps(std::size_t steps) {
        std::lock_guard<std::mutex> lock(mtx_);
        rolloutSteps_ = std::clamp(steps, kMinRolloutSteps, kMaxRolloutSteps);
    }

    std::size_t ControlledDynamicsController::rolloutSteps() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return rolloutSteps_;
    }

    void ControlledDynamicsController::applySchedule(
        ControlScheduleType type,
        const ControlScheduleParams& params
    ) {
        std::lock_guard<std::mutex> lock(mtx_);
        schedule_.setType(type);
        schedule_.setParams(params);
        rebuildDatasetLocked();
        currentLoss_ = computeDatasetErrorLocked();
        if (!lossHistory_.empty()) {
            lossHistory_.back() = currentLoss_;
        }
    }

    void ControlledDynamicsController::rebuildDatasetLocked() {
        rng_.seed(123);
        dataset_ = dynamics_.generateDataset(/*numTrajectories=*/14, /*horizon=*/12, schedule_, rng_);
        indices_.resize(dataset_.size());
        std::iota(indices_.begin(), indices_.end(), 0);
    }

    void ControlledDynamicsController::resetLocked() {
        rebuildDatasetLocked();
        net_ = std::make_unique<Network>(layerSizes_, learningRate_, activations_);
        currentEpoch_ = 0;
        queuedEpochs_ = 0;
        autoTrain_ = false;
        lossHistory_.clear();

        currentLoss_ = computeDatasetErrorLocked();
        lossHistory_.push_back(currentLoss_);
    }

    void ControlledDynamicsController::reset() {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            resetLocked();
        }
        cv_.notify_one();
    }

    void ControlledDynamicsController::stepEpochs(int count) {
        if (count <= 0) return;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (currentEpoch_ >= targetEpochs_) return;
            queuedEpochs_ += count;
        }
        cv_.notify_one();
    }

    void ControlledDynamicsController::toggleAutoTrain() {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (currentEpoch_ < targetEpochs_) {
                autoTrain_ = !autoTrain_;
            }
        }
        cv_.notify_one();
    }

    void ControlledDynamicsController::setAutoTrain(bool enabled) {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            autoTrain_ = enabled && (currentEpoch_ < targetEpochs_);
        }
        cv_.notify_one();
    }

    void ControlledDynamicsController::setLiveStateCoord(std::size_t index, double value) {
        std::lock_guard<std::mutex> lock(mtx_);
        if (index < liveState_.size()) {
            liveState_[index] = std::clamp(value, -3.0, 3.0);
        }
    }

    void ControlledDynamicsController::setLiveState(const std::vector<double>& state) {
        std::lock_guard<std::mutex> lock(mtx_);
        if (state.size() == liveState_.size()) {
            liveState_ = state;
        }
    }

    void ControlledDynamicsController::setLiveControlCoord(std::size_t index, double value) {
        std::lock_guard<std::mutex> lock(mtx_);
        if (index < liveBaseControl_.size()) {
            liveBaseControl_[index] = std::clamp(value, -2.0, 2.0);
        }
    }

    void ControlledDynamicsController::tick() {
        // Worker thread drives epoch batches asynchronously.
    }

    SimulationSnapshot ControlledDynamicsController::snapshot() const {
        std::lock_guard<std::mutex> lock(mtx_);
        std::vector<double> u0 = schedule_.evaluate(liveBaseControl_, 0);

        NetworkGraphSnapshot netSnap;
        std::vector<TrajectorySample> rolloutSnap;
        if (net_) {
            rolloutSnap = evaluator_.rolloutClosedLoop(
                *net_, dynamics_, liveState_, liveBaseControl_, schedule_, rolloutSteps_, errorFunction_
            );

            const auto& layers = net_->layers();
            netSnap.layers.reserve(layers.size());
            for (const auto& layer : layers) {
                LayerSnapshot ls;
                const auto& neurons = layer.neurons();
                ls.neurons.reserve(neurons.size());
                for (const auto& nrn : neurons) {
                    ls.neurons.push_back(NeuronSnapshot{
                        nrn.output(),
                        nrn.weightedSum(),
                        nrn.bias(),
                        nrn.weights()
                        });
                }
                netSnap.layers.push_back(std::move(ls));
            }
        }

        return SimulationSnapshot{
            layerSizes_,
            activations_,
            errorFunction_,
            regime_,
            schedule_.type(),
            schedule_.params(),
            learningRate_,
            currentEpoch_,
            targetEpochs_,
            stepsPerFrame_,
            rolloutSteps_,
            currentLoss_,
            autoTrain_,
            liveState_,
            liveBaseControl_,
            std::move(u0),
            lossHistory_,
            std::move(rolloutSnap),
            std::move(netSnap),
            &dynamics_
        };
    }

    std::vector<double> ControlledDynamicsController::predictNextState(
        const std::vector<double>& state,
        const std::vector<double>& control
    ) const {
        std::lock_guard<std::mutex> lock(mtx_);
        if (!net_) return {};
        return net_->predict(ControlledLinearDynamics::packInput(state, control));
    }

    std::vector<TrajectorySample> ControlledDynamicsController::rolloutFromLiveState(std::size_t steps) const {
        std::lock_guard<std::mutex> lock(mtx_);
        if (!net_) return {};
        return evaluator_.rolloutClosedLoop(
            *net_, dynamics_, liveState_, liveBaseControl_, schedule_, steps, errorFunction_
        );
    }

    double ControlledDynamicsController::computeDatasetErrorLocked() const {
        if (dataset_.empty() || !net_) return 0.0;
        double total = 0.0;
        for (const auto& [xPacked, targetNext] : dataset_) {
            std::vector<double> pred = net_->predict(xPacked);
            std::size_t dim = (std::max)(targetNext.size(), pred.size());
            double sampleErr = 0.0;
            for (std::size_t d = 0; d < dim; ++d) {
                double yHat = (d < pred.size()) ? pred[d] : 0.0;
                double yTrue = (d < targetNext.size()) ? targetNext[d] : 0.0;
                sampleErr += computeErrorValue(errorFunction_, yHat, yTrue);
            }
            if (dim > 0) sampleErr /= static_cast<double>(dim);
            total += sampleErr;
        }
        return total / static_cast<double>(dataset_.size());
    }

    namespace gfx {

        bool containsPoint(const SDL_FRect& rect, float px, float py) {
            return px >= rect.x && px <= (rect.x + rect.w) && py >= rect.y && py <= (rect.y + rect.h);
        }

        const char* activationName(ActivationType act) {
            switch (act) {
            case ActivationType::ReLU:   return "ReLU";
            case ActivationType::Tanh:   return "Tanh";
            case ActivationType::Linear: return "Linear";
            default:                     return "Sigmoid";
            }
        }

        void drawPanelBox(SDL_Renderer* r, const SDL_FRect& box) {
            SDL_SetRenderDrawColor(r, 13, 20, 40, 255);
            SDL_RenderFillRect(r, &box);
            SDL_SetRenderDrawColor(r, 40, 54, 92, 255);
            SDL_RenderRect(r, &box);
        }

        void drawButton(SDL_Renderer* r, const SDL_FRect& rect, const char* label, bool active) {
            SDL_SetRenderDrawColor(r, active ? 56 : 24, active ? 189 : 35, active ? 248 : 64, 255);
            SDL_RenderFillRect(r, &rect);

            SDL_SetRenderDrawColor(r, active ? 186 : 64, active ? 230 : 88, active ? 253 : 130, 255);
            SDL_RenderRect(r, &rect);

            SDL_SetRenderDrawColor(r, active ? 6 : 230, active ? 16 : 236, active ? 33 : 248, 255);
            SDL_RenderDebugText(r, rect.x + 7.0f, rect.y + (rect.h - 8.0f) * 0.5f, label);
        }

        void drawFilledCircle(SDL_Renderer* r, float cx, float cy, float rad, Uint8 cr, Uint8 cg, Uint8 cb, Uint8 ca) {
            SDL_SetRenderDrawColor(r, cr, cg, cb, ca);
            int ir = static_cast<int>(std::ceil(rad));
            for (int dy = -ir; dy <= ir; ++dy) {
                float fy = static_cast<float>(dy);
                if (fy * fy <= rad * rad) {
                    float dx = std::sqrt(rad * rad - fy * fy);
                    SDL_RenderLine(r, cx - dx, cy + fy, cx + dx, cy + fy);
                }
            }
        }

        void drawCircleRing(SDL_Renderer* r, float cx, float cy, float rad, Uint8 cr, Uint8 cg, Uint8 cb, Uint8 ca) {
            SDL_SetRenderDrawColor(r, cr, cg, cb, ca);
            constexpr int kSegments = 28;
            for (int i = 0; i < kSegments; ++i) {
                float a0 = (2.0f * SDL_PI_F * static_cast<float>(i)) / kSegments;
                float a1 = (2.0f * SDL_PI_F * static_cast<float>(i + 1)) / kSegments;
                SDL_RenderLine(r,
                    cx + std::cos(a0) * rad, cy + std::sin(a0) * rad,
                    cx + std::cos(a1) * rad, cy + std::sin(a1) * rad);
            }
        }

        void drawVerticalScrollbar(
            SDL_Renderer* r,
            const SDL_FRect& panel,
            float scrollOffset,
            float maxScroll
        ) {
            if (maxScroll <= 0.5f || panel.h <= 28.0f) return;

            SDL_FRect track{
                panel.x + panel.w - 8.0f,
                panel.y + 6.0f,
                5.0f,
                panel.h - 12.0f
            };
            float contentH = panel.h + maxScroll;
            float ratio = std::clamp(panel.h / contentH, 0.12f, 1.0f);
            float thumbH = (std::max)(18.0f, track.h * ratio);
            thumbH = (std::min)(thumbH, track.h);
            float travel = (std::max)(0.0f, track.h - thumbH);
            float frac = std::clamp(scrollOffset / maxScroll, 0.0f, 1.0f);
            SDL_FRect thumb{
                track.x,
                track.y + frac * travel,
                track.w,
                thumbH
            };

            SDL_SetRenderDrawColor(r, 20, 30, 56, 210);
            SDL_RenderFillRect(r, &track);
            SDL_SetRenderDrawColor(r, 56, 189, 248, 220);
            SDL_RenderFillRect(r, &thumb);
        }

    } // namespace gfx

    void NetworkGraphPanel::scrollVerticalBy(float deltaPixels) {
        verticalScroll_ = std::clamp(verticalScroll_ + deltaPixels, 0.0f, maxVerticalScroll_);
    }

    void NetworkGraphPanel::render(
        SDL_Renderer* r,
        const SDL_FRect& panel,
        const IStateProvider& state,
        const PointerState& pointer
    ) {
        gfx::drawPanelBox(r, panel);
        SimulationSnapshot snap = state.snapshot();
        if (snap.graphSnapshot.layers.empty() || snap.layerSizes.empty()) return;

        constexpr float kMinContentH = 230.0f;
        float contentH = (std::max)(panel.h, kMinContentH);
        maxVerticalScroll_ = (std::max)(0.0f, contentH - panel.h);
        verticalScroll_ = std::clamp(verticalScroll_, 0.0f, maxVerticalScroll_);
        float yOff = -verticalScroll_;

        SDL_Rect clip = toSdlRect(panel);
        SDL_SetRenderClipRect(r, &clip);

        std::vector<double> inputSlice = ControlledLinearDynamics::packInput(
            snap.liveState, snap.liveScheduledControl
        );

        struct NodeVisual {
            float x = 0.0f, y = 0.0f, rad = 8.0f;
            double output = 0.0, z = 0.0, bias = 0.0;
            bool isInput = false;
            std::string label, act;
            std::vector<double> weights;
        };

        std::vector<std::vector<NodeVisual>> grid(snap.layerSizes.size());
        constexpr float padX = 64.0f;
        constexpr float padY = 36.0f;
        float colGap = (snap.layerSizes.size() > 1)
            ? ((panel.w - padX * 2.0f) / static_cast<float>(snap.layerSizes.size() - 1))
            : 0.0f;

        for (std::size_t l = 0; l < snap.layerSizes.size(); ++l) {
            std::size_t count = snap.layerSizes[l];
            float x = panel.x + padX + static_cast<float>(l) * colGap;
            float rowGap = (count > 1) ? ((contentH - padY * 2.0f) / static_cast<float>(count - 1)) : 0.0f;

            for (std::size_t n = 0; n < count; ++n) {
                float y = ((count == 1)
                    ? (panel.y + contentH * 0.5f)
                    : (panel.y + padY + static_cast<float>(n) * rowGap)) + yOff;
                float rad = (count > 12) ? 6.0f : ((count > 8) ? 7.5f : 11.0f);

                NodeVisual nv{};
                nv.x = x;
                nv.y = y;
                nv.rad = rad;

                if (l == 0) {
                    nv.isInput = true;
                    nv.output = (n < inputSlice.size()) ? inputSlice[n] : 0.0;
                    nv.z = nv.output;
                    nv.bias = 0.0;
                    nv.label = (n < snap.liveState.size())
                        ? ("x" + std::to_string(n))
                        : ("u" + std::to_string(n - snap.liveState.size()));
                    nv.act = (n < snap.liveState.size()) ? "State" : "Ctrl";
                }
                else if ((l - 1) < snap.graphSnapshot.layers.size() &&
                    n < snap.graphSnapshot.layers[l - 1].neurons.size()) {
                    const auto& nrnSnap = snap.graphSnapshot.layers[l - 1].neurons[n];
                    nv.output = nrnSnap.output;
                    nv.z = nrnSnap.weightedSum;
                    nv.bias = nrnSnap.bias;
                    nv.weights = nrnSnap.weights;
                    nv.act = gfx::activationName(snap.activations[l - 1]);
                    nv.label = (l == snap.layerSizes.size() - 1)
                        ? ("x_next_" + std::to_string(n))
                        : ("h" + std::to_string(l) + "_" + std::to_string(n));
                }
                grid[l].push_back(std::move(nv));
            }

            char hdr[64];
            std::snprintf(hdr, sizeof(hdr), "%s (%zu)",
                (l == 0) ? "[x_t,u_t]" : ((l == snap.layerSizes.size() - 1) ? "Next x_{t+1}" : "Hidden"),
                count);
            SDL_SetRenderDrawColor(r, 147, 164, 199, 255);
            SDL_RenderDebugText(r, x - 34.0f, panel.y + 10.0f + yOff, hdr);
        }

        for (std::size_t l = 1; l < grid.size(); ++l) {
            for (std::size_t n = 0; n < grid[l].size(); ++n) {
                const auto& dst = grid[l][n];
                for (std::size_t prev = 0; prev < grid[l - 1].size(); ++prev) {
                    const auto& src = grid[l - 1][prev];
                    double wt = (prev < dst.weights.size()) ? dst.weights[prev] : 0.0;
                    double mag = (std::min)(1.0, std::fabs(wt) / 1.5);
                    if (mag < 0.04) continue;
                    Uint8 alpha = static_cast<Uint8>(35 + mag * 195);
                    SDL_SetRenderDrawColor(r, wt >= 0.0 ? 34 : 251, wt >= 0.0 ? 211 : 113, wt >= 0.0 ? 238 : 133, alpha);
                    SDL_RenderLine(r, src.x, src.y, dst.x, dst.y);
                }
            }
        }

        const NodeVisual* hovered = nullptr;
        for (const auto& col : grid) {
            for (const auto& nv : col) {
                float actMag = static_cast<float>((std::min)(1.0, std::fabs(nv.output) / 2.0));
                Uint8 fillA = static_cast<Uint8>(75 + actMag * 180);
                if (nv.isInput) {
                    gfx::drawFilledCircle(r, nv.x, nv.y, nv.rad, 52, 211, 153, fillA);
                }
                else {
                    gfx::drawFilledCircle(r, nv.x, nv.y, nv.rad, 56, 189, 248, fillA);
                }
                gfx::drawCircleRing(r, nv.x, nv.y, nv.rad, 230, 236, 248, 255);

                float dx = pointer.x - nv.x;
                float dy = pointer.y - nv.y;
                if (gfx::containsPoint(panel, pointer.x, pointer.y) &&
                    dx * dx + dy * dy <= (nv.rad + 4.0f) * (nv.rad + 4.0f)) {
                    hovered = &nv;
                }
            }
        }

        if (hovered) {
            SDL_FRect tip{
                (std::min)(pointer.x + 14.0f, panel.x + panel.w - 190.0f),
                (std::min)(pointer.y + 14.0f, panel.y + panel.h - 72.0f),
                180.0f, 64.0f
            };
            SDL_SetRenderDrawColor(r, 9, 14, 28, 245);
            SDL_RenderFillRect(r, &tip);
            SDL_SetRenderDrawColor(r, 56, 189, 248, 255);
            SDL_RenderRect(r, &tip);

            char l1[64], l2[64], l3[64];
            std::snprintf(l1, sizeof(l1), "%s [%s]", hovered->label.c_str(), hovered->act.c_str());
            std::snprintf(l2, sizeof(l2), "z=%.4f b=%.4f", hovered->z, hovered->bias);
            std::snprintf(l3, sizeof(l3), "out=%.4f", hovered->output);
            SDL_SetRenderDrawColor(r, 230, 236, 248, 255);
            SDL_RenderDebugText(r, tip.x + 8.0f, tip.y + 8.0f, l1);
            SDL_RenderDebugText(r, tip.x + 8.0f, tip.y + 24.0f, l2);
            SDL_RenderDebugText(r, tip.x + 8.0f, tip.y + 40.0f, l3);
        }

        gfx::drawVerticalScrollbar(r, panel, verticalScroll_, maxVerticalScroll_);
        SDL_SetRenderClipRect(r, nullptr);
    }

    void LossChartPanel::scrollVerticalBy(float deltaPixels) {
        verticalScroll_ = std::clamp(verticalScroll_ + deltaPixels, 0.0f, maxVerticalScroll_);
    }

    void LossChartPanel::render(
        SDL_Renderer* r,
        const SDL_FRect& panel,
        const IStateProvider& state,
        const PointerState&
    ) {
        gfx::drawPanelBox(r, panel);
        SimulationSnapshot snap = state.snapshot();

        constexpr float kMinContentH = 140.0f;
        float contentH = (std::max)(panel.h, kMinContentH);
        maxVerticalScroll_ = (std::max)(0.0f, contentH - panel.h);
        verticalScroll_ = std::clamp(verticalScroll_, 0.0f, maxVerticalScroll_);
        float yOff = -verticalScroll_;

        SDL_Rect clip = toSdlRect(panel);
        SDL_SetRenderClipRect(r, &clip);

        char title[128];
        std::snprintf(title, sizeof(title), "Controlled %s Loss (%s | %s u_t)",
            errorFunctionName(snap.errorFunction),
            systemRegimeName(snap.regime),
            controlScheduleName(snap.scheduleType));
        SDL_SetRenderDrawColor(r, 147, 164, 199, 255);
        SDL_RenderDebugText(r, panel.x + 12.0f, panel.y + 8.0f + yOff, title);

        if (snap.lossHistory.size() >= 2) {
            constexpr float padL = 42.0f, padR = 14.0f, padT = 24.0f, padB = 18.0f;
            float pw = (std::max)(10.0f, panel.w - padL - padR);
            float ph = (std::max)(10.0f, contentH - padT - padB);

            double maxLoss = 0.05;
            for (double v : snap.lossHistory) {
                if (std::isfinite(v)) {
                    maxLoss = (std::max)(maxLoss, v);
                }
            }

            SDL_SetRenderDrawColor(r, 56, 189, 248, 255);
            for (std::size_t i = 1; i < snap.lossHistory.size(); ++i) {
                float x0 = panel.x + padL + (static_cast<float>(i - 1) / (snap.lossHistory.size() - 1)) * pw;
                float x1 = panel.x + padL + (static_cast<float>(i) / (snap.lossHistory.size() - 1)) * pw;
                double v0 = std::isfinite(snap.lossHistory[i - 1]) ? snap.lossHistory[i - 1] : maxLoss;
                double v1 = std::isfinite(snap.lossHistory[i]) ? snap.lossHistory[i] : maxLoss;
                double n0 = std::clamp(v0 / maxLoss, 0.0, 1.0);
                double n1 = std::clamp(v1 / maxLoss, 0.0, 1.0);
                float y0 = panel.y + padT + ph - static_cast<float>(n0) * ph + yOff;
                float y1 = panel.y + padT + ph - static_cast<float>(n1) * ph + yOff;
                SDL_RenderLine(r, x0, y0, x1, y1);
            }
        }

        gfx::drawVerticalScrollbar(r, panel, verticalScroll_, maxVerticalScroll_);
        SDL_SetRenderClipRect(r, nullptr);
    }

    void TrajectoryPlotPanel::scrollBy(int deltaSteps, std::size_t totalSteps) {
        std::size_t windowLen = (std::min)(kDefaultVisibleSteps, totalSteps);
        if (totalSteps <= windowLen) {
            scrollOffset_ = 0;
            return;
        }
        std::size_t maxOffset = totalSteps - windowLen;
        if (deltaSteps < 0) {
            std::size_t dec = static_cast<std::size_t>(-deltaSteps);
            scrollOffset_ = (scrollOffset_ > dec) ? (scrollOffset_ - dec) : 0;
        }
        else if (deltaSteps > 0) {
            scrollOffset_ = (std::min)(maxOffset, scrollOffset_ + static_cast<std::size_t>(deltaSteps));
        }
    }

    void TrajectoryPlotPanel::scrollVerticalBy(float deltaPixels) {
        verticalScroll_ = std::clamp(verticalScroll_ + deltaPixels, 0.0f, maxVerticalScroll_);
    }

    void TrajectoryPlotPanel::resetScroll() {
        scrollOffset_ = 0;
        verticalScroll_ = 0.0f;
        draggingScrollbar_ = false;
    }

    SDL_FRect TrajectoryPlotPanel::scrollbarTrackRect(const SDL_FRect& panel) const {
        constexpr float padL = 52.0f;
        constexpr float padR = 14.0f;
        return {
            panel.x + padL,
            panel.y + panel.h - 11.0f,
            (std::max)(10.0f, panel.w - padL - padR),
            7.0f
        };
    }

    SDL_FRect TrajectoryPlotPanel::scrollbarThumbRect(const SDL_FRect& panel, std::size_t totalSteps) const {
        SDL_FRect track = scrollbarTrackRect(panel);
        const std::size_t windowLen = (std::min)(kDefaultVisibleSteps, totalSteps);
        if (totalSteps <= windowLen || track.w <= 0.0f) {
            return track;
        }

        const std::size_t maxOffset = totalSteps - windowLen;
        float ratio = static_cast<float>(windowLen) / static_cast<float>(totalSteps);
        float thumbW = (std::max)(24.0f, track.w * ratio);
        thumbW = (std::min)(thumbW, track.w);

        float travel = (std::max)(0.0f, track.w - thumbW);
        float posFrac = (maxOffset > 0)
            ? (static_cast<float>(std::min(scrollOffset_, maxOffset)) / static_cast<float>(maxOffset))
            : 0.0f;

        return {
            track.x + posFrac * travel,
            track.y,
            thumbW,
            track.h
        };
    }

    bool TrajectoryPlotPanel::beginScrollbarDrag(float mx, float my, const SDL_FRect& panel, std::size_t totalSteps) {
        const std::size_t windowLen = (std::min)(kDefaultVisibleSteps, totalSteps);
        if (totalSteps <= windowLen) return false;

        SDL_FRect track = scrollbarTrackRect(panel);
        SDL_FRect hitTrack{ track.x - 4.0f, track.y - 4.0f, track.w + 8.0f, track.h + 8.0f };
        if (!gfx::containsPoint(hitTrack, mx, my)) {
            return false;
        }

        SDL_FRect thumb = scrollbarThumbRect(panel, totalSteps);
        if (mx >= thumb.x && mx <= thumb.x + thumb.w) {
            draggingScrollbar_ = true;
            dragGrabOffsetX_ = mx - thumb.x;
        }
        else {
            float targetLeft = std::clamp(mx - thumb.w * 0.5f, track.x, track.x + track.w - thumb.w);
            float travel = (std::max)(1.0f, track.w - thumb.w);
            float frac = std::clamp((targetLeft - track.x) / travel, 0.0f, 1.0f);
            std::size_t maxOffset = totalSteps - windowLen;
            scrollOffset_ = static_cast<std::size_t>(std::llround(frac * static_cast<float>(maxOffset)));
            draggingScrollbar_ = true;
            dragGrabOffsetX_ = thumb.w * 0.5f;
        }
        return true;
    }

    void TrajectoryPlotPanel::updateScrollbarDrag(float mx, const SDL_FRect& panel, std::size_t totalSteps) {
        if (!draggingScrollbar_) return;
        const std::size_t windowLen = (std::min)(kDefaultVisibleSteps, totalSteps);
        if (totalSteps <= windowLen) {
            scrollOffset_ = 0;
            return;
        }

        SDL_FRect track = scrollbarTrackRect(panel);
        SDL_FRect thumb = scrollbarThumbRect(panel, totalSteps);
        float travel = (std::max)(1.0f, track.w - thumb.w);
        float desiredLeft = std::clamp(mx - dragGrabOffsetX_, track.x, track.x + track.w - thumb.w);
        float frac = std::clamp((desiredLeft - track.x) / travel, 0.0f, 1.0f);
        std::size_t maxOffset = totalSteps - windowLen;
        scrollOffset_ = static_cast<std::size_t>(std::llround(frac * static_cast<float>(maxOffset)));
    }

    void TrajectoryPlotPanel::endScrollbarDrag() {
        draggingScrollbar_ = false;
    }
    void TrajectoryPlotPanel::render(
        SDL_Renderer* r,
        const SDL_FRect& panel,
        const IStateProvider& state,
        const PointerState& pointer
    ) {
        gfx::drawPanelBox(r, panel);
        SimulationSnapshot snap = state.snapshot();
        const auto& rollout = snap.liveRollout;
        if (rollout.size() < 2) return;

        const std::size_t totalSteps = rollout.size();
        const std::size_t windowLen = (std::min)(kDefaultVisibleSteps, totalSteps);
        const std::size_t maxOffset = (totalSteps > windowLen) ? (totalSteps - windowLen) : 0;
        if (scrollOffset_ > maxOffset) {
            scrollOffset_ = maxOffset;
        }

        const std::size_t startIdx = scrollOffset_;
        const std::size_t endIdx = startIdx + windowLen - 1;
        const std::size_t spanSteps = endIdx - startIdx;

        // Three stacked subplots: control (u0, u1), predicted state (x0..x3), true state (true x0..x3).
        constexpr float kMinContentH = 290.0f;
        float contentH = (std::max)(panel.h, kMinContentH);
        maxVerticalScroll_ = (std::max)(0.0f, contentH - panel.h);
        verticalScroll_ = std::clamp(verticalScroll_, 0.0f, maxVerticalScroll_);
        float yOff = -verticalScroll_;

        SDL_Rect clip = toSdlRect(panel);
        SDL_SetRenderClipRect(r, &clip);

        char hdrBuf[96];
        if (maxOffset > 0) {
            std::snprintf(hdrBuf, sizeof(hdrBuf), "Signals [t=%zu..%zu/%zu] (drag/wheel):",
                startIdx, endIdx, totalSteps - 1);
        }
        else {
            std::snprintf(hdrBuf, sizeof(hdrBuf), "Signals (u, pred x, true x):");
        }
        SDL_SetRenderDrawColor(r, 147, 164, 199, 255);
        SDL_RenderDebugText(r, panel.x + 12.0f, panel.y + 8.0f + yOff, hdrBuf);

        struct ChannelStyle {
            const char* label;
            Uint8 cr, cg, cb;
        };
        constexpr ChannelStyle kUStyles[2] = {
            { "u0", 56,  189, 248 },
            { "u1", 250, 204, 21 }
        };
        constexpr ChannelStyle kXStyles[4] = {
            { "x0", 52,  211, 153 },
            { "x1", 251, 113, 133 },
            { "x2", 167, 139, 250 },
            { "x3", 251, 146, 60 }
        };

        float legX = panel.x + 216.0f;
        auto drawLegendGroup = [&](const ChannelStyle* items, std::size_t count) {
            for (std::size_t i = 0; i < count; ++i) {
                if (legX + 42.0f > panel.x + panel.w - 8.0f) break;
                SDL_FRect sw{ legX, panel.y + 10.0f + yOff, 9.0f, 6.0f };
                SDL_SetRenderDrawColor(r, items[i].cr, items[i].cg, items[i].cb, 255);
                SDL_RenderFillRect(r, &sw);
                SDL_SetRenderDrawColor(r, 210, 220, 240, 255);
                SDL_RenderDebugText(r, legX + 12.0f, panel.y + 8.0f + yOff, items[i].label);
                legX += 42.0f;
            }
            };
        drawLegendGroup(kUStyles, 2);
        legX += 6.0f;
        drawLegendGroup(kXStyles, 4);

        constexpr float padL = 52.0f;
        constexpr float padR = 14.0f;
        constexpr float gap1 = 16.0f;
        constexpr float gap2 = 20.0f;
        constexpr float topPad = 26.0f;
        constexpr float botPad = 32.0f;

        float pw = (std::max)(10.0f, panel.w - padL - padR);
        float totalPlotH = (std::max)(66.0f, contentH - topPad - botPad - gap1 - gap2);
        float uPlotH = totalPlotH * 0.24f;
        float xPlotH = totalPlotH * 0.38f;
        float truePlotH = totalPlotH - uPlotH - xPlotH;

        SDL_FRect uBox{ panel.x + padL, panel.y + topPad + yOff, pw, uPlotH };
        SDL_FRect xBox{ panel.x + padL, uBox.y + uBox.h + gap1, pw, xPlotH };
        SDL_FRect trueBox{ panel.x + padL, xBox.y + xBox.h + gap2, pw, truePlotH };

        double maxAbsU = 1.0;
        for (std::size_t i = startIdx; i <= endIdx; ++i) {
            for (std::size_t k = 0; k < 2 && k < rollout[i].control.size(); ++k) {
                if (std::isfinite(rollout[i].control[k])) {
                    maxAbsU = (std::max)(maxAbsU, std::fabs(rollout[i].control[k]));
                }
            }
        }

        double maxAbsX = 1.0;
        for (std::size_t i = startIdx; i <= endIdx; ++i) {
            for (std::size_t d = 0; d < 4; ++d) {
                if (d < rollout[i].state.size() && std::isfinite(rollout[i].state[d])) {
                    maxAbsX = (std::max)(maxAbsX, (std::min)(15.0, std::fabs(rollout[i].state[d])));
                }
                if (d < rollout[i].trueState.size() && std::isfinite(rollout[i].trueState[d])) {
                    maxAbsX = (std::max)(maxAbsX, (std::min)(15.0, std::fabs(rollout[i].trueState[d])));
                }
            }
        }

        SDL_SetRenderDrawColor(r, 32, 44, 76, 255);
        SDL_RenderRect(r, &uBox);
        SDL_RenderRect(r, &xBox);
        SDL_RenderRect(r, &trueBox);

        SDL_SetRenderDrawColor(r, 56, 74, 120, 255);
        SDL_RenderLine(r, uBox.x, uBox.y + uBox.h * 0.5f, uBox.x + uBox.w, uBox.y + uBox.h * 0.5f);
        SDL_RenderLine(r, xBox.x, xBox.y + xBox.h * 0.5f, xBox.x + xBox.w, xBox.y + xBox.h * 0.5f);
        SDL_RenderLine(r, trueBox.x, trueBox.y + trueBox.h * 0.5f, trueBox.x + trueBox.w, trueBox.y + trueBox.h * 0.5f);

        char uTopBuf[16], uBotBuf[16], xTopBuf[16], xBotBuf[16];
        std::snprintf(uTopBuf, sizeof(uTopBuf), "+%.1f", maxAbsU);
        std::snprintf(uBotBuf, sizeof(uBotBuf), "-%.1f", maxAbsU);
        std::snprintf(xTopBuf, sizeof(xTopBuf), "+%.1f", maxAbsX);
        std::snprintf(xBotBuf, sizeof(xBotBuf), "-%.1f", maxAbsX);

        SDL_SetRenderDrawColor(r, 147, 164, 199, 255);
        SDL_RenderDebugText(r, panel.x + 8.0f, uBox.y + 1.0f, uTopBuf);
        SDL_RenderDebugText(r, panel.x + 14.0f, uBox.y + uBox.h * 0.5f - 4.0f, "0");
        SDL_RenderDebugText(r, panel.x + 8.0f, uBox.y + uBox.h - 9.0f, uBotBuf);

        SDL_RenderDebugText(r, panel.x + 8.0f, xBox.y + 1.0f, xTopBuf);
        SDL_RenderDebugText(r, panel.x + 14.0f, xBox.y + xBox.h * 0.5f - 4.0f, "0");
        SDL_RenderDebugText(r, panel.x + 8.0f, xBox.y + xBox.h - 9.0f, xBotBuf);

        SDL_RenderDebugText(r, panel.x + 8.0f, trueBox.y + 1.0f, xTopBuf);
        SDL_RenderDebugText(r, panel.x + 14.0f, trueBox.y + trueBox.h * 0.5f - 4.0f, "0");
        SDL_RenderDebugText(r, panel.x + 8.0f, trueBox.y + trueBox.h - 9.0f, xBotBuf);
        SDL_RenderDebugText(r, trueBox.x + 4.0f, trueBox.y + 2.0f, "true x0..x3");

        const std::size_t midIdx = startIdx + (spanSteps / 2);

        auto drawTimeTick = [&](std::size_t idx, float alignOffset) {
            float frac = static_cast<float>(idx - startIdx) / static_cast<float>(spanSteps);
            float tx = trueBox.x + frac * trueBox.w;
            SDL_SetRenderDrawColor(r, 90, 112, 160, 255);
            SDL_RenderLine(r, tx, trueBox.y + trueBox.h, tx, trueBox.y + trueBox.h + 4.0f);

            char tBuf[20];
            std::snprintf(tBuf, sizeof(tBuf), "t=%zu", idx);
            SDL_SetRenderDrawColor(r, 147, 164, 199, 255);
            SDL_RenderDebugText(r, tx + alignOffset, trueBox.y + trueBox.h + 6.0f, tBuf);
            };

        drawTimeTick(startIdx, 0.0f);
        drawTimeTick(midIdx, -10.0f);
        drawTimeTick(endIdx, -24.0f);

        auto stepX = [&](std::size_t idx) -> float {
            float frac = static_cast<float>(idx - startIdx) / static_cast<float>(spanSteps);
            return uBox.x + frac * uBox.w;
            };

        auto mapY = [](double val, double maxAbs, const SDL_FRect& box) -> float {
            double clamped = std::clamp(val, -maxAbs, maxAbs);
            double norm = clamped / maxAbs;
            return box.y + box.h * 0.5f - static_cast<float>(norm) * (box.h * 0.44f);
            };

        for (std::size_t i = startIdx + 1; i <= endIdx; ++i) {
            float x0 = stepX(i - 1);
            float x1 = stepX(i);

            for (std::size_t k = 0; k < 2; ++k) {
                double uPrev = (k < rollout[i - 1].control.size()) ? rollout[i - 1].control[k] : 0.0;
                double uCurr = (k < rollout[i].control.size()) ? rollout[i].control[k] : 0.0;
                if (std::isfinite(uPrev) && std::isfinite(uCurr)) {
                    SDL_SetRenderDrawColor(r, kUStyles[k].cr, kUStyles[k].cg, kUStyles[k].cb, 255);
                    SDL_RenderLine(r, x0, mapY(uPrev, maxAbsU, uBox), x1, mapY(uCurr, maxAbsU, uBox));
                }
            }

            for (std::size_t d = 0; d < 4; ++d) {
                double xPrev = (d < rollout[i - 1].state.size()) ? rollout[i - 1].state[d] : 0.0;
                double xCurr = (d < rollout[i].state.size()) ? rollout[i].state[d] : 0.0;
                if (std::isfinite(xPrev) && std::isfinite(xCurr)) {
                    SDL_SetRenderDrawColor(r, kXStyles[d].cr, kXStyles[d].cg, kXStyles[d].cb, 255);
                    SDL_RenderLine(r, x0, mapY(xPrev, maxAbsX, xBox), x1, mapY(xCurr, maxAbsX, xBox));
                }

                double tPrev = (d < rollout[i - 1].trueState.size()) ? rollout[i - 1].trueState[d] : 0.0;
                double tCurr = (d < rollout[i].trueState.size()) ? rollout[i].trueState[d] : 0.0;
                if (std::isfinite(tPrev) && std::isfinite(tCurr)) {
                    SDL_SetRenderDrawColor(r, kXStyles[d].cr, kXStyles[d].cg, kXStyles[d].cb, 255);
                    SDL_RenderLine(r, x0, mapY(tPrev, maxAbsX, trueBox), x1, mapY(tCurr, maxAbsX, trueBox));
                }
            }
        }

        bool withinX = (pointer.x >= uBox.x - 4.0f) && (pointer.x <= uBox.x + uBox.w + 4.0f);
        bool withinY = (pointer.y >= uBox.y - 4.0f) && (pointer.y <= trueBox.y + trueBox.h + 4.0f) &&
            gfx::containsPoint(panel, pointer.x, pointer.y);
        if (!draggingScrollbar_ && withinX && withinY && uBox.w > 0.0f) {
            float rel = std::clamp((pointer.x - uBox.x) / uBox.w, 0.0f, 1.0f);
            std::size_t relStep = static_cast<std::size_t>(std::llround(rel * static_cast<float>(spanSteps)));
            std::size_t hoverIdx = std::clamp(startIdx + relStep, startIdx, endIdx);

            const auto& sample = rollout[hoverIdx];
            float cx = stepX(hoverIdx);

            SDL_SetRenderDrawColor(r, 186, 230, 253, 130);
            SDL_RenderLine(r, cx, uBox.y, cx, uBox.y + uBox.h);
            SDL_RenderLine(r, cx, xBox.y, cx, xBox.y + xBox.h);
            SDL_RenderLine(r, cx, trueBox.y, cx, trueBox.y + trueBox.h);

            auto getVal = [](const std::vector<double>& vec, std::size_t idx) -> double {
                return (idx < vec.size() && std::isfinite(vec[idx])) ? vec[idx] : 0.0;
                };

            double u0 = getVal(sample.control, 0);
            double u1 = getVal(sample.control, 1);
            double x0 = getVal(sample.state, 0);
            double x1 = getVal(sample.state, 1);
            double tx0 = getVal(sample.trueState, 0);
            double tx1 = getVal(sample.trueState, 1);

            for (std::size_t k = 0; k < 2; ++k) {
                gfx::drawFilledCircle(r, cx, mapY(getVal(sample.control, k), maxAbsU, uBox),
                    3.5f, kUStyles[k].cr, kUStyles[k].cg, kUStyles[k].cb, 255);
            }
            for (std::size_t d = 0; d < 4; ++d) {
                gfx::drawFilledCircle(r, cx, mapY(getVal(sample.state, d), maxAbsX, xBox),
                    3.5f, kXStyles[d].cr, kXStyles[d].cg, kXStyles[d].cb, 255);
                gfx::drawFilledCircle(r, cx, mapY(getVal(sample.trueState, d), maxAbsX, trueBox),
                    3.5f, kXStyles[d].cr, kXStyles[d].cg, kXStyles[d].cb, 255);
            }

            constexpr float tipW = 264.0f;
            constexpr float tipH = 74.0f;
            float tipX = std::clamp(pointer.x + 12.0f, panel.x + 6.0f, panel.x + panel.w - tipW - 6.0f);
            float tipY = std::clamp(pointer.y - tipH - 8.0f, panel.y + 24.0f, panel.y + panel.h - tipH - 16.0f);
            SDL_FRect tip{ tipX, tipY, tipW, tipH };

            SDL_SetRenderDrawColor(r, 9, 14, 28, 245);
            SDL_RenderFillRect(r, &tip);
            SDL_SetRenderDrawColor(r, 56, 189, 248, 255);
            SDL_RenderRect(r, &tip);

            char l1[88], l2[88], l3[88], l4[88];
            std::snprintf(l1, sizeof(l1), "t=%zu | err=%.4f", sample.step, sample.error);
            std::snprintf(l2, sizeof(l2), "u0:%+.2f  u1:%+.2f", u0, u1);
            std::snprintf(l3, sizeof(l3), "pred x0,x1:%+.2f,%+.2f", x0, x1);
            std::snprintf(l4, sizeof(l4), "true x0,x1:%+.2f,%+.2f", tx0, tx1);

            SDL_SetRenderDrawColor(r, 230, 236, 248, 255);
            SDL_RenderDebugText(r, tip.x + 8.0f, tip.y + 6.0f, l1);
            SDL_SetRenderDrawColor(r, 125, 211, 252, 255);
            SDL_RenderDebugText(r, tip.x + 8.0f, tip.y + 22.0f, l2);
            SDL_SetRenderDrawColor(r, 110, 231, 183, 255);
            SDL_RenderDebugText(r, tip.x + 8.0f, tip.y + 38.0f, l3);
            SDL_SetRenderDrawColor(r, 147, 164, 199, 255);
            SDL_RenderDebugText(r, tip.x + 8.0f, tip.y + 54.0f, l4);
        }

        SDL_SetRenderClipRect(r, nullptr);

        if (maxOffset > 0) {
            SDL_FRect track = scrollbarTrackRect(panel);
            SDL_FRect thumb = scrollbarThumbRect(panel, totalSteps);
            bool thumbHover = gfx::containsPoint(thumb, pointer.x, pointer.y);

            SDL_SetRenderDrawColor(r, 20, 30, 56, 255);
            SDL_RenderFillRect(r, &track);
            SDL_SetRenderDrawColor(r, 56, 74, 120, 255);
            SDL_RenderRect(r, &track);

            if (draggingScrollbar_ || thumbHover) {
                SDL_SetRenderDrawColor(r, 125, 211, 252, 255);
            }
            else {
                SDL_SetRenderDrawColor(r, 56, 189, 248, 235);
            }
            SDL_RenderFillRect(r, &thumb);
        }

        gfx::drawVerticalScrollbar(r, panel, verticalScroll_, maxVerticalScroll_);
    }

    const std::vector<std::pair<SDL_FRect, std::vector<double>>>& TrajectoryPanel::clickableSamples() const {
        return sampleHitboxes_;
    }

    void TrajectoryPanel::scrollVerticalBy(float deltaPixels) {
        verticalScroll_ = std::clamp(verticalScroll_ + deltaPixels, 0.0f, maxVerticalScroll_);
    }

    void TrajectoryPanel::render(
        SDL_Renderer* r,
        const SDL_FRect& panel,
        const IStateProvider& state,
        const PointerState&
    ) {
        gfx::drawPanelBox(r, panel);
        sampleHitboxes_.clear();

        SimulationSnapshot snap = state.snapshot();
        const auto& rollout = snap.liveRollout;
        if (rollout.empty()) return;

        // Tuned for the wider, shorter bottom-center slot in the swapped layout.
        constexpr float topOffset = 35.0f;
        float availH = (std::max)(28.0f, panel.h - topOffset - 8.0f);
        float naturalRowH = availH / static_cast<float>(rollout.size());
        bool twoLineRow = (naturalRowH >= 28.0f);
        float minRowStep = twoLineRow ? 28.0f : 17.0f;
        float rowStep = (std::max)(naturalRowH, minRowStep);
        float contentH = topOffset + static_cast<float>(rollout.size()) * rowStep + 8.0f;

        maxVerticalScroll_ = (std::max)(0.0f, contentH - panel.h);
        verticalScroll_ = std::clamp(verticalScroll_, 0.0f, maxVerticalScroll_);
        float yOff = -verticalScroll_;

        SDL_Rect clip = toSdlRect(panel);
        SDL_SetRenderClipRect(r, &clip);

        SDL_SetRenderDrawColor(r, 147, 164, 199, 255);
        SDL_RenderDebugText(r, panel.x + 12.0f, panel.y + 8.0f, "Rollout (Click row to load x_t)");
        SDL_RenderDebugText(r, panel.x + 12.0f, panel.y + 21.0f, "t   u0,u1         x0,x1,x2,x3             err");

        auto at = [](const std::vector<double>& v, std::size_t idx) -> double {
            return (idx < v.size() && std::isfinite(v[idx])) ? v[idx] : 0.0;
            };

        for (const auto& item : rollout) {
            SDL_FRect rr{
                panel.x + 8.0f,
                panel.y + topOffset + static_cast<float>(item.step) * rowStep + yOff,
                panel.w - 18.0f,
                (std::max)(11.0f, rowStep - 2.0f)
            };
            if (!rectsIntersect(rr, panel)) continue;
            sampleHitboxes_.emplace_back(rr, item.state);

            if (item.step % 2 == 1) {
                SDL_SetRenderDrawColor(r, 20, 30, 56, 255);
                SDL_RenderFillRect(r, &rr);
            }

            double u0 = at(item.control, 0);
            double u1 = at(item.control, 1);
            double x0 = at(item.state, 0);
            double x1 = at(item.state, 1);
            double x2 = at(item.state, 2);
            double x3 = at(item.state, 3);
            bool ok = std::isfinite(item.error) && (item.error < 0.05);

            SDL_SetRenderDrawColor(r, ok ? 52 : 251, ok ? 211 : 113, ok ? 153 : 133, 255);

            if (twoLineRow) {
                char lineA[128];
                char lineB[128];
                std::snprintf(lineA, sizeof(lineA), "%02zu  u:%+.2f,%+.2f          err:%.3f %s",
                    item.step, u0, u1, item.error, ok ? "OK" : "DIFF");
                std::snprintf(lineB, sizeof(lineB), "    x:[%+.2f,%+.2f,%+.2f,%+.2f]",
                    x0, x1, x2, x3);

                SDL_RenderDebugText(r, rr.x + 4.0f, rr.y + 4.0f, lineA);
                SDL_SetRenderDrawColor(r, 180, 198, 228, 255);
                SDL_RenderDebugText(r, rr.x + 4.0f, rr.y + 16.0f, lineB);
            }
            else {
                char compact[160];
                std::snprintf(compact, sizeof(compact), "%02zu %+.1f,%+.1f %+.1f,%+.1f,%+.1f,%+.1f %.2f",
                    item.step, u0, u1, x0, x1, x2, x3, item.error);
                SDL_RenderDebugText(r, rr.x + 4.0f, rr.y + (rr.h - 8.0f) * 0.5f, compact);
            }
        }

        gfx::drawVerticalScrollbar(r, panel, verticalScroll_, maxVerticalScroll_);
        SDL_SetRenderClipRect(r, nullptr);
    }

    bool ErrorFunctionDropdown::isOpen() const { return open_; }
    void ErrorFunctionDropdown::setOpen(bool open) { open_ = open; }
    void ErrorFunctionDropdown::toggleOpen() { open_ = !open_; }

    SDL_FRect ErrorFunctionDropdown::optionRect(const SDL_FRect& anchor, std::size_t idx) const {
        return {
            anchor.x,
            anchor.y + anchor.h + 2.0f + static_cast<float>(idx) * (anchor.h - 2.0f),
            anchor.w,
            anchor.h - 2.0f
        };
    }

    void ErrorFunctionDropdown::renderHeader(
        SDL_Renderer* r,
        const SDL_FRect& anchor,
        ErrorFunctionType selected
    ) const {
        char label[64];
        std::snprintf(label, sizeof(label), "Err: %s %s", errorFunctionName(selected), open_ ? "^" : "v");
        gfx::drawButton(r, anchor, label, open_);
    }

    void ErrorFunctionDropdown::renderPopup(
        SDL_Renderer* r,
        const SDL_FRect& anchor,
        ErrorFunctionType selected
    ) const {
        if (!open_) return;

        constexpr std::size_t kCount = sizeof(kOptions) / sizeof(kOptions[0]);
        SDL_FRect box{
            anchor.x,
            anchor.y + anchor.h + 2.0f,
            anchor.w,
            static_cast<float>(kCount) * (anchor.h - 2.0f)
        };
        SDL_SetRenderDrawColor(r, 9, 14, 28, 252);
        SDL_RenderFillRect(r, &box);
        SDL_SetRenderDrawColor(r, 56, 189, 248, 255);
        SDL_RenderRect(r, &box);

        for (std::size_t i = 0; i < kCount; ++i) {
            gfx::drawButton(r, optionRect(anchor, i), errorFunctionName(kOptions[i]), kOptions[i] == selected);
        }
    }

    bool ErrorFunctionDropdown::handleClick(
        float mx,
        float my,
        const SDL_FRect& anchor,
        IErrorControl& errorControl
    ) {
        if (gfx::containsPoint(anchor, mx, my)) {
            toggleOpen();
            return true;
        }
        if (!open_) return false;

        constexpr std::size_t kCount = sizeof(kOptions) / sizeof(kOptions[0]);
        for (std::size_t i = 0; i < kCount; ++i) {
            if (gfx::containsPoint(optionRect(anchor, i), mx, my)) {
                errorControl.setErrorFunction(kOptions[i]);
                open_ = false;
                return true;
            }
        }
        open_ = false;
        return false;
    }

    ControlScheduleType ScheduleMenuPanel::cycleType(ControlScheduleType t) {
        switch (t) {
        case ControlScheduleType::Constant:    return ControlScheduleType::SineWave;
        case ControlScheduleType::SineWave:    return ControlScheduleType::StepImpulse;
        case ControlScheduleType::StepImpulse:
        default:                               return ControlScheduleType::Constant;
        }
    }

    bool ScheduleMenuPanel::isOpen() const { return open_; }
    void ScheduleMenuPanel::setOpen(bool open) { open_ = open; }
    void ScheduleMenuPanel::toggleOpen() { open_ = !open_; }

    void ScheduleMenuPanel::syncFromSnapshot(const SimulationSnapshot& snap) {
        draftType_ = snap.scheduleType;
        draftParams_ = snap.scheduleParams;
    }

    SDL_FRect ScheduleMenuPanel::typeRect(const SDL_FRect& menu) const {
        return { menu.x + menu.w - 118.0f, menu.y + 38.0f, 102.0f, 22.0f };
    }
    SDL_FRect ScheduleMenuPanel::ampMinusRect(const SDL_FRect& menu) const {
        return { menu.x + menu.w - 84.0f, menu.y + 68.0f, 30.0f, 22.0f };
    }
    SDL_FRect ScheduleMenuPanel::ampPlusRect(const SDL_FRect& menu) const {
        return { menu.x + menu.w - 46.0f, menu.y + 68.0f, 30.0f, 22.0f };
    }
    SDL_FRect ScheduleMenuPanel::freqMinusRect(const SDL_FRect& menu) const {
        return { menu.x + menu.w - 84.0f, menu.y + 98.0f, 30.0f, 22.0f };
    }
    SDL_FRect ScheduleMenuPanel::freqPlusRect(const SDL_FRect& menu) const {
        return { menu.x + menu.w - 46.0f, menu.y + 98.0f, 30.0f, 22.0f };
    }
    SDL_FRect ScheduleMenuPanel::stepMinusRect(const SDL_FRect& menu) const {
        return { menu.x + menu.w - 84.0f, menu.y + 128.0f, 30.0f, 22.0f };
    }
    SDL_FRect ScheduleMenuPanel::stepPlusRect(const SDL_FRect& menu) const {
        return { menu.x + menu.w - 46.0f, menu.y + 128.0f, 30.0f, 22.0f };
    }
    SDL_FRect ScheduleMenuPanel::applyRect(const SDL_FRect& menu) const {
        return { menu.x + 16.0f, menu.y + menu.h - 42.0f, 120.0f, 30.0f };
    }
    SDL_FRect ScheduleMenuPanel::closeRect(const SDL_FRect& menu) const {
        return { menu.x + menu.w - 104.0f, menu.y + menu.h - 42.0f, 88.0f, 30.0f };
    }

    void ScheduleMenuPanel::render(SDL_Renderer* r, const SDL_FRect& menu) const {
        if (!open_) return;

        SDL_SetRenderDrawColor(r, 11, 17, 34, 250);
        SDL_RenderFillRect(r, &menu);
        SDL_SetRenderDrawColor(r, 56, 189, 248, 255);
        SDL_RenderRect(r, &menu);

        SDL_SetRenderDrawColor(r, 230, 236, 248, 255);
        SDL_RenderDebugText(r, menu.x + 16.0f, menu.y + 14.0f, "Control Schedule u_t Parameters");

        SDL_SetRenderDrawColor(r, 147, 164, 199, 255);
        SDL_RenderDebugText(r, menu.x + 16.0f, menu.y + 45.0f, "Schedule Type:");
        gfx::drawButton(r, typeRect(menu), controlScheduleName(draftType_), false);

        char ampLine[64];
        std::snprintf(ampLine, sizeof(ampLine), "Sine Amp: %.2f", draftParams_.sineAmp);
        SDL_RenderDebugText(r, menu.x + 16.0f, menu.y + 75.0f, ampLine);
        gfx::drawButton(r, ampMinusRect(menu), "-", draftParams_.sineAmp > kMinAmp + 1e-6);
        gfx::drawButton(r, ampPlusRect(menu), "+", draftParams_.sineAmp < kMaxAmp - 1e-6);

        char freqLine[64];
        std::snprintf(freqLine, sizeof(freqLine), "Sine Freq: %.2f", draftParams_.sineFreq);
        SDL_RenderDebugText(r, menu.x + 16.0f, menu.y + 105.0f, freqLine);
        gfx::drawButton(r, freqMinusRect(menu), "-", draftParams_.sineFreq > kMinFreq + 1e-6);
        gfx::drawButton(r, freqPlusRect(menu), "+", draftParams_.sineFreq < kMaxFreq - 1e-6);

        char stepLine[64];
        std::snprintf(stepLine, sizeof(stepLine), "Step Onset t_step: %zu", draftParams_.impulseStartStep);
        SDL_RenderDebugText(r, menu.x + 16.0f, menu.y + 135.0f, stepLine);
        gfx::drawButton(r, stepMinusRect(menu), "-", draftParams_.impulseStartStep > 0);
        gfx::drawButton(r, stepPlusRect(menu), "+", draftParams_.impulseStartStep < kMaxImpulseStep);

        gfx::drawButton(r, applyRect(menu), "Apply u_t", true);
        gfx::drawButton(r, closeRect(menu), "Close", false);
    }

    bool ScheduleMenuPanel::handleClick(
        float mx,
        float my,
        const SDL_FRect& menu,
        IScheduleControl& scheduleControl
    ) {
        if (!open_) return false;
        if (!gfx::containsPoint(menu, mx, my)) return false;

        if (gfx::containsPoint(typeRect(menu), mx, my)) {
            draftType_ = cycleType(draftType_);
            return true;
        }
        if (gfx::containsPoint(ampMinusRect(menu), mx, my)) {
            draftParams_.sineAmp = (std::max)(kMinAmp, std::round((draftParams_.sineAmp - kAmpStep) * 100.0) / 100.0);
            return true;
        }
        if (gfx::containsPoint(ampPlusRect(menu), mx, my)) {
            draftParams_.sineAmp = (std::min)(kMaxAmp, std::round((draftParams_.sineAmp + kAmpStep) * 100.0) / 100.0);
            return true;
        }
        if (gfx::containsPoint(freqMinusRect(menu), mx, my)) {
            draftParams_.sineFreq = (std::max)(kMinFreq, std::round((draftParams_.sineFreq - kFreqStep) * 100.0) / 100.0);
            return true;
        }
        if (gfx::containsPoint(freqPlusRect(menu), mx, my)) {
            draftParams_.sineFreq = (std::min)(kMaxFreq, std::round((draftParams_.sineFreq + kFreqStep) * 100.0) / 100.0);
            return true;
        }
        if (gfx::containsPoint(stepMinusRect(menu), mx, my)) {
            if (draftParams_.impulseStartStep > 0) --draftParams_.impulseStartStep;
            return true;
        }
        if (gfx::containsPoint(stepPlusRect(menu), mx, my)) {
            if (draftParams_.impulseStartStep < kMaxImpulseStep) ++draftParams_.impulseStartStep;
            return true;
        }
        if (gfx::containsPoint(applyRect(menu), mx, my)) {
            scheduleControl.applySchedule(draftType_, draftParams_);
            open_ = false;
            return true;
        }
        if (gfx::containsPoint(closeRect(menu), mx, my)) {
            open_ = false;
            return true;
        }
        return true;
    }

    ActivationType TopologyMenuPanel::cycleActivation(ActivationType current) {
        switch (current) {
        case ActivationType::Linear:  return ActivationType::Sigmoid;
        case ActivationType::Sigmoid: return ActivationType::ReLU;
        case ActivationType::ReLU:    return ActivationType::Tanh;
        case ActivationType::Tanh:
        default:                      return ActivationType::Linear;
        }
    }

    SystemRegimeType TopologyMenuPanel::cycleRegime(SystemRegimeType current) {
        switch (current) {
        case SystemRegimeType::Damped:      return SystemRegimeType::Oscillatory;
        case SystemRegimeType::Oscillatory: return SystemRegimeType::Unstable;
        case SystemRegimeType::Unstable:
        default:                            return SystemRegimeType::Damped;
        }
    }

    void TopologyMenuPanel::ensureDraftActivationsMatch() {
        if (draftLayers_.size() < 2) return;
        std::size_t needed = draftLayers_.size() - 1;
        if (draftActivations_.size() == needed) return;

        std::vector<ActivationType> updated(needed, ActivationType::Linear);
        for (std::size_t i = 0; i < (std::min)(needed, draftActivations_.size()); ++i) {
            updated[i] = draftActivations_[i];
        }
        draftActivations_ = std::move(updated);
    }

    bool TopologyMenuPanel::isOpen() const { return open_; }
    void TopologyMenuPanel::setOpen(bool open) { open_ = open; }
    void TopologyMenuPanel::toggleOpen() { open_ = !open_; }

    void TopologyMenuPanel::syncFromSnapshot(const SimulationSnapshot& snap) {
        if (snap.layerSizes.size() >= 2) {
            draftLayers_ = snap.layerSizes;
            draftActivations_ = snap.activations;
            draftLearningRate_ = snap.learningRate;
            draftRegime_ = snap.regime;
            ensureDraftActivationsMatch();
        }
    }

    SDL_FRect TopologyMenuPanel::regimeCycleRect(const SDL_FRect& menu) const {
        return { menu.x + menu.w - 134.0f, menu.y + 36.0f, 118.0f, 22.0f };
    }
    SDL_FRect TopologyMenuPanel::lrMinusRect(const SDL_FRect& menu) const {
        return { menu.x + menu.w - 84.0f, menu.y + 62.0f, 30.0f, 22.0f };
    }
    SDL_FRect TopologyMenuPanel::lrPlusRect(const SDL_FRect& menu) const {
        return { menu.x + menu.w - 46.0f, menu.y + 62.0f, 30.0f, 22.0f };
    }
    SDL_FRect TopologyMenuPanel::layerMinusRect(const SDL_FRect& menu) const {
        return { menu.x + menu.w - 84.0f, menu.y + 88.0f, 30.0f, 22.0f };
    }
    SDL_FRect TopologyMenuPanel::layerPlusRect(const SDL_FRect& menu) const {
        return { menu.x + menu.w - 46.0f, menu.y + 88.0f, 30.0f, 22.0f };
    }
    SDL_FRect TopologyMenuPanel::neuronMinusRect(const SDL_FRect& menu, std::size_t hiddenIdx) const {
        float y = menu.y + 144.0f + static_cast<float>(hiddenIdx) * 32.0f;
        return { menu.x + menu.w - 176.0f, y, 28.0f, 22.0f };
    }
    SDL_FRect TopologyMenuPanel::neuronPlusRect(const SDL_FRect& menu, std::size_t hiddenIdx) const {
        float y = menu.y + 144.0f + static_cast<float>(hiddenIdx) * 32.0f;
        return { menu.x + menu.w - 142.0f, y, 28.0f, 22.0f };
    }
    SDL_FRect TopologyMenuPanel::hiddenActRect(const SDL_FRect& menu, std::size_t hiddenIdx) const {
        float y = menu.y + 144.0f + static_cast<float>(hiddenIdx) * 32.0f;
        return { menu.x + menu.w - 106.0f, y, 90.0f, 22.0f };
    }
    SDL_FRect TopologyMenuPanel::outputActRect(const SDL_FRect& menu) const {
        return { menu.x + menu.w - 106.0f, menu.y + 116.0f, 90.0f, 22.0f };
    }
    SDL_FRect TopologyMenuPanel::applyRect(const SDL_FRect& menu) const {
        return { menu.x + 16.0f, menu.y + menu.h - 42.0f, 150.0f, 30.0f };
    }
    SDL_FRect TopologyMenuPanel::cancelRect(const SDL_FRect& menu) const {
        return { menu.x + menu.w - 116.0f, menu.y + menu.h - 42.0f, 100.0f, 30.0f };
    }

    void TopologyMenuPanel::render(SDL_Renderer* r, const SDL_FRect& menu) const {
        if (!open_) return;

        SDL_SetRenderDrawColor(r, 11, 17, 34, 250);
        SDL_RenderFillRect(r, &menu);
        SDL_SetRenderDrawColor(r, 56, 189, 248, 255);
        SDL_RenderRect(r, &menu);

        SDL_SetRenderDrawColor(r, 230, 236, 248, 255);
        SDL_RenderDebugText(r, menu.x + 16.0f, menu.y + 12.0f, "Dynamics Regime, Topology & LR");

        SDL_SetRenderDrawColor(r, 147, 164, 199, 255);
        SDL_RenderDebugText(r, menu.x + 16.0f, menu.y + 43.0f, "System Regime:");
        gfx::drawButton(r, regimeCycleRect(menu), systemRegimeName(draftRegime_), false);

        char lrLine[64];
        std::snprintf(lrLine, sizeof(lrLine), "Learning Rate: %.3f", draftLearningRate_);
        SDL_RenderDebugText(r, menu.x + 16.0f, menu.y + 69.0f, lrLine);
        gfx::drawButton(r, lrMinusRect(menu), "-", draftLearningRate_ > kMinLr + 1e-6);
        gfx::drawButton(r, lrPlusRect(menu), "+", draftLearningRate_ < kMaxLr - 1e-6);

        std::size_t hiddenCount = (draftLayers_.size() >= 2) ? (draftLayers_.size() - 2) : 0;
        char layerLine[64];
        std::snprintf(layerLine, sizeof(layerLine), "Hidden Layers: %zu (Total: %zu)",
            hiddenCount, draftLayers_.size());
        SDL_RenderDebugText(r, menu.x + 16.0f, menu.y + 95.0f, layerLine);
        gfx::drawButton(r, layerMinusRect(menu), "-", hiddenCount > kMinHiddenLayers);
        gfx::drawButton(r, layerPlusRect(menu), "+", hiddenCount < kMaxHiddenLayers);

        char outLine[64];
        std::snprintf(outLine, sizeof(outLine), "In=%zu Out=%zu  OutAct:",
            draftLayers_.front(), draftLayers_.back());
        SDL_RenderDebugText(r, menu.x + 16.0f, menu.y + 122.0f, outLine);

        ActivationType outAct = draftActivations_.empty() ? ActivationType::Linear : draftActivations_.back();
        gfx::drawButton(r, outputActRect(menu), gfx::activationName(outAct), false);

        for (std::size_t h = 0; h < hiddenCount; ++h) {
            std::size_t neurons = draftLayers_[h + 1];
            ActivationType act = (h < draftActivations_.size()) ? draftActivations_[h] : ActivationType::Linear;
            float y = menu.y + 144.0f + static_cast<float>(h) * 32.0f;

            char rowBuf[64];
            std::snprintf(rowBuf, sizeof(rowBuf), "H%zu: %zu n", h + 1, neurons);
            SDL_SetRenderDrawColor(r, 230, 236, 248, 255);
            SDL_RenderDebugText(r, menu.x + 16.0f, y + 7.0f, rowBuf);

            gfx::drawButton(r, neuronMinusRect(menu, h), "-", neurons > kMinNeurons);
            gfx::drawButton(r, neuronPlusRect(menu, h), "+", neurons < kMaxNeurons);
            gfx::drawButton(r, hiddenActRect(menu, h), gfx::activationName(act), false);
        }

        gfx::drawButton(r, applyRect(menu), "Apply & Reset", true);
        gfx::drawButton(r, cancelRect(menu), "Close", false);
    }

    bool TopologyMenuPanel::handleClick(
        float mx,
        float my,
        const SDL_FRect& menu,
        ITopologyControl& topologyControl,
        ITrainingControl& trainingControl
    ) {
        if (!open_) return false;
        if (!gfx::containsPoint(menu, mx, my)) return false;

        ensureDraftActivationsMatch();
        std::size_t hiddenCount = (draftLayers_.size() >= 2) ? (draftLayers_.size() - 2) : 0;

        if (gfx::containsPoint(regimeCycleRect(menu), mx, my)) {
            draftRegime_ = cycleRegime(draftRegime_);
            return true;
        }
        if (gfx::containsPoint(lrMinusRect(menu), mx, my)) {
            draftLearningRate_ = (std::max)(kMinLr, std::round((draftLearningRate_ - kLrStep) * 1000.0) / 1000.0);
            return true;
        }
        if (gfx::containsPoint(lrPlusRect(menu), mx, my)) {
            draftLearningRate_ = (std::min)(kMaxLr, std::round((draftLearningRate_ + kLrStep) * 1000.0) / 1000.0);
            return true;
        }
        if (gfx::containsPoint(layerMinusRect(menu), mx, my)) {
            if (hiddenCount > kMinHiddenLayers) {
                draftLayers_.erase(draftLayers_.end() - 2);
                ensureDraftActivationsMatch();
            }
            return true;
        }
        if (gfx::containsPoint(layerPlusRect(menu), mx, my)) {
            if (hiddenCount < kMaxHiddenLayers) {
                draftLayers_.insert(draftLayers_.end() - 1, 16);
                draftActivations_.insert(draftActivations_.end() - 1, ActivationType::Linear);
                ensureDraftActivationsMatch();
            }
            return true;
        }
        if (gfx::containsPoint(outputActRect(menu), mx, my)) {
            if (!draftActivations_.empty()) {
                draftActivations_.back() = cycleActivation(draftActivations_.back());
            }
            return true;
        }

        for (std::size_t h = 0; h < hiddenCount; ++h) {
            if (gfx::containsPoint(neuronMinusRect(menu, h), mx, my)) {
                if (draftLayers_[h + 1] > kMinNeurons) --draftLayers_[h + 1];
                return true;
            }
            if (gfx::containsPoint(neuronPlusRect(menu, h), mx, my)) {
                if (draftLayers_[h + 1] < kMaxNeurons) ++draftLayers_[h + 1];
                return true;
            }
            if (gfx::containsPoint(hiddenActRect(menu, h), mx, my)) {
                draftActivations_[h] = cycleActivation(draftActivations_[h]);
                return true;
            }
        }

        if (gfx::containsPoint(applyRect(menu), mx, my)) {
            ensureDraftActivationsMatch();
            trainingControl.setAutoTrain(false);
            topologyControl.applyTopology(draftLayers_, draftActivations_, draftLearningRate_, draftRegime_);
            open_ = false;
            return true;
        }
        if (gfx::containsPoint(cancelRect(menu), mx, my)) {
            open_ = false;
            return true;
        }
        return true;
    }

    UiLayout computeLayout(int winW, int winH) {
        UiLayout l{};
        l.btnTrain = { 16.0f, 14.0f, 120.0f, 30.0f };
        l.btnStep100 = { 144.0f, 14.0f, 105.0f, 30.0f };
        l.btnStep4000 = { 257.0f, 14.0f, 115.0f, 30.0f };
        l.btnReset = { 380.0f, 14.0f, 95.0f, 30.0f };
        l.btnTopology = { 483.0f, 14.0f, 148.0f, 30.0f };
        l.errorDropdown = { 639.0f, 14.0f, 124.0f, 30.0f };

        constexpr float rightW = 420.0f;
        l.rightX = static_cast<float>(winW) - (rightW + 16.0f);

        for (int i = 0; i < 4; ++i) {
            float baseX = l.rightX + static_cast<float>(i) * 105.0f;
            l.stateAdjustButtons[i * 2] = { baseX, 50.0f, 22.0f, 22.0f };
            l.stateAdjustButtons[i * 2 + 1] = { baseX + 76.0f, 50.0f, 22.0f, 22.0f };
        }

        for (int k = 0; k < 2; ++k) {
            float baseX = l.rightX + static_cast<float>(k) * 106.0f;
            l.controlAdjustButtons[k * 2] = { baseX, 74.0f, 18.0f, 20.0f };
            l.controlAdjustButtons[k * 2 + 1] = { baseX + 78.0f, 74.0f, 18.0f, 20.0f };
        }
        l.btnSchedule = { l.rightX + 216.0f, 74.0f, 76.0f, 20.0f };
        l.btnScheduleMenu = { l.rightX + 296.0f, 74.0f, 76.0f, 20.0f };
        l.rolloutAdjustButtons[0] = { l.rightX + 376.0f, 74.0f, 20.0f, 20.0f };
        l.rolloutAdjustButtons[1] = { l.rightX + 400.0f, 74.0f, 20.0f, 20.0f };

        float leftW = (std::max)(300.0f, l.rightX - 32.0f);
        float netH = (std::max)(200.0f, static_cast<float>(winH) * 0.45f);
        float botH = (std::max)(120.0f, static_cast<float>(winH) - (88.0f + netH + 26.0f));
        float halfLeftW = (std::max)(150.0f, (leftW - 12.0f) * 0.5f);

        l.netPanel = { 16.0f, 88.0f, leftW, netH };
        l.lossPanel = { 16.0f, l.netPanel.y + l.netPanel.h + 12.0f, halfLeftW, botH };
        l.trajPanel = { 16.0f + halfLeftW + 12.0f, l.netPanel.y + l.netPanel.h + 12.0f, halfLeftW, botH };
        l.trajPlotPanel = { l.rightX, 126.0f, rightW, (std::max)(140.0f, static_cast<float>(winH) - 142.0f) };

        l.topologyMenu = { 24.0f, 52.0f, 430.0f, 404.0f };
        l.scheduleMenu = { 466.0f, 52.0f, 340.0f, 224.0f };
        return l;
    }

    void SdlEventDispatcher::processEvents(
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
    ) const {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_EVENT_QUIT) {
                running = false;
            }
            else if (ev.type == SDL_EVENT_MOUSE_MOTION) {
                pointer.x = ev.motion.x;
                pointer.y = ev.motion.y;
                if (trajPlotPanel.isDraggingScrollbar()) {
                    trajPlotPanel.updateScrollbarDrag(pointer.x, layout.trajPlotPanel, provider.rolloutSteps());
                }
            }
            else if (ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN && ev.button.button == SDL_BUTTON_LEFT) {
                pointer.x = ev.button.x;
                pointer.y = ev.button.y;
                pointer.leftDown = true;
                pointer.leftPressedThisFrame = true;

                if (trajPlotPanel.beginScrollbarDrag(
                    ev.button.x, ev.button.y, layout.trajPlotPanel, provider.rolloutSteps())) {
                    continue;
                }

                handleLeftClick(
                    ev.button.x, ev.button.y, layout, trajPanel,
                    topologyMenu, scheduleMenu, errorDropdown, provider,
                    trainingControl, topologyControl, errorControl, scheduleControl
                );
            }
            else if (ev.type == SDL_EVENT_MOUSE_BUTTON_UP && ev.button.button == SDL_BUTTON_LEFT) {
                pointer.x = ev.button.x;
                pointer.y = ev.button.y;
                pointer.leftDown = false;
                pointer.leftReleasedThisFrame = true;
                trajPlotPanel.endScrollbarDrag();
            }
            else if (ev.type == SDL_EVENT_MOUSE_WHEEL) {
                float px = pointer.x;
                float py = pointer.y;
                if (gfx::containsPoint(layout.trajPlotPanel, px, py)) {
                    const SDL_Keymod mods = SDL_GetModState();
                    bool shiftHeld = (mods & SDL_KMOD_SHIFT) != 0;
                    float horizInput = (std::fabs(ev.wheel.x) > std::fabs(ev.wheel.y))
                        ? ev.wheel.x
                        : (shiftHeld ? ev.wheel.y : 0.0f);
                    if (std::fabs(horizInput) > 0.0f) {
                        int stepDelta = static_cast<int>(std::round(-horizInput * 2.0f));
                        if (stepDelta != 0) {
                            trajPlotPanel.scrollBy(stepDelta, provider.rolloutSteps());
                        }
                    }
                    if (!shiftHeld && std::fabs(ev.wheel.y) > 0.0f) {
                        trajPlotPanel.scrollVerticalBy(-ev.wheel.y * 24.0f);
                    }
                }
                else if (gfx::containsPoint(layout.trajPanel, px, py)) {
                    if (std::fabs(ev.wheel.y) > 0.0f) {
                        trajPanel.scrollVerticalBy(-ev.wheel.y * 28.0f);
                    }
                }
                else if (gfx::containsPoint(layout.netPanel, px, py)) {
                    if (std::fabs(ev.wheel.y) > 0.0f) {
                        graphPanel.scrollVerticalBy(-ev.wheel.y * 24.0f);
                    }
                }
                else if (gfx::containsPoint(layout.lossPanel, px, py)) {
                    if (std::fabs(ev.wheel.y) > 0.0f) {
                        lossPanel.scrollVerticalBy(-ev.wheel.y * 24.0f);
                    }
                }
            }
        }
    }

    void SdlEventDispatcher::handleLeftClick(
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
    ) const {
        if (errorDropdown.handleClick(mx, my, layout.errorDropdown, errorControl)) return;

        if (gfx::containsPoint(layout.btnScheduleMenu, mx, my)) {
            if (!scheduleMenu.isOpen()) {
                scheduleMenu.syncFromSnapshot(provider.snapshot());
                topologyMenu.setOpen(false);
            }
            scheduleMenu.toggleOpen();
            return;
        }

        if (scheduleMenu.isOpen()) {
            if (scheduleMenu.handleClick(mx, my, layout.scheduleMenu, scheduleControl)) {
                return;
            }
        }

        if (gfx::containsPoint(layout.btnTopology, mx, my)) {
            if (!topologyMenu.isOpen()) {
                topologyMenu.syncFromSnapshot(provider.snapshot());
                scheduleMenu.setOpen(false);
            }
            topologyMenu.toggleOpen();
            return;
        }

        if (topologyMenu.isOpen()) {
            if (topologyMenu.handleClick(mx, my, layout.topologyMenu, topologyControl, trainingControl)) {
                return;
            }
        }

        if (gfx::containsPoint(layout.btnTrain, mx, my)) {
            trainingControl.toggleAutoTrain();
            return;
        }
        if (gfx::containsPoint(layout.btnStep100, mx, my)) {
            trainingControl.setAutoTrain(false);
            trainingControl.stepEpochs(100);
            return;
        }
        if (gfx::containsPoint(layout.btnStep4000, mx, my)) {
            trainingControl.setAutoTrain(false);
            trainingControl.stepEpochs(4000);
            return;
        }
        if (gfx::containsPoint(layout.btnReset, mx, my)) {
            trainingControl.reset();
            return;
        }
        if (gfx::containsPoint(layout.btnSchedule, mx, my)) {
            trainingControl.cycleControlSchedule();
            return;
        }
        if (gfx::containsPoint(layout.rolloutAdjustButtons[0], mx, my)) {
            std::size_t cur = provider.rolloutSteps();
            trainingControl.setRolloutSteps(cur > ControlledDynamicsController::kMinRolloutSteps
                ? cur - 2
                : ControlledDynamicsController::kMinRolloutSteps);
            return;
        }
        if (gfx::containsPoint(layout.rolloutAdjustButtons[1], mx, my)) {
            std::size_t cur = provider.rolloutSteps();
            trainingControl.setRolloutSteps(cur < ControlledDynamicsController::kMaxRolloutSteps
                ? cur + 2
                : ControlledDynamicsController::kMaxRolloutSteps);
            return;
        }

        SimulationSnapshot snap = provider.snapshot();
        for (int i = 0; i < 4; ++i) {
            double cur = (static_cast<std::size_t>(i) < snap.liveState.size()) ? snap.liveState[i] : 0.0;
            if (gfx::containsPoint(layout.stateAdjustButtons[i * 2], mx, my)) {
                trainingControl.setLiveStateCoord(static_cast<std::size_t>(i), cur - 0.25);
                return;
            }
            if (gfx::containsPoint(layout.stateAdjustButtons[i * 2 + 1], mx, my)) {
                trainingControl.setLiveStateCoord(static_cast<std::size_t>(i), cur + 0.25);
                return;
            }
        }

        for (int k = 0; k < 2; ++k) {
            double curU = (static_cast<std::size_t>(k) < snap.liveBaseControl.size()) ? snap.liveBaseControl[k] : 0.0;
            if (gfx::containsPoint(layout.controlAdjustButtons[k * 2], mx, my)) {
                trainingControl.setLiveControlCoord(static_cast<std::size_t>(k), curU - 0.25);
                return;
            }
            if (gfx::containsPoint(layout.controlAdjustButtons[k * 2 + 1], mx, my)) {
                trainingControl.setLiveControlCoord(static_cast<std::size_t>(k), curU + 0.25);
                return;
            }
        }

        for (const auto& [rect, stateVec] : trajPanel.clickableSamples()) {
            if (gfx::containsPoint(rect, mx, my)) {
                trainingControl.setLiveState(stateVec);
                return;
            }
        }
    }

} // namespace solid_xor_gui