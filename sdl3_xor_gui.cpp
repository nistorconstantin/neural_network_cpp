#include "sdl3_xor_gui.h"
#include "Layer.h"
#include "Neuron.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace solid_xor_gui {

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
            double delta = std::max(1e-6, huberDelta);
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

    std::vector<std::pair<std::vector<double>, std::vector<double>>> XorDataset::build4BitTable() {
        std::vector<std::pair<std::vector<double>, std::vector<double>>> rows;
        rows.reserve(16);
        for (int mask = 0; mask < 16; ++mask) {
            int b0 = (mask >> 3) & 1;
            int b1 = (mask >> 2) & 1;
            int b2 = (mask >> 1) & 1;
            int b3 = mask & 1;
            int parity = b0 ^ b1 ^ b2 ^ b3;
            rows.push_back({
                { static_cast<double>(b0), static_cast<double>(b1), static_cast<double>(b2), static_cast<double>(b3) },
                { static_cast<double>(parity) }
                });
        }
        return rows;
    }

    XorTrainerController::XorTrainerController(
        std::vector<std::size_t> hiddenAndOutSizes,
        std::vector<ActivationType> activations,
        double learningRate,
        int targetEpochs,
        int stepsPerFrame,
        ErrorFunctionType errorFunction
    )
        : layerSizes_(fitIoDimensions(hiddenAndOutSizes)),
        activations_(std::move(activations)),
        errorFunction_(errorFunction),
        learningRate_(learningRate),
        targetEpochs_(targetEpochs),
        stepsPerFrame_(stepsPerFrame),
        dataset_(XorDataset::build4BitTable()) {
        activations_ = normalizeActivations(layerSizes_.size(), activations_);
        indices_.resize(dataset_.size());
        std::iota(indices_.begin(), indices_.end(), 0);
        reset();
    }

    std::vector<std::size_t> XorTrainerController::fitIoDimensions(
        const std::vector<std::size_t>& candidateSizes
    ) const {
        if (candidateSizes.size() < 2) {
            return { 4, 8, 4, 1 };
        }
        std::vector<std::size_t> fitted = candidateSizes;
        fitted.front() = 4;
        fitted.back() = 1;
        return fitted;
    }

    std::vector<ActivationType> XorTrainerController::normalizeActivations(
        std::size_t numLayers,
        const std::vector<ActivationType>& candidate
    ) const {
        if (numLayers < 2) return {};
        std::size_t needed = numLayers - 1;
        std::vector<ActivationType> result(needed, ActivationType::Tanh);
        result.back() = ActivationType::Sigmoid;
        for (std::size_t i = 0; i < std::min(needed, candidate.size()); ++i) {
            result[i] = candidate[i];
        }
        return result;
    }

    void XorTrainerController::applyTopology(
        const std::vector<std::size_t>& newLayerSizes,
        const std::vector<ActivationType>& newActivations,
        double newLearningRate
    ) {
        layerSizes_ = fitIoDimensions(newLayerSizes);
        activations_ = normalizeActivations(layerSizes_.size(), newActivations);
        learningRate_ = std::clamp(newLearningRate, TopologyMenuPanel::kMinLr, TopologyMenuPanel::kMaxLr);
        reset();
    }

    void XorTrainerController::setErrorFunction(ErrorFunctionType fn) {
        if (errorFunction_ == fn) return;
        errorFunction_ = fn;
        currentLoss_ = computeDatasetError();
        if (!lossHistory_.empty()) {
            lossHistory_.back() = currentLoss_;
        }
        else {
            lossHistory_.push_back(currentLoss_);
        }
    }

    void XorTrainerController::reset() {
        rng_.seed(123);
        net_ = std::make_unique<Network>(layerSizes_, learningRate_, activations_);
        currentEpoch_ = 0;
        autoTrain_ = false;
        lossHistory_.clear();

        currentLoss_ = computeDatasetError();
        lossHistory_.push_back(currentLoss_);
    }

    void XorTrainerController::stepEpochs(int count) {
        if (dataset_.empty()) return;
        for (int s = 0; s < count && currentEpoch_ < targetEpochs_; ++s) {
            ++currentEpoch_;
            std::shuffle(indices_.begin(), indices_.end(), rng_);
            for (std::size_t idx : indices_) {
                net_->train(dataset_[idx].first, dataset_[idx].second);
            }
            currentLoss_ = computeDatasetError();
            if (currentEpoch_ % 50 == 0 || currentEpoch_ == targetEpochs_ || currentEpoch_ == 1) {
                lossHistory_.push_back(currentLoss_);
            }
        }
        if (currentEpoch_ >= targetEpochs_) {
            autoTrain_ = false;
        }
    }

    void XorTrainerController::toggleAutoTrain() {
        if (currentEpoch_ < targetEpochs_) {
            autoTrain_ = !autoTrain_;
        }
    }

    void XorTrainerController::setAutoTrain(bool enabled) {
        autoTrain_ = enabled && (currentEpoch_ < targetEpochs_);
    }

    void XorTrainerController::toggleLiveBit(std::size_t index) {
        if (index < liveInputs_.size()) {
            liveInputs_[index] = (liveInputs_[index] > 0.5) ? 0.0 : 1.0;
        }
    }

    void XorTrainerController::setLiveInputs(const std::vector<double>& inputs) {
        if (inputs.size() == liveInputs_.size()) {
            liveInputs_ = inputs;
        }
    }

    void XorTrainerController::tick() {
        if (autoTrain_ && currentEpoch_ < targetEpochs_) {
            stepEpochs(stepsPerFrame_);
        }
    }

    SimulationSnapshot XorTrainerController::snapshot() const {
        return SimulationSnapshot{
            layerSizes_,
            activations_,
            errorFunction_,
            learningRate_,
            currentEpoch_,
            targetEpochs_,
            stepsPerFrame_,
            currentLoss_,
            autoTrain_,
            liveInputs_,
            lossHistory_,
            net_.get()
        };
    }

    double XorTrainerController::predict(const std::vector<double>& inputs) const {
        auto out = net_->predict(inputs);
        return out.empty() ? 0.0 : out[0];
    }

    std::vector<TruthTableRow> XorTrainerController::evaluateTruthTable() const {
        std::vector<TruthTableRow> rows;
        rows.reserve(dataset_.size());
        for (std::size_t i = 0; i < dataset_.size(); ++i) {
            const auto& [inVec, targetVec] = dataset_[i];
            double target = targetVec.empty() ? 0.0 : targetVec[0];
            double pred = predict(inVec);
            double err = computeErrorValue(errorFunction_, pred, target);
            rows.push_back(TruthTableRow{ i, inVec, target, pred, err });
        }
        return rows;
    }

    double XorTrainerController::computeDatasetError() const {
        if (dataset_.empty()) return 0.0;
        double total = 0.0;
        for (const auto& [inVec, targetVec] : dataset_) {
            double target = targetVec.empty() ? 0.0 : targetVec[0];
            double pred = predict(inVec);
            total += computeErrorValue(errorFunction_, pred, target);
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

    } // namespace gfx

    void NetworkGraphPanel::render(
        SDL_Renderer* r,
        const SDL_FRect& panel,
        const IStateProvider& state,
        const PointerState& pointer
    ) {
        gfx::drawPanelBox(r, panel);
        SimulationSnapshot snap = state.snapshot();
        if (!snap.network || snap.layerSizes.empty()) return;

        struct NodeVisual {
            float x = 0.0f, y = 0.0f, rad = 10.0f;
            double output = 0.0, z = 0.0, bias = 0.0;
            std::string label, act;
            std::vector<double> weights;
        };

        std::vector<std::vector<NodeVisual>> grid(snap.layerSizes.size());
        constexpr float padX = 72.0f;
        constexpr float padY = 42.0f;
        float colGap = (snap.layerSizes.size() > 1)
            ? ((panel.w - padX * 2.0f) / static_cast<float>(snap.layerSizes.size() - 1))
            : 0.0f;

        for (std::size_t l = 0; l < snap.layerSizes.size(); ++l) {
            std::size_t count = snap.layerSizes[l];
            float x = panel.x + padX + static_cast<float>(l) * colGap;
            float rowGap = (count > 1) ? ((panel.h - padY * 2.0f) / static_cast<float>(count - 1)) : 0.0f;

            for (std::size_t n = 0; n < count; ++n) {
                float y = (count == 1)
                    ? (panel.y + panel.h * 0.5f)
                    : (panel.y + padY + static_cast<float>(n) * rowGap);
                float rad = (count > 12) ? 6.0f : ((count > 8) ? 8.5f : 12.0f);

                NodeVisual nv{};
                nv.x = x;
                nv.y = y;
                nv.rad = rad;

                if (l == 0) {
                    nv.output = (n < snap.liveInputs.size()) ? snap.liveInputs[n] : 0.0;
                    nv.z = nv.output;
                    nv.bias = 0.0;
                    nv.label = "b" + std::to_string(n);
                    nv.act = "Input";
                }
                else {
                    const auto& nrn = snap.network->layers()[l - 1].neurons()[n];
                    nv.output = nrn.output();
                    nv.z = nrn.weightedSum();
                    nv.bias = nrn.bias();
                    nv.weights = nrn.weights();
                    nv.act = gfx::activationName(snap.activations[l - 1]);
                    nv.label = (l == snap.layerSizes.size() - 1)
                        ? "XOR_Out"
                        : ("h" + std::to_string(l) + "_" + std::to_string(n));
                }
                grid[l].push_back(std::move(nv));
            }

            char hdr[64];
            std::snprintf(hdr, sizeof(hdr), "%s (%zu)",
                (l == 0) ? "Input" : ((l == snap.layerSizes.size() - 1) ? "Output" : "Hidden"),
                count);
            SDL_SetRenderDrawColor(r, 147, 164, 199, 255);
            SDL_RenderDebugText(r, x - 30.0f, panel.y + 12.0f, hdr);
        }

        for (std::size_t l = 1; l < grid.size(); ++l) {
            for (std::size_t n = 0; n < grid[l].size(); ++n) {
                const auto& dst = grid[l][n];
                for (std::size_t prev = 0; prev < grid[l - 1].size(); ++prev) {
                    const auto& src = grid[l - 1][prev];
                    double wt = (prev < dst.weights.size()) ? dst.weights[prev] : 0.0;
                    double mag = std::min(1.0, std::fabs(wt) / 2.5);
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
                float actMag = static_cast<float>(std::clamp(std::fabs(nv.output), 0.0, 1.0));
                Uint8 fillA = static_cast<Uint8>(75 + actMag * 180);
                gfx::drawFilledCircle(r, nv.x, nv.y, nv.rad, 56, 189, 248, fillA);
                gfx::drawCircleRing(r, nv.x, nv.y, nv.rad, 230, 236, 248, 255);

                float dx = pointer.x - nv.x;
                float dy = pointer.y - nv.y;
                if (dx * dx + dy * dy <= (nv.rad + 4.0f) * (nv.rad + 4.0f)) {
                    hovered = &nv;
                }
            }
        }

        if (hovered) {
            SDL_FRect tip{
                std::min(pointer.x + 14.0f, panel.x + panel.w - 190.0f),
                std::min(pointer.y + 14.0f, panel.y + panel.h - 72.0f),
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
    }

    void LossChartPanel::render(
        SDL_Renderer* r,
        const SDL_FRect& panel,
        const IStateProvider& state,
        const PointerState&
    ) {
        gfx::drawPanelBox(r, panel);
        SimulationSnapshot snap = state.snapshot();

        char title[96];
        std::snprintf(title, sizeof(title), "4-Bit XOR %s Training Loss",
            errorFunctionName(snap.errorFunction));
        SDL_SetRenderDrawColor(r, 147, 164, 199, 255);
        SDL_RenderDebugText(r, panel.x + 12.0f, panel.y + 8.0f, title);

        if (snap.lossHistory.size() < 2) return;

        constexpr float padL = 46.0f, padR = 16.0f, padT = 26.0f, padB = 20.0f;
        float pw = std::max(10.0f, panel.w - padL - padR);
        float ph = std::max(10.0f, panel.h - padT - padB);

        double maxLoss = 0.05;
        for (double v : snap.lossHistory) {
            if (std::isfinite(v)) {
                maxLoss = std::max(maxLoss, v);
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
            float y0 = panel.y + padT + ph - static_cast<float>(n0) * ph;
            float y1 = panel.y + padT + ph - static_cast<float>(n1) * ph;
            SDL_RenderLine(r, x0, y0, x1, y1);
        }
    }

    const std::vector<std::pair<SDL_FRect, std::vector<double>>>& TruthTablePanel::clickableRows() const {
        return rowHitboxes_;
    }

    void TruthTablePanel::render(
        SDL_Renderer* r,
        const SDL_FRect& panel,
        const IStateProvider& state,
        const PointerState&
    ) {
        gfx::drawPanelBox(r, panel);
        rowHitboxes_.clear();

        auto rows = state.evaluateTruthTable();
        if (rows.empty()) return;

        SDL_SetRenderDrawColor(r, 147, 164, 199, 255);
        SDL_RenderDebugText(r, panel.x + 12.0f, panel.y + 8.0f, "4-Bit XOR Truth Table (Click row to load)");

        float rowH = (panel.h - 32.0f) / static_cast<float>(rows.size());
        for (const auto& item : rows) {
            SDL_FRect rr{
                panel.x + 8.0f,
                panel.y + 26.0f + static_cast<float>(item.index) * rowH,
                panel.w - 16.0f,
                rowH - 2.0f
            };
            rowHitboxes_.emplace_back(rr, item.inputs);

            if (item.index % 2 == 1) {
                SDL_SetRenderDrawColor(r, 20, 30, 56, 255);
                SDL_RenderFillRect(r, &rr);
            }

            int b0 = item.inputs.size() > 0 && item.inputs[0] > 0.5 ? 1 : 0;
            int b1 = item.inputs.size() > 1 && item.inputs[1] > 0.5 ? 1 : 0;
            int b2 = item.inputs.size() > 2 && item.inputs[2] > 0.5 ? 1 : 0;
            int b3 = item.inputs.size() > 3 && item.inputs[3] > 0.5 ? 1 : 0;
            bool ok = std::fabs(item.predicted - item.target) < 0.15;

            char buf[128];
            std::snprintf(buf, sizeof(buf), "%d %d %d %d | T:%d | Pred:%.3f | Err:%.3f %s",
                b0, b1, b2, b3, static_cast<int>(item.target),
                item.predicted, item.error, ok ? "OK" : "DIFF");

            SDL_SetRenderDrawColor(r, ok ? 52 : 251, ok ? 211 : 113, ok ? 153 : 133, 255);
            SDL_RenderDebugText(r, rr.x + 8.0f, rr.y + (rr.h - 8.0f) * 0.5f, buf);
        }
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

    ActivationType TopologyMenuPanel::cycleActivation(ActivationType current) {
        switch (current) {
        case ActivationType::Linear:  return ActivationType::Sigmoid;
        case ActivationType::Sigmoid: return ActivationType::ReLU;
        case ActivationType::ReLU:    return ActivationType::Tanh;
        case ActivationType::Tanh:
        default:                      return ActivationType::Linear;
        }
    }

    void TopologyMenuPanel::ensureDraftActivationsMatch() {
        if (draftLayers_.size() < 2) return;
        std::size_t needed = draftLayers_.size() - 1;
        if (draftActivations_.size() == needed) return;

        std::vector<ActivationType> updated(needed, ActivationType::Tanh);
        updated.back() = ActivationType::Sigmoid;
        for (std::size_t i = 0; i < std::min(needed, draftActivations_.size()); ++i) {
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
            ensureDraftActivationsMatch();
        }
    }

    SDL_FRect TopologyMenuPanel::lrMinusRect(const SDL_FRect& menu) const {
        return { menu.x + menu.w - 84.0f, menu.y + 38.0f, 30.0f, 22.0f };
    }
    SDL_FRect TopologyMenuPanel::lrPlusRect(const SDL_FRect& menu) const {
        return { menu.x + menu.w - 46.0f, menu.y + 38.0f, 30.0f, 22.0f };
    }
    SDL_FRect TopologyMenuPanel::layerMinusRect(const SDL_FRect& menu) const {
        return { menu.x + menu.w - 84.0f, menu.y + 66.0f, 30.0f, 22.0f };
    }
    SDL_FRect TopologyMenuPanel::layerPlusRect(const SDL_FRect& menu) const {
        return { menu.x + menu.w - 46.0f, menu.y + 66.0f, 30.0f, 22.0f };
    }
    SDL_FRect TopologyMenuPanel::neuronMinusRect(const SDL_FRect& menu, std::size_t hiddenIdx) const {
        float y = menu.y + 124.0f + static_cast<float>(hiddenIdx) * 32.0f;
        return { menu.x + menu.w - 176.0f, y, 28.0f, 22.0f };
    }
    SDL_FRect TopologyMenuPanel::neuronPlusRect(const SDL_FRect& menu, std::size_t hiddenIdx) const {
        float y = menu.y + 124.0f + static_cast<float>(hiddenIdx) * 32.0f;
        return { menu.x + menu.w - 142.0f, y, 28.0f, 22.0f };
    }
    SDL_FRect TopologyMenuPanel::hiddenActRect(const SDL_FRect& menu, std::size_t hiddenIdx) const {
        float y = menu.y + 124.0f + static_cast<float>(hiddenIdx) * 32.0f;
        return { menu.x + menu.w - 106.0f, y, 90.0f, 22.0f };
    }
    SDL_FRect TopologyMenuPanel::outputActRect(const SDL_FRect& menu) const {
        return { menu.x + menu.w - 106.0f, menu.y + 94.0f, 90.0f, 22.0f };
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
        SDL_RenderDebugText(r, menu.x + 16.0f, menu.y + 12.0f, "Network Topology, Activations & LR");

        SDL_SetRenderDrawColor(r, 147, 164, 199, 255);
        char lrLine[64];
        std::snprintf(lrLine, sizeof(lrLine), "Learning Rate: %.2f", draftLearningRate_);
        SDL_RenderDebugText(r, menu.x + 16.0f, menu.y + 45.0f, lrLine);
        gfx::drawButton(r, lrMinusRect(menu), "-", draftLearningRate_ > kMinLr + 1e-6);
        gfx::drawButton(r, lrPlusRect(menu), "+", draftLearningRate_ < kMaxLr - 1e-6);

        std::size_t hiddenCount = (draftLayers_.size() >= 2) ? (draftLayers_.size() - 2) : 0;
        char layerLine[64];
        std::snprintf(layerLine, sizeof(layerLine), "Hidden Layers: %zu (Total: %zu)",
            hiddenCount, draftLayers_.size());
        SDL_RenderDebugText(r, menu.x + 16.0f, menu.y + 73.0f, layerLine);
        gfx::drawButton(r, layerMinusRect(menu), "-", hiddenCount > kMinHiddenLayers);
        gfx::drawButton(r, layerPlusRect(menu), "+", hiddenCount < kMaxHiddenLayers);

        SDL_RenderDebugText(r, menu.x + 16.0f, menu.y + 101.0f, "In=4 Out=1  Output Act:");
        ActivationType outAct = draftActivations_.empty() ? ActivationType::Sigmoid : draftActivations_.back();
        gfx::drawButton(r, outputActRect(menu), gfx::activationName(outAct), false);

        for (std::size_t h = 0; h < hiddenCount; ++h) {
            std::size_t neurons = draftLayers_[h + 1];
            ActivationType act = (h < draftActivations_.size()) ? draftActivations_[h] : ActivationType::Tanh;
            float y = menu.y + 124.0f + static_cast<float>(h) * 32.0f;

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

        if (gfx::containsPoint(lrMinusRect(menu), mx, my)) {
            draftLearningRate_ = std::max(kMinLr, std::round((draftLearningRate_ - kLrStep) * 100.0) / 100.0);
            return true;
        }
        if (gfx::containsPoint(lrPlusRect(menu), mx, my)) {
            draftLearningRate_ = std::min(kMaxLr, std::round((draftLearningRate_ + kLrStep) * 100.0) / 100.0);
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
                draftLayers_.insert(draftLayers_.end() - 1, 6);
                draftActivations_.insert(draftActivations_.end() - 1, ActivationType::Tanh);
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
            topologyControl.applyTopology(draftLayers_, draftActivations_, draftLearningRate_);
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
            l.bitButtons[i] = { l.rightX + static_cast<float>(i) * 66.0f, 48.0f, 58.0f, 26.0f };
        }

        float leftW = std::max(300.0f, l.rightX - 32.0f);
        float netH = std::max(220.0f, static_cast<float>(winH) * 0.56f);
        l.netPanel = { 16.0f, 84.0f, leftW, netH };
        l.lossPanel = { 16.0f, l.netPanel.y + l.netPanel.h + 12.0f, leftW,
                          std::max(110.0f, static_cast<float>(winH) - (l.netPanel.y + l.netPanel.h + 26.0f)) };
        l.tablePanel = { l.rightX, 84.0f, rightW, std::max(260.0f, static_cast<float>(winH) - 100.0f) };
        l.topologyMenu = { 24.0f, 52.0f, 430.0f, 384.0f };
        return l;
    }

    void SdlEventDispatcher::processEvents(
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
    ) const {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_EVENT_QUIT) {
                running = false;
            }
            else if (ev.type == SDL_EVENT_MOUSE_MOTION) {
                pointer.x = ev.motion.x;
                pointer.y = ev.motion.y;
            }
            else if (ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN && ev.button.button == SDL_BUTTON_LEFT) {
                handleLeftClick(
                    ev.button.x, ev.button.y, layout, tablePanel,
                    topologyMenu, errorDropdown, provider,
                    trainingControl, topologyControl, errorControl
                );
            }
        }
    }

    void SdlEventDispatcher::handleLeftClick(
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
    ) const {
        if (errorDropdown.handleClick(mx, my, layout.errorDropdown, errorControl)) return;

        if (gfx::containsPoint(layout.btnTopology, mx, my)) {
            if (!topologyMenu.isOpen()) {
                topologyMenu.syncFromSnapshot(provider.snapshot());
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

        for (int i = 0; i < 4; ++i) {
            if (gfx::containsPoint(layout.bitButtons[i], mx, my)) {
                trainingControl.toggleLiveBit(static_cast<std::size_t>(i));
                return;
            }
        }

        for (const auto& [rect, inputsVec] : tablePanel.clickableRows()) {
            if (gfx::containsPoint(rect, mx, my)) {
                trainingControl.setLiveInputs(inputsVec);
                return;
            }
        }
    }

} // namespace solid_xor_gui