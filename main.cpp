#include "sdl3_xor_gui.h"

#include <SDL3/SDL.h>

#include <cstdio>

int main(int argc, char* argv[]) {
    (void)argc;
    (void)argv;

    using namespace solid_xor_gui;

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        SDL_Log("SDL_Init failed: %s", SDL_GetError());
        return 1;
    }

    SDL_Window* window = SDL_CreateWindow(
        "Controlled Linear System Neural Visualizer (SDL3 - SOLID)",
        1280, 760, SDL_WINDOW_RESIZABLE
    );
    if (!window) {
        SDL_Log("SDL_CreateWindow failed: %s", SDL_GetError());
        SDL_Quit();
        return 1;
    }

    SDL_Renderer* renderer = SDL_CreateRenderer(window, nullptr);
    if (!renderer) {
        SDL_Log("SDL_CreateRenderer failed: %s", SDL_GetError());
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }
    SDL_SetRenderDrawBlendMode(renderer, SDL_BLENDMODE_BLEND);

    ControlledDynamicsController controller(
        { 6, 16, 16, 4 },
        { ActivationType::Linear, ActivationType::Linear, ActivationType::Linear },
        0.015,
        15000,
        60,
        SystemRegimeType::Damped,
        ErrorFunctionType::MSE,
        ControlScheduleType::SineWave
    );

    NetworkGraphPanel graphPanel;
    LossChartPanel lossPanel;
    TrajectoryPlotPanel trajPlotPanel;
    TrajectoryPanel trajPanel;
    TopologyMenuPanel topologyMenu;
    ScheduleMenuPanel scheduleMenu;
    ErrorFunctionDropdown errorDropdown;
    SdlEventDispatcher dispatcher;

    bool running = true;
    PointerState pointer{};

    while (running) {
        pointer.leftPressedThisFrame = false;
        pointer.leftReleasedThisFrame = false;

        int winW = 1280, winH = 760;
        SDL_GetWindowSize(window, &winW, &winH);
        UiLayout layout = computeLayout(winW, winH);

        dispatcher.processEvents(
            running, pointer, layout, graphPanel, lossPanel, trajPlotPanel, trajPanel,
            topologyMenu, scheduleMenu, errorDropdown, controller,
            controller, controller, controller, controller
        );
        controller.tick();

        // Single snapshot per frame includes the cached closed-loop rollout.
        SimulationSnapshot snap = controller.snapshot();
        int closeSteps = 0;
        for (const auto& step : snap.liveRollout) {
            if (step.error < 0.05) ++closeSteps;
        }

        SDL_SetRenderDrawColor(renderer, 18, 26, 48, 255);
        SDL_RenderClear(renderer);

        gfx::drawButton(renderer, layout.btnTrain, snap.autoTrain ? "Pause" : "Auto-Train", snap.autoTrain);
        gfx::drawButton(renderer, layout.btnStep100, "+100 Ep", false);
        gfx::drawButton(renderer, layout.btnStep4000, "+4000 Ep", false);
        gfx::drawButton(renderer, layout.btnReset, "Reset", false);
        gfx::drawButton(renderer, layout.btnTopology, "Topology Menu", topologyMenu.isOpen());
        errorDropdown.renderHeader(renderer, layout.errorDropdown, snap.errorFunction);

        for (int i = 0; i < 4; ++i) {
            double val = (static_cast<std::size_t>(i) < snap.liveState.size()) ? snap.liveState[i] : 0.0;
            gfx::drawButton(renderer, layout.stateAdjustButtons[i * 2], "-", false);
            gfx::drawButton(renderer, layout.stateAdjustButtons[i * 2 + 1], "+", false);

            char valBuf[32];
            std::snprintf(valBuf, sizeof(valBuf), "x%d:%+.2f", i, val);
            SDL_SetRenderDrawColor(renderer, 230, 236, 248, 255);
            SDL_RenderDebugText(renderer, layout.rightX + static_cast<float>(i) * 105.0f + 25.0f, 57.0f, valBuf);
        }

        for (int k = 0; k < 2; ++k) {
            double baseVal = (static_cast<std::size_t>(k) < snap.liveBaseControl.size()) ? snap.liveBaseControl[k] : 0.0;
            gfx::drawButton(renderer, layout.controlAdjustButtons[k * 2], "-", false);
            gfx::drawButton(renderer, layout.controlAdjustButtons[k * 2 + 1], "+", false);

            char uBuf[32];
            std::snprintf(uBuf, sizeof(uBuf), "u%d:%+.2f", k, baseVal);
            SDL_SetRenderDrawColor(renderer, 147, 164, 199, 255);
            SDL_RenderDebugText(renderer, layout.rightX + static_cast<float>(k) * 106.0f + 22.0f, 80.0f, uBuf);
        }

        char schedBtnLabel[48];
        std::snprintf(schedBtnLabel, sizeof(schedBtnLabel), "Sched:%s", controlScheduleName(snap.scheduleType));
        gfx::drawButton(renderer, layout.btnSchedule, schedBtnLabel, snap.scheduleType != ControlScheduleType::Constant);
        gfx::drawButton(renderer, layout.btnScheduleMenu, "u_t Params", scheduleMenu.isOpen());
        gfx::drawButton(renderer, layout.rolloutAdjustButtons[0], "-", snap.rolloutSteps > ControlledDynamicsController::kMinRolloutSteps);
        gfx::drawButton(renderer, layout.rolloutAdjustButtons[1], "+", snap.rolloutSteps < ControlledDynamicsController::kMaxRolloutSteps);

        char statusBuf[256];
        std::snprintf(statusBuf, sizeof(statusBuf),
            "Epoch: %d/%d | %s (%s A=%.2f f=%.2f t0=%zu) | LR: %.3f | %s: %.6f | OK: %d/%zu",
            snap.currentEpoch, snap.targetEpochs,
            systemRegimeName(snap.regime), controlScheduleName(snap.scheduleType),
            snap.scheduleParams.sineAmp, snap.scheduleParams.sineFreq,
            snap.scheduleParams.impulseStartStep,
            snap.learningRate, errorFunctionName(snap.errorFunction), snap.currentLoss,
            closeSteps, snap.liveRollout.size());
        SDL_SetRenderDrawColor(renderer, 230, 236, 248, 255);
        SDL_RenderDebugText(renderer, 16.0f, 58.0f, statusBuf);

        auto nextPred = controller.predictNextState(snap.liveState, snap.liveScheduledControl);
        char liveBuf[160];
        std::snprintf(liveBuf, sizeof(liveBuf), "N=%zu (t=0..%zu) | Pred[0]:%+.3f",
            snap.rolloutSteps,
            snap.rolloutSteps > 0 ? snap.rolloutSteps - 1 : 0,
            nextPred.size() > 0 ? nextPred[0] : 0.0);
        SDL_RenderDebugText(renderer, layout.rightX, 102.0f, liveBuf);

        IRenderPanel* panels[] = { &graphPanel, &lossPanel, &trajPlotPanel, &trajPanel };
        SDL_FRect bounds[] = { layout.netPanel, layout.lossPanel, layout.trajPlotPanel, layout.trajPanel };
        for (int i = 0; i < 4; ++i) {
            panels[i]->render(renderer, bounds[i], controller, pointer);
        }

        topologyMenu.render(renderer, layout.topologyMenu);
        scheduleMenu.render(renderer, layout.scheduleMenu);
        errorDropdown.renderPopup(renderer, layout.errorDropdown, snap.errorFunction);

        SDL_RenderPresent(renderer);
        SDL_Delay(16);
    }

    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 0;
}