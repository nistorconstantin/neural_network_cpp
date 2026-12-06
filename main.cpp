#include "sdl3_xor_gui.h"

#include <SDL3/SDL.h>

#include <cmath>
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
        "4-Bit XOR Neural Network Visualizer (SDL3 - SOLID)",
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

    XorTrainerController controller(
        { 4, 8, 4, 1 },
        { ActivationType::Tanh, ActivationType::Tanh, ActivationType::Sigmoid },
        0.5,
        15000,
        80,
        ErrorFunctionType::MSE
    );

    NetworkGraphPanel graphPanel;
    LossChartPanel lossPanel;
    TruthTablePanel tablePanel;
    TopologyMenuPanel topologyMenu;
    ErrorFunctionDropdown errorDropdown;
    SdlEventDispatcher dispatcher;

    bool running = true;
    PointerState pointer{};

    while (running) {
        int winW = 1280, winH = 760;
        SDL_GetWindowSize(window, &winW, &winH);
        UiLayout layout = computeLayout(winW, winH);

        dispatcher.processEvents(
            running, pointer, layout, tablePanel,
            topologyMenu, errorDropdown, controller,
            controller, controller, controller
        );
        controller.tick();

        SimulationSnapshot snap = controller.snapshot();
        auto rows = controller.evaluateTruthTable();
        int solvedCount = 0;
        for (const auto& row : rows) {
            if (std::fabs(row.predicted - row.target) < 0.15) {
                ++solvedCount;
            }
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
            bool active = (static_cast<std::size_t>(i) < snap.liveInputs.size()) && (snap.liveInputs[i] > 0.5);
            char bitLabel[24];
            std::snprintf(bitLabel, sizeof(bitLabel), "b%d:%d", i, active ? 1 : 0);
            gfx::drawButton(renderer, layout.bitButtons[i], bitLabel, active);
        }

        double livePred = controller.predict(snap.liveInputs);
        char predBuf[64];
        std::snprintf(predBuf, sizeof(predBuf), "Out: %.4f", livePred);
        SDL_SetRenderDrawColor(renderer, 230, 236, 248, 255);
        SDL_RenderDebugText(renderer, layout.rightX + 272.0f, 57.0f, predBuf);

        char statusBuf[220];
        std::snprintf(statusBuf, sizeof(statusBuf),
            "Epoch: %d/%d | LR: %.2f | %s: %.6f | Solved: %d/%zu",
            snap.currentEpoch, snap.targetEpochs,
            snap.learningRate, errorFunctionName(snap.errorFunction), snap.currentLoss,
            solvedCount, rows.size());
        SDL_RenderDebugText(renderer, 16.0f, 58.0f, statusBuf);

        IRenderPanel* panels[] = { &graphPanel, &lossPanel, &tablePanel };
        SDL_FRect bounds[] = { layout.netPanel, layout.lossPanel, layout.tablePanel };
        for (int i = 0; i < 3; ++i) {
            panels[i]->render(renderer, bounds[i], controller, pointer);
        }

        topologyMenu.render(renderer, layout.topologyMenu);
        errorDropdown.renderPopup(renderer, layout.errorDropdown, snap.errorFunction);

        SDL_RenderPresent(renderer);
    }

    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 0;
}