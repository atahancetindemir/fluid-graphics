#include "cli.hpp"
#include "headless.hpp"
#include "renderer.hpp"
#include "simulation.hpp"
#include "viewer.hpp"

int main(int argc, char** argv) {
    RunConfig config;
    HeadlessOptions headless;
    if (!parse_arguments(argc, argv, config, headless))
        return 1;
    if (headless.enabled)
        return run_headless(config, headless);

    Renderer renderer(window_title);
    Viewer viewer(renderer, config);
    Simulation sim = start_simulation(viewer.config());
    viewer.attach(sim);

    while (!renderer.should_close()) {
        for (int s = 0; s < viewer.substeps_per_frame(); ++s)
            fluid_step(sim.ctx, sim.params, sim.scenario);

        const ViewerRequest request = viewer.frame(sim);
        if (request == ViewerRequest::RELOAD)
            reload_simulation(sim, viewer.config());
        else if (request == ViewerRequest::RESTART)
            restart_simulation(sim, viewer.config());
        if (request != ViewerRequest::NONE)
            viewer.attach(sim);
    }

    stop_simulation(sim);
    return 0;
}
