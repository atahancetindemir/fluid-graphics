#include "simulation.hpp"

Simulation start_simulation(const RunConfig& config) {
    Simulation sim;
    sim.setup = scenario_setup_scaled(config.scenario_type, config.grid_scale);
    const RunMode mode = run_mode_options[config.run_mode_index].mode;
    sim.ctx = fluid_create_context(sim.setup.nx, sim.setup.ny, sim.setup.dt, sim.setup.dx,
                                   sim.setup.density, 0.0f, run_tolerance(mode));
    sim.params = sim.setup.params;
    sim.scenario = load_scenario(config.scenario_type);
    restart_simulation(sim, config);
    return sim;
}

void restart_simulation(Simulation& sim, const RunConfig& config) {
    scenario_update_derived(config.scenario_type, sim.ctx, &sim.params);
    fluid_set_reynolds(sim.ctx, sim.params);
    fluid_reset_context(sim.ctx);
    fluid_setup_physics(sim.ctx, solver_options[config.solver_index].solve,
                        precond_options[config.preconditioner_index].type);
    sim.ctx->advection = advection_options[config.advection_index].scheme;
    sim.scenario.init(sim.ctx, sim.params);
}

void reload_simulation(Simulation& sim, const RunConfig& config) {
    stop_simulation(sim);
    sim = start_simulation(config);
}

void stop_simulation(Simulation& sim) {
    fluid_destroy_context(sim.ctx);
    sim.ctx = nullptr;
}
