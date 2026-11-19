#include "headless.hpp"

#include <chrono>
#include <cstdio>
#include <vector>

#include "simulation.hpp"

// Run choices and grid, as comment lines ahead of the CSV header
static void print_header(const RunConfig& config, const Simulation& sim, const HeadlessOptions& options) {
    printf("# scenario=%s mode=%s advection=%s solver=%s preconditioner=%s\n",
           scenario_name(config.scenario_type), run_mode_options[config.run_mode_index].name,
           advection_options[config.advection_index].name, solver_options[config.solver_index].name,
           precond_options[config.preconditioner_index].name);
    printf("# grid=%zux%zu dx=%g dt=%g re=%g threads=%d steps=%d every=%d\n",
           sim.ctx->x, sim.ctx->y, sim.ctx->dx, sim.ctx->dt, fluid_reynolds(sim.ctx, sim.params), thread_count(),
           options.steps, options.every);
    printf("step,time,step_ms,p_iterations,p_status,p_residual,p_solve_ms,diffusion_sweeps,diffusion_status,"
           "courant_max,courant_mean,continuity_max,mass_imbalance\n");
}

// One CSV row of the step that just ran
static void print_step(const FluidContext* ctx, double step_ms) {
    const SolveStats& pressure = ctx->stats;
    const DiffusionStats& diffusion = ctx->diffusion_stats;
    const MassBalance& mass = ctx->mass;
    printf("%zu,%.6f,%.4f,%zu,%s,%.6e,%.4f,%zu,%s,%.4f,%.4f,%.6e,%.6e\n",
           ctx->step, ctx->time, step_ms,
           pressure.iterations, fluid_solve_status_name(pressure.status),
           pressure.rhs > 0.0f ? pressure.residual / pressure.rhs : pressure.residual, pressure.solve_ms,
           diffusion.iterations, fluid_solve_status_name(diffusion.status),
           ctx->courant_max, ctx->courant_mean, ctx->continuity_max,
           mass.inflow > 0.0f ? (mass.inflow - mass.outflow) / mass.inflow : 0.0f);
}

// Writes the cell-centred fields as CSV, one row per cell
static bool dump_fields(const FluidContext* ctx, const char* path) {
    FILE* file = fopen(path, "w");
    if (file == nullptr) {
        fprintf(stderr, "--dump: cannot open '%s'\n", path);
        return false;
    }

    std::vector<float> u_center(ctx->num_cells);
    std::vector<float> v_center(ctx->num_cells);
    fluid_velocity_centered(ctx, u_center.data(), v_center.data());

    fprintf(file, "# grid=%zux%zu dx=%g step=%zu time=%g\ni,j,solid,u,v,p,smoke\n", ctx->x, ctx->y, ctx->dx, ctx->step, ctx->time);
    for (size_t i = 0; i < ctx->x; i++) {
        for (size_t j = 0; j < ctx->y; j++) {
            const size_t k = i * ctx->y + j;
            fprintf(file, "%zu,%zu,%d,%.7g,%.7g,%.7g,%.7g\n", i, j, ctx->solid[k], u_center[k], v_center[k], ctx->p[k], ctx->smoke[k]);
        }
    }
    fclose(file);
    return true;
}

int run_headless(const RunConfig& config, const HeadlessOptions& options) {
    Simulation sim = start_simulation(config);
    if (options.reynolds > 0.0f) {
        sim.params.reynolds = options.reynolds;
        fluid_set_reynolds(sim.ctx, sim.params);
    }
    print_header(config, sim, options);

    for (int n = 1; n <= options.steps; ++n) {
        const auto start = std::chrono::steady_clock::now();
        fluid_step(sim.ctx, sim.params, sim.scenario);
        const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;

        if (n == 1 || n % options.every == 0)
            print_step(sim.ctx, elapsed.count());
    }

    const bool dumped = options.dump.empty() || dump_fields(sim.ctx, options.dump.c_str());
    stop_simulation(sim);
    return dumped ? 0 : 1;
}
