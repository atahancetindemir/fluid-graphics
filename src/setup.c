#include "setup.h"

#include <tgmath.h>

#include "utilities.h"

// Every scenario is dimensionless: U = 1 and a reference length of 1.
// Colour ranges come from a developed run: the peak speed, and the 0.5-99.5% band of the fluid pressure.
// Arrow defaults keep a typical arrow between half and most of one spacing long.
static const ScenarioSetup setups[] = {
    // Ghia, Ghia & Shin (1982) cavity: L = 1 on 128 fluid cells
    [LID_DRIVEN] = {
        .nx = 130, .ny = 130, .dx = 1.0f / 128.0f, .dt = 0.004f,
        .density = 1.0f,
        .params = { .inlet_velocity = 1.0f, .reynolds = 1000.0f },
        .reynolds_min = 100.0f, .reynolds_max = 3200.0f,
        .arrow_spacing = 32, .arrow_scale = 1.2f,
        .velocity_max = 1.0f, .pressure_min = -0.1f, .pressure_max = 0.2f,
    },
    // Cylinder D = 1 on 20 cells, 10D from the inlet; a cell-corner centre leaves no one-cell spikes on its edge
    [KARMAN_VORTEX] = {
        .nx = 512, .ny = 256, .dx = 0.05f, .dt = 0.025f,
        .density = 1.0f,
        .params = { .inlet_velocity = 1.0f, .reynolds = 100.0f,
                    .obstacle_x = 200.5f, .obstacle_y = 128.5f, .obstacle_radius = 10.0f },
        .reynolds_min = 20.0f, .reynolds_max = 200.0f,
        .arrow_spacing = 24, .arrow_scale = 1.0f,
        .velocity_max = 1.4f, .pressure_min = -0.3f, .pressure_max = 0.35f,
        .reports_forces = 1,
    },
    // NACA 0012 at 6 degrees, chord c = 1 on 160 cells, leading edge 0.8c from the inlet
    [AIRFOIL] = {
        .nx = 512, .ny = 512, .dx = 1.0f / 160.0f, .dt = 0.00312f,
        .density = 1.0f,
        .params = { .inlet_velocity = 1.0f, .reynolds = 1000.0f, .obstacle_x = 128.0f, .obstacle_y = 256.0f,
                    .chord_length = 160.0f, .angle_of_attack = 6.0f },
        .reynolds_min = 100.0f, .reynolds_max = 2000.0f,
        .arrow_spacing = 24, .arrow_scale = 1.0f,
        .velocity_max = 1.2f, .pressure_min = -0.17f, .pressure_max = 0.13f,
        .reports_forces = 1,
    },
    // Block width b ~ 1 on ~20 cells
    [URBAN_CITY] = {
        .nx = 256, .ny = 256, .dx = 0.05f, .dt = 0.02f,
        .density = 1.0f,
        .params = { .inlet_velocity = 1.0f, .reynolds = 1000.0f },
        .reynolds_min = 100.0f, .reynolds_max = 5000.0f,
        .arrow_spacing = 24, .arrow_scale = 1.4f,
        .velocity_max = 5.6f, .pressure_min = -3.0f, .pressure_max = 11.6f,
    },
    // Box of side 2 pi on 128 cells, four vortices at unit wavenumber, amplitude U = 1
    [TAYLOR_GREEN] = {
        .nx = 130, .ny = 130, .dx = 2.0f * PI / 128.0f, .dt = 0.02f,
        .density = 1.0f,
        .params = { .inlet_velocity = 1.0f, .reynolds = 100.0f },
        .reynolds_min = 10.0f, .reynolds_max = 1000.0f,
        .arrow_spacing = 32, .arrow_scale = 1.0f,
        .velocity_max = 1.0f, .pressure_min = -0.5f, .pressure_max = 0.5f,
    },
};

const ScenarioSetup* scenario_setup(ScenarioType type) {
    return &setups[type];
}

ScenarioSetup scenario_setup_scaled(ScenarioType type, real scale) {
    ScenarioSetup setup = setups[type];
    setup.nx = (size_t)lround((real)(setup.nx - 2) * scale) + 2;
    setup.ny = (size_t)lround((real)(setup.ny - 2) * scale) + 2;
    setup.dx /= scale;
    setup.dt /= scale;
    setup.params.obstacle_x *= scale;
    setup.params.obstacle_y *= scale;
    setup.params.obstacle_radius *= scale;
    setup.params.chord_length *= scale;
    return setup;
}

static const SolveTolerance tolerances[] = {
    [RUN_INTERACTIVE] = { 1e-4f, 1e-9f, 20000 },
    [RUN_BENCHMARK] = { 1e-5f, 1e-9f, 50000 },
};

SolveTolerance run_tolerance(RunMode mode) {
    return tolerances[mode];
}
