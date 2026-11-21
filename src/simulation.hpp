#ifndef SIMULATION_HPP
#define SIMULATION_HPP

#include "options.hpp"

// A running simulation: the solver context, the scenario's setup at the run's grid scale, and the
// parameters and functions the scenario runs with.
struct Simulation {
    FluidContext* ctx = nullptr;
    ScenarioSetup setup{};
    ScenarioParams params{};
    Scenario scenario{};
};

// Builds the context for the scenario's setup at the run's grid scale and the mode's tolerance, and starts it from t = 0.
Simulation start_simulation(const RunConfig& config);

// Clears the fields and starts the scenario over from t = 0 with the current parameters and the run's solver choices.
void restart_simulation(Simulation& sim, const RunConfig& config);

// Replaces the simulation with a new one built from the scenario's default setup.
void reload_simulation(Simulation& sim, const RunConfig& config);

// Frees the solver context.
void stop_simulation(Simulation& sim);

#endif // SIMULATION_HPP
