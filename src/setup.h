#ifndef SETUP_H
#define SETUP_H

#include "types.h"
#include "scenarios.h"

// Returns the default setup of a scenario.
const ScenarioSetup* scenario_setup(ScenarioType type);

// Returns the default setup refined by scale: the same physics on scale times more cells per side, with the cell
// size, the time step and the geometry in cells scaled to match. Whole cell counts need scale * (n - 2) to be whole.
ScenarioSetup scenario_setup_scaled(ScenarioType type, float scale);

// Returns the pressure solve tolerance of a run mode.
SolveTolerance run_tolerance(RunMode mode);

#endif // SETUP_H
