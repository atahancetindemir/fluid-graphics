#ifndef SETUP_H
#define SETUP_H

#include "types.h"
#include "scenarios.h"

// Returns the default setup of a scenario.
const ScenarioSetup* scenario_setup(ScenarioType type);

// Returns the pressure solve tolerance of a run mode.
SolveTolerance run_tolerance(RunMode mode);

#endif // SETUP_H
