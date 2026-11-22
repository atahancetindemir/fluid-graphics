#ifndef OPTIONS_HPP
#define OPTIONS_HPP

#include <cstddef>
#include <cstring>

extern "C" {
    #include "core.h"
    #include "preconditioners.h"
    #include "scenarios.h"
    #include "setup.h"
}

#ifdef _OPENMP
    #include <omp.h>
#endif

// Each choice below is driven by one table, so its command line name, its panel label, the value it
// selects and the properties that depend on it are declared together and cannot drift apart.

struct ScenarioOption {
    const char* name;
    const char* label;
    ScenarioType type;
};

struct RunModeOption {
    const char* name;
    const char* label;
    RunMode mode;
};

struct AdvectionOption {
    const char* name;
    const char* label;
    AdvectionScheme scheme;
};

struct SolverOption {
    const char* name;
    const char* label;
    PressureSolver solve;
    // Omega only enters the Gauss-Seidel style sweeps; PCG never reads it.
    bool uses_omega;
    // The preconditioner only enters PCG.
    bool uses_preconditioner;
};

struct PrecondOption {
    const char* name;
    const char* label;
    PrecondType type;
};

constexpr ScenarioOption scenario_options[] = {
    { "lid",     "Lid-Driven",    LID_DRIVEN    },
    { "karman",  "Karman Vortex", KARMAN_VORTEX },
    { "airfoil", "Airfoil",       AIRFOIL       },
    { "urban",   "Urban City",    URBAN_CITY    },
    { "taylor-green", "Taylor-Green", TAYLOR_GREEN },
};

constexpr RunModeOption run_mode_options[] = {
    { "interactive", "Interactive", RUN_INTERACTIVE },
    { "benchmark",   "Benchmark",   RUN_BENCHMARK   },
};

constexpr AdvectionOption advection_options[] = {
    { "maccormack",      "MacCormack",      ADVECT_MACCORMACK      },
    { "semi-lagrangian", "Semi-Lagrangian", ADVECT_SEMI_LAGRANGIAN },
};

constexpr SolverOption solver_options[] = {
    { "pcg",  "PCG",  solve_pressure_pcg,  false, true  },
    { "rbgs", "RBGS", solve_pressure_rbgs, true,  false },
    { "sor",  "SOR",  solve_pressure_sor,  true,  false },
};

constexpr PrecondOption precond_options[] = {
    { "identity",  "Identity",  PRECOND_IDENTITY  },
    { "jacobi",    "Jacobi",    PRECOND_JACOBI    },
    { "multigrid", "Multigrid", PRECOND_MULTIGRID },
};

// Index of the option with the given command line name, or -1 when there is none.
template <typename Option, size_t N>
int find_option(const Option (&options)[N], const char* name) {
    for (int i = 0; i < (int)N; ++i) {
        if (strcmp(options[i].name, name) == 0)
            return i;
    }
    return -1;
}

// Command line name of a scenario type.
inline const char* scenario_name(ScenarioType type) {
    for (const ScenarioOption& option : scenario_options) {
        if (option.type == type)
            return option.name;
    }
    return "unknown";
}

// What a run is made of: the scenario and indices into the option tables. The command line fills it
// at start-up and the panel edits it.
struct RunConfig {
    ScenarioType scenario_type = KARMAN_VORTEX;
    int run_mode_index = find_option(run_mode_options, "interactive");
    int advection_index = find_option(advection_options, "maccormack");
    int solver_index = find_option(solver_options, "rbgs");
    int preconditioner_index = find_option(precond_options, "identity");
    float grid_scale = 1.0f;        // Cells per side relative to the scenario's default setup
};

// Switches a run to the reference schemes of benchmark mode, MacCormack advection and RBGS.
inline void use_benchmark_schemes(RunConfig& config) {
    config.advection_index = find_option(advection_options, "maccormack");
    config.solver_index = find_option(solver_options, "rbgs");
    config.preconditioner_index = find_option(precond_options, "identity");
}

// Threads the solver runs on, 1 without OpenMP.
inline int thread_count() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// Floating-point type the solver was built with.
inline const char* precision_name() {
    return sizeof(real) == sizeof(double) ? "double" : "float";
}

#endif // OPTIONS_HPP
