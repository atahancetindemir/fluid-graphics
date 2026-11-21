#include "cli.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

// Lists the command line names of an option table, separated by '|'
template <typename Option, size_t N>
static void print_names(const Option (&options)[N]) {
    for (size_t i = 0; i < N; ++i)
        fprintf(stderr, "%s%s", i ? "|" : "", options[i].name);
}

static void print_usage(const char* program) {
    fprintf(stderr, "Usage: %s [options]\n\nRun choices, for the window and the headless mode:\n", program);
    fprintf(stderr, "  --scenario ");
    print_names(scenario_options);
    fprintf(stderr, "\n  --mode ");
    print_names(run_mode_options);
    fprintf(stderr, "        tolerance profile; in the window, benchmark also locks the schemes\n  --advection ");
    print_names(advection_options);
    fprintf(stderr, "\n  --solver ");
    print_names(solver_options);
    fprintf(stderr, "\n  --preconditioner ");
    print_names(precond_options);
    fprintf(stderr, "   PCG only\n"
                    "  --scale K          K times more cells per side for the same physics (default 1)\n\n"
                    "Without a window, one CSV row per step on stdout:\n"
                    "  --headless\n"
                    "  --steps N          steps to run (default 1000)\n"
                    "  --every N          write the first step and every N-th step (default 1)\n"
                    "  --re VALUE         Reynolds number, interactive mode only\n"
                    "  --omega VALUE      fixed over-relaxation factor, 1 for plain Gauss-Seidel\n"
                    "  --dump FILE        cell-centred u, v, p and smoke after the last step\n"
                    "  --history FILE     residuals of the first pressure solve\n\n"
                    "OMP_NUM_THREADS sets the thread count.\n");
}

// Looks up a command line name in an option table; reports it and returns false when it is not there
template <typename Option, size_t N>
static bool read_option(const Option (&options)[N], const char* flag, const char* value, int& index) {
    const int found = find_option(options, value);
    if (found < 0) {
        fprintf(stderr, "%s: unknown value '%s'\n", flag, value);
        return false;
    }
    index = found;
    return true;
}

// Reads a positive number; reports it and returns false otherwise
static bool read_positive(const char* flag, const char* value, float& number) {
    number = (float)atof(value);
    if (number > 0.0f)
        return true;
    fprintf(stderr, "%s: expected a positive number, got '%s'\n", flag, value);
    return false;
}

// Reads a positive whole number; reports it and returns false otherwise
static bool read_count(const char* flag, const char* value, int& count) {
    count = atoi(value);
    if (count > 0)
        return true;
    fprintf(stderr, "%s: expected a positive whole number, got '%s'\n", flag, value);
    return false;
}

bool parse_arguments(int argc, char** argv, RunConfig& config, HeadlessOptions& headless) {
    bool headless_flag_used = false;

    for (int k = 1; k < argc; ++k) {
        const char* flag = argv[k];
        if (strcmp(flag, "--help") == 0) {
            print_usage(argv[0]);
            exit(0);
        }
        if (strcmp(flag, "--headless") == 0) {
            headless.enabled = true;
            continue;
        }
        if (k + 1 >= argc) {
            fprintf(stderr, "%s: missing value\nRun %s --help for the options.\n", flag, argv[0]);
            return false;
        }
        const char* value = argv[++k];

        bool ok = true;
        if (strcmp(flag, "--scenario") == 0) {
            int index = 0;
            ok = read_option(scenario_options, flag, value, index);
            config.scenario_type = scenario_options[index].type;
        } else if (strcmp(flag, "--mode") == 0) {
            ok = read_option(run_mode_options, flag, value, config.run_mode_index);
        } else if (strcmp(flag, "--advection") == 0) {
            ok = read_option(advection_options, flag, value, config.advection_index);
        } else if (strcmp(flag, "--solver") == 0) {
            ok = read_option(solver_options, flag, value, config.solver_index);
        } else if (strcmp(flag, "--preconditioner") == 0) {
            ok = read_option(precond_options, flag, value, config.preconditioner_index);
        } else if (strcmp(flag, "--steps") == 0) {
            ok = read_count(flag, value, headless.steps);
            headless_flag_used = true;
        } else if (strcmp(flag, "--every") == 0) {
            ok = read_count(flag, value, headless.every);
            headless_flag_used = true;
        } else if (strcmp(flag, "--scale") == 0) {
            ok = read_positive(flag, value, config.grid_scale);
        } else if (strcmp(flag, "--re") == 0) {
            ok = read_positive(flag, value, headless.reynolds);
            headless_flag_used = true;
        } else if (strcmp(flag, "--omega") == 0) {
            ok = read_positive(flag, value, headless.omega);
            headless_flag_used = true;
        } else if (strcmp(flag, "--dump") == 0) {
            headless.dump = value;
            headless_flag_used = true;
        } else if (strcmp(flag, "--history") == 0) {
            headless.history = value;
            headless_flag_used = true;
        } else {
            fprintf(stderr, "%s: unknown option\n", flag);
            ok = false;
        }

        if (!ok) {
            fprintf(stderr, "Run %s --help for the options.\n", argv[0]);
            return false;
        }
    }

    if (headless_flag_used && !headless.enabled) {
        fprintf(stderr, "--steps, --every, --re, --omega, --dump and --history need --headless\n");
        return false;
    }
    if (headless.reynolds > 0.0f && run_mode_options[config.run_mode_index].mode == RUN_BENCHMARK) {
        fprintf(stderr, "--re: benchmark mode keeps the scenario's preset physics\n");
        return false;
    }
    return true;
}
