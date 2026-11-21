#ifndef HEADLESS_HPP
#define HEADLESS_HPP

#include <string>

#include "options.hpp"

// What a run without a window measures and writes
struct HeadlessOptions {
    bool enabled = false;
    int steps = 1000;
    int every = 1;              // Writes the first step and every this many steps
    float reynolds = 0.0f;      // Replaces the preset's Reynolds number when positive, interactive mode only
    float omega = 0.0f;         // Fixes the over-relaxation factor when positive, instead of the optimum
    std::string dump;           // File for the cell-centred fields after the last step, none when empty
    std::string history;        // File for the residuals of the first pressure solve, none when empty
};

// Runs the configured scenario without a window: one CSV row per step on stdout, then the fields when a dump file is
// set. Returns the exit status.
int run_headless(const RunConfig& config, const HeadlessOptions& options);

#endif // HEADLESS_HPP
