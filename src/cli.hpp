#ifndef CLI_HPP
#define CLI_HPP

#include "headless.hpp"
#include "options.hpp"

// Reads the command line into the run configuration and the headless options. Reports a bad argument
// and returns false; prints the usage and exits for --help.
bool parse_arguments(int argc, char** argv, RunConfig& config, HeadlessOptions& headless);

#endif // CLI_HPP
