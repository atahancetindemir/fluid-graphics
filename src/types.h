#ifndef TYPES_H
#define TYPES_H

#include <stddef.h>
#include <stdint.h>

// Floating-point type of the fields and the solver arithmetic, double when built with FLUID_DOUBLE
#ifdef FLUID_DOUBLE
typedef double real;
#else
typedef float real;
#endif

typedef struct FluidContext FluidContext;
typedef void (*PressureSolver)(FluidContext* ctx, real* p, const real* div);
typedef void (*Preconditioner)(FluidContext* ctx, real* z, const real* r);

// Preconditioned Conjugate Gradient workspace
typedef struct {
    real* r;                       // Residual
    real* d;                       // Search direction
    real* q;                       // Laplacian of the search direction
    real* z;                       // Preconditioned residual
} PcgWorkspace;

// MacCormack advection workspace, used by u, v and smoke in turn
typedef struct {
    real* hat;                     // Forward semi-Lagrangian step
    real* lo;                      // Smallest source value around each departure point
    real* hi;                      // Largest source value around each departure point
} MacCormackWorkspace;

// Advection scheme of velocity and smoke
typedef enum {
    ADVECT_SEMI_LAGRANGIAN,         // One backtrace and interpolation, first order
    ADVECT_MACCORMACK               // Forward and reverse step with a limiter (Selle et al. 2008), second order where smooth
} AdvectionScheme;

// Stopping rule of a linear solve: max|r| <= max(rtol * max|b|, atol), at most max_iter iterations
typedef struct {
    real rtol;                     // Tolerance relative to the largest right-hand side term
    real atol;                     // Absolute floor, only reached when the right-hand side is ~0
    size_t max_iter;                // Safety cap on iterations
} SolveTolerance;

// Purpose of a run
typedef enum {
    RUN_INTERACTIVE,                // Loose tolerance, every setting editable
    RUN_BENCHMARK                   // Tight tolerance, physics locked to the scenario's preset
} RunMode;

// How a linear solve ended
typedef enum {
    SOLVE_CONVERGED,                // The true residual met the tolerance
    SOLVE_CAPPED,                   // max_iter was reached first
    SOLVE_STALLED                   // PCG broke down, or its recurrence residual drifted from the true one
} SolveStatus;

// Diagnostics of the last pressure solve
typedef struct {
    SolveStatus status;             // How the solve ended
    size_t iterations;              // Iterations the solve ran
    size_t replacements;            // PCG restarts from the true residual
    real delta_p;                  // Largest pressure change in the final iteration
    real initial_residual;         // True residual of the warm start, max |Lap(p) - div * cp|
    real residual;                 // True residual of the final pressure, max |Lap(p) - div * cp|
    real rhs;                      // Largest right-hand side term, max |div * cp|
    double solve_ms;                // Wall time of the solve
} SolveStats;

// Diagnostics of the last diffusion solve
typedef struct {
    SolveStatus status;             // How the solve ended
    size_t iterations;              // Red-black sweeps the solve ran
    real residual;                 // Upper bound on the final residual, max |r|
    real rhs;                      // Largest right-hand side term, max |u| and |v| before diffusion
} DiffusionStats;

// Flux through the domain boundary, per unit depth
typedef struct {
    real inflow;                   // Total flux entering the domain
    real outflow;                  // Total flux leaving the domain
    real left;                     // Net outflow through the left side
    real right;                    // Net outflow through the right side
    real bottom;                   // Net outflow through the bottom side
    real top;                      // Net outflow through the top side
} MassBalance;

// Wall time of each stage of the last step, with the boundary conditions applied after it
typedef struct {
    double advect_ms;               // Sources and velocity advection
    double diffuse_ms;              // Velocity diffusion
    double project_ms;              // Divergence, pressure solve and gradient subtraction
    double smoke_ms;                // Smoke advection
    double measure_ms;              // Diagnostics of the step
} StepTiming;

// Residuals the pressure solver measures during a solve, kept while the caller provides room for them
typedef struct {
    size_t* iteration;              // Iteration count at each measurement
    real* residual;                // max |r| relative to the largest right-hand side term
    size_t count;                   // Measurements recorded
    size_t capacity;                // Room in both arrays, 0 to record nothing
} SolveHistory;

// Fluid Simulation Context
struct FluidContext {

    // Domain Dimensions
    size_t x;                       // Grid width in pixels
    size_t y;                       // Grid height in pixels
    size_t num_cells;               // grid height * grid width in pixels

    // Physics Properties
    real dt;                       // Time step in seconds
    real dx;                       // Grid size in meters
    real dens;                     // Density of the fluid
    real visc;                     // Dynamic viscosity of the fluid

    // Solver Settings
    real omega;                    // Over-relaxation factor for pressure solver
    SolveTolerance tol;             // Stopping rule of the pressure solve
    SolveTolerance diffusion_tol;   // Stopping rule of the diffusion solve
    PressureSolver pressure_solver; // Function pointer to the selected pressure solver
    Preconditioner precondition;    // Function pointer to the selected preconditioner
    AdvectionScheme advection;      // Scheme of velocity and smoke advection

    // State
    real* u;                       // Horizontal velocity
    real* v;                       // Vertical velocity
    real* p;                       // Pressure, also the warm start of the next solve
    real* smoke;                   // Smoke
    uint8_t* solid;                 // Boundary Mask
    size_t step;                    // Steps taken since the last reset
    double time;                    // Simulated time since the last reset, the sum of every dt

    // Workspace
    real* div;                     // Divergence, the right-hand side of the pressure solve
    real* u_prev;                  // Ping-pong buffer for horizontal velocity
    real* v_prev;                  // Ping-pong buffer for vertical velocity
    real* smoke_prev;              // Ping-pong buffer for smoke
    PcgWorkspace cg;                // Conjugate Gradient vectors
    MacCormackWorkspace mc;         // MacCormack advection buffers

    // Diagnostics
    SolveStats stats;               // Last pressure solve
    DiffusionStats diffusion_stats; // Last diffusion solve
    real continuity_rms;           // RMS over fluid cells of |net face flux| / U after the last step
    real continuity_max;           // Largest |net face flux| / U over fluid cells after the last step
    MassBalance mass;               // Boundary flux after the last step
    real courant_max;              // Largest cell Courant number after the last step
    real courant_mean;             // Mean cell Courant number over fluid cells after the last step
    real force_x;                  // Pressure and viscous force on the inner solids along x, per unit depth
    real force_y;                  // Pressure and viscous force on the inner solids along y, per unit depth
    real exact_error_rms;          // RMS velocity error against the scenario's exact solution, relative to its amplitude
    real exact_error_max;          // Largest velocity error against the scenario's exact solution, relative to its amplitude
    StepTiming timing;              // Stage times of the last step
    SolveHistory history;           // Pressure residuals, recorded when the caller sets a capacity
};

// Scenario Parameters
typedef struct {
    real inlet_velocity;           // Characteristic velocity for the scenario
    real length_scale;             // Characteristic length scale for the scenario
    real reynolds;                 // Reynolds number, which sets the viscosity

    real obstacle_x;               // Obstacle x in cells: cylinder centre, airfoil leading edge
    real obstacle_y;               // Obstacle y in cells: cylinder centre, airfoil leading edge
    real obstacle_radius;          // Cylinder radius in cells

    real chord_length;             // Airfoil chord in cells
    real angle_of_attack;          // Airfoil angle of attack in degrees, positive raises the nose

} ScenarioParams;

// Default setup of a scenario: grid, physics, pressure tolerance, parameters and colour ranges
typedef struct {
    size_t nx;                      // Grid width in cells, walls included
    size_t ny;                      // Grid height in cells, walls included
    real dx;                       // Cell size
    real dt;                       // Time step
    real density;                  // Fluid density
    ScenarioParams params;          // Inlet velocity, Reynolds number and geometry; the length scale is derived
    real reynolds_min;             // Lower end of the Reynolds slider
    real reynolds_max;             // Upper end of the Reynolds slider

    int arrow_spacing;              // Default arrow spacing in screen pixels
    real arrow_scale;              // Default arrow length in spacings at the top of the velocity range

    real velocity_max;             // Top of the velocity colour range, in units of the inlet velocity
    real pressure_min;             // Bottom of the pressure colour range, in units of density * U^2
    real pressure_max;             // Top of the pressure colour range, in units of density * U^2

    int reports_forces;             // The obstacle's drag and lift coefficients are shown
} ScenarioSetup;

#endif // TYPES_H