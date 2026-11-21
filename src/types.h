#ifndef TYPES_H
#define TYPES_H

#include <stddef.h>
#include <stdint.h>

typedef struct FluidContext FluidContext;
typedef void (*PressureSolver)(FluidContext* ctx, float* p, const float* div);
typedef void (*Preconditioner)(FluidContext* ctx, float* z, const float* r);

// Preconditioned Conjugate Gradient workspace
typedef struct {
    float* r;                       // Residual
    float* d;                       // Search direction
    float* q;                       // Laplacian of the search direction
    float* z;                       // Preconditioned residual
} PcgWorkspace;

// MacCormack advection workspace, used by u, v and smoke in turn
typedef struct {
    float* hat;                     // Forward semi-Lagrangian step
    float* lo;                      // Smallest source value around each departure point
    float* hi;                      // Largest source value around each departure point
} MacCormackWorkspace;

// Advection scheme of velocity and smoke
typedef enum {
    ADVECT_SEMI_LAGRANGIAN,         // One backtrace and interpolation, first order
    ADVECT_MACCORMACK               // Forward and reverse step with a limiter (Selle et al. 2008), second order where smooth
} AdvectionScheme;

// Stopping rule of a linear solve: max|r| <= max(rtol * max|b|, atol), at most max_iter iterations
typedef struct {
    float rtol;                     // Tolerance relative to the largest right-hand side term
    float atol;                     // Absolute floor, only reached when the right-hand side is ~0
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
    float delta_p;                  // Largest pressure change in the final iteration
    float initial_residual;         // True residual of the warm start, max |Lap(p) - div * cp|
    float residual;                 // True residual of the final pressure, max |Lap(p) - div * cp|
    float rhs;                      // Largest right-hand side term, max |div * cp|
    double solve_ms;                // Wall time of the solve
} SolveStats;

// Diagnostics of the last diffusion solve
typedef struct {
    SolveStatus status;             // How the solve ended
    size_t iterations;              // Red-black sweeps the solve ran
    float residual;                 // Upper bound on the final residual, max |r|
    float rhs;                      // Largest right-hand side term, max |u| and |v| before diffusion
} DiffusionStats;

// Flux through the domain boundary, per unit depth
typedef struct {
    float inflow;                   // Total flux entering the domain
    float outflow;                  // Total flux leaving the domain
    float left;                     // Net outflow through the left side
    float right;                    // Net outflow through the right side
    float bottom;                   // Net outflow through the bottom side
    float top;                      // Net outflow through the top side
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
    float* residual;                // max |r| relative to the largest right-hand side term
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
    float dt;                       // Time step in seconds
    float dx;                       // Grid size in meters
    float dens;                     // Density of the fluid
    float visc;                     // Dynamic viscosity of the fluid

    // Solver Settings
    float omega;                    // Over-relaxation factor for pressure solver
    SolveTolerance tol;             // Stopping rule of the pressure solve
    SolveTolerance diffusion_tol;   // Stopping rule of the diffusion solve
    PressureSolver pressure_solver; // Function pointer to the selected pressure solver
    Preconditioner precondition;    // Function pointer to the selected preconditioner
    AdvectionScheme advection;      // Scheme of velocity and smoke advection

    // State
    float* u;                       // Horizontal velocity
    float* v;                       // Vertical velocity
    float* p;                       // Pressure, also the warm start of the next solve
    float* smoke;                   // Smoke
    uint8_t* solid;                 // Boundary Mask
    size_t step;                    // Steps taken since the last reset
    double time;                    // Simulated time since the last reset, the sum of every dt

    // Workspace
    float* div;                     // Divergence, the right-hand side of the pressure solve
    float* u_prev;                  // Ping-pong buffer for horizontal velocity
    float* v_prev;                  // Ping-pong buffer for vertical velocity
    float* smoke_prev;              // Ping-pong buffer for smoke
    PcgWorkspace cg;                // Conjugate Gradient vectors
    MacCormackWorkspace mc;         // MacCormack advection buffers

    // Diagnostics
    SolveStats stats;               // Last pressure solve
    DiffusionStats diffusion_stats; // Last diffusion solve
    float continuity_rms;           // RMS over fluid cells of |net face flux| / U after the last step
    float continuity_max;           // Largest |net face flux| / U over fluid cells after the last step
    MassBalance mass;               // Boundary flux after the last step
    float courant_max;              // Largest cell Courant number after the last step
    float courant_mean;             // Mean cell Courant number over fluid cells after the last step
    float force_x;                  // Pressure and viscous force on the inner solids along x, per unit depth
    float force_y;                  // Pressure and viscous force on the inner solids along y, per unit depth
    float exact_error_rms;          // RMS velocity error against the scenario's exact solution, relative to its amplitude
    float exact_error_max;          // Largest velocity error against the scenario's exact solution, relative to its amplitude
    StepTiming timing;              // Stage times of the last step
    SolveHistory history;           // Pressure residuals, recorded when the caller sets a capacity
};

// Scenario Parameters
typedef struct {
    float inlet_velocity;           // Characteristic velocity for the scenario
    float length_scale;             // Characteristic length scale for the scenario
    float reynolds;                 // Reynolds number, which sets the viscosity

    float obstacle_x;               // Obstacle x in cells: cylinder centre, airfoil leading edge
    float obstacle_y;               // Obstacle y in cells: cylinder centre, airfoil leading edge
    float obstacle_radius;          // Cylinder radius in cells

    float chord_length;             // Airfoil chord in cells
    float angle_of_attack;          // Airfoil angle of attack in degrees, positive raises the nose

} ScenarioParams;

// Default setup of a scenario: grid, physics, pressure tolerance, parameters and colour ranges
typedef struct {
    size_t nx;                      // Grid width in cells, walls included
    size_t ny;                      // Grid height in cells, walls included
    float dx;                       // Cell size
    float dt;                       // Time step
    float density;                  // Fluid density
    ScenarioParams params;          // Inlet velocity, Reynolds number and geometry; the length scale is derived
    float reynolds_min;             // Lower end of the Reynolds slider
    float reynolds_max;             // Upper end of the Reynolds slider

    int arrow_spacing;              // Default arrow spacing in screen pixels
    float arrow_scale;              // Default arrow length in spacings at the top of the velocity range

    float velocity_max;             // Top of the velocity colour range, in units of the inlet velocity
    float pressure_min;             // Bottom of the pressure colour range, in units of density * U^2
    float pressure_max;             // Top of the pressure colour range, in units of density * U^2

    int reports_forces;             // The obstacle's drag and lift coefficients are shown
} ScenarioSetup;

#endif // TYPES_H