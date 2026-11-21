#ifndef CORE_H
#define CORE_H

#include <stddef.h>

#include "types.h"
#include "preconditioners.h"
#include "scenarios.h"

// Compute the maximum absolute residual across the entire grid for convergence check.
float calculate_max_residual(const FluidContext* ctx, const float* p, const float* div);

// Largest right-hand side term of the pressure Poisson equation, max |div * cp|.
float calculate_max_rhs(const FluidContext* ctx, const float* div);

// Residual level at which a pressure solve counts as converged, max(rtol * rhs, atol).
float calculate_residual_target(const FluidContext* ctx, float rhs);

// Largest velocity component over every face, max |u| and |v|.
float calculate_max_velocity(const FluidContext* ctx, const float* u, const float* v);

// Updates the red (parity 0) or black (parity 1) faces of the implicit velocity diffusion and returns the largest change.
float diffuse_velocity_pass(const FluidContext* ctx, float* u, float* v, const float* u_src, const float* v_src, float a, size_t parity);

// Solves the implicit (backward Euler) velocity diffusion using Red-Black Gauss-Seidel.
void diffuse_velocity_implicit(FluidContext* ctx, float* u_dest, float* v_dest, const float* u_src, const float* v_src, float a);

// Computes the diffusion number and diffuses the velocity field implicitly.
void diffuse_velocity(FluidContext* ctx, float* u_dest, float* v_dest, const float* u_src, const float* v_src);

// Explicit diffusion of scalar field.
void diffuse_scalar_explicit(FluidContext* ctx, float* dest, const float* src, float a);

// Implicit diffusion of scalar field.
void diffuse_scalar_implicit(FluidContext* ctx, float* dest, const float* src, float a);

// Compute the diffusion coefficient and choose explicit or implicit scalar diffusion.
void diffuse_scalar(FluidContext* ctx, float* dest, const float* src);

// Advect the scalar field with given velocities using semi-Lagrangian advection.
void advect_scalar(FluidContext* ctx, float* dest, const float* src, float* u, float* v);

// Advects the scalar field with the MacCormack scheme and its limiter (Selle et al. 2008).
void advect_scalar_maccormack(FluidContext* ctx, float* dest, const float* src, float* u, float* v);

// Advects the velocity field with self-advection using semi-Lagrangian advection.
void advect_velocity(FluidContext* ctx, float* u_dest, float* v_dest, const float* u_src, const float* v_src);

// Advects the velocity field with self-advection using the MacCormack scheme and its limiter (Selle et al. 2008).
void advect_velocity_maccormack(FluidContext* ctx, float* u_dest, float* v_dest, const float* u_src, const float* v_src);

// Computes the divergence of the velocity field.
void compute_divergence(FluidContext* ctx, float* u, float* v);

// Subtracts the pressure gradient from the velocity field to enforce incompressibility.
void subtract_gradient(FluidContext* ctx, float* u, float* v, float* p);

// Measures the mass the last step left unbalanced in each fluid cell, |net face flux| / U,
// into ctx->continuity_rms and ctx->continuity_max.
void measure_continuity(FluidContext* ctx, ScenarioParams p);

// Measures the inflow, outflow and net outflow per side of the domain into ctx->mass.
void measure_mass_balance(FluidContext* ctx);

// Measures the cell Courant number, 0.5 * dt / dx * sum of |face velocity|, into ctx->courant_max and ctx->courant_mean.
void measure_courant(FluidContext* ctx);

// Measures the pressure and viscous force of the fluid on the inner solids into ctx->force_x and ctx->force_y.
void measure_forces(FluidContext* ctx);

// Appends a residual of the running pressure solve to ctx->history while it has room.
void record_residual(FluidContext* ctx, size_t iteration, float residual, float rhs);

// Stores the outcome of the pressure solve that just finished in ctx->stats and prints it in debug builds.
void record_solve_stats(FluidContext* ctx, const char* tag, SolveStats stats, double start_time);

// Solves the pressure Poisson equation using Red-Black Gauss-Seidel.
void solve_pressure_rbgs(FluidContext* ctx, float* p, const float* div);

// Solves the pressure Poisson equation using successive over-relaxation.
void solve_pressure_sor(FluidContext* ctx, float* p, const float* div);

// Solves the pressure Poisson equation using Preconditioned Conjugate Gradient method.
void solve_pressure_pcg(FluidContext* ctx, float* p, const float* div);

// Restarts PCG from the true residual of p and returns max |r|.
float pcg_reset(FluidContext* ctx, const float* p, const float* div, float* delta);

// Computes the cell-centered velocity magnitude for every cell into dest (num_cells floats).
void fluid_velocity_magnitude(const FluidContext* ctx, float* dest);

// Interpolates the staggered velocity field onto cell centers, writing num_cells
// floats into each of u_center and v_center.
void fluid_velocity_centered(const FluidContext* ctx, float* u_center, float* v_center);

// Start the simulation by creating a context with given parameters.
FluidContext* fluid_create_context(size_t res_x, size_t res_y, float dt, float dx, float dens, float visc, SolveTolerance tol);

// Zeroes every simulation field while keeping the allocation and the physics settings intact.
void fluid_reset_context(FluidContext* ctx);

// Returns the theoretically optimal over-relaxation factor for the grid, clamped to [1.0, 1.99].
float fluid_optimal_omega(const FluidContext* ctx);

// Returns a lower-case name for a solve status, for display.
const char* fluid_solve_status_name(SolveStatus status);

// Returns the Reynolds number from the current viscosity, density and scenario parameters.
float fluid_reynolds(const FluidContext* ctx, ScenarioParams p);

// Sets the viscosity from the scenario's Reynolds number.
void fluid_set_reynolds(FluidContext* ctx, ScenarioParams p);

// Points the context at the preconditioner implementation matching the given type.
void fluid_set_preconditioner(FluidContext* ctx, PrecondType precondition);

/**
 * @brief Configures the solver side of the context: the pressure solver, the preconditioner and the optimal over-relaxation factor.
 * @param ctx Pointer to the fluid context to configure.
 * @param pressure_solver Function pointer to the pressure solver to use (e.g., solve_pressure_pcg, solve_pressure_rbgs, solve_pressure_sor).
 * @param precondition Preconditioner type to use for the Conjugate Gradient solver (
 * e.g., PRECOND_IDENTITY, PRECOND_JACOBI, PRECOND_MULTIGRID).
 */
void fluid_setup_physics(FluidContext* ctx, PressureSolver pressure_solver, PrecondType precondition);

// Clean up the context and free memory.
void fluid_destroy_context(FluidContext* ctx);

// Executes a single step of the fluid simulation.
void fluid_step(FluidContext* ctx, ScenarioParams p, Scenario s);

#endif // CORE_H