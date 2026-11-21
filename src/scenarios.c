#include "scenarios.h"

#include <stddef.h>
#include <math.h>

#include "types.h"
#include "utilities.h"
#include "boundaries.h"

void scenario_update_derived(ScenarioType type, const FluidContext* ctx, ScenarioParams* p) {
    switch (type) {
        case KARMAN_VORTEX:
            p->length_scale = 2.0f * p->obstacle_radius * ctx->dx;
            break;

        case AIRFOIL:
            p->length_scale = p->chord_length * ctx->dx;
            break;

        case URBAN_CITY:
            p->length_scale = (float)ctx->x * 0.08f * ctx->dx;
            break;

        case TAYLOR_GREEN:
            // The box is one period, 2 pi, of the unit wavenumber
            p->length_scale = (float)(ctx->x - 2) * ctx->dx / (2.0f * PI);
            break;

        case LID_DRIVEN:
        default:
            // The cavity is the fluid cells between the wall columns
            p->length_scale = (float)(ctx->x - 2) * ctx->dx;
            break;
    }
}

Scenario load_scenario(ScenarioType type) {
    Scenario s = { 0 };

    switch (type) {
        case LID_DRIVEN:
        s.init = init_lid_driven;
        s.apply_sources = apply_sources_lid_driven;
        s.apply_boundaries = apply_boundaries_lid_driven;
        break;

        case KARMAN_VORTEX:
            s.init = init_karman_vortex;
            s.apply_sources = apply_sources_karman_vortex;
            s.apply_boundaries = apply_boundaries_karman_vortex;
            break;

        case AIRFOIL:
            s.init = init_airfoil;
            s.apply_sources = apply_sources_airfoil;
            s.apply_boundaries = apply_boundaries_airfoil;
            break;

        case URBAN_CITY:
            s.init = init_urban_city;
            s.apply_sources = apply_sources_urban_city;
            s.apply_boundaries = apply_boundaries_urban_city;
            break;

        case TAYLOR_GREEN:
            s.init = init_taylor_green;
            s.apply_sources = apply_sources_taylor_green;
            s.apply_boundaries = apply_boundaries_taylor_green;
            s.measure_error = measure_error_taylor_green;
            break;

        default:
            // Fallback to lid-driven if unknown type
            s.init = init_lid_driven;
            s.apply_sources = apply_sources_lid_driven;
            s.apply_boundaries = apply_boundaries_lid_driven;
    }

    return s;
}

// Lid-Driven Cavity Flow

void init_lid_driven(FluidContext* ctx, ScenarioParams p) {
    UNUSED(p);
    
    // Build fully enclosed solid boundaries
    bound_build_outer_walls(ctx, 1, 1, 1, 1);

    // Clear smoke inside solids
    for (size_t i = 0; i < ctx->x; i++) {
        for (size_t j = 0; j < ctx->y; j++) {
            if (ctx->solid[IX(ctx, i, j)]) {
                ctx->smoke[IX(ctx, i, j)] = 0.0f;
            }
        }
    }
}

void apply_sources_lid_driven(FluidContext* ctx, ScenarioParams p) {
    UNUSED(p);

    // Smoke line just below the lid
    for (size_t i = 3; i < ctx->x - 3; i++) {
        ctx->smoke[IX(ctx, i, ctx->y - 3)] = 1.0f;
    }
}

void apply_boundaries_lid_driven(FluidContext* ctx, ScenarioParams p) {
    // Apply standard no-slip to all walls
    bound_apply_no_slip(ctx);

    // Moving top wall: the ghost row mirrors about the lid velocity, so the lid face moves at U
    for (size_t i = 1; i < ctx->x; i++) {
        if (u_face_fluid(ctx, i, ctx->y - 2))
            ctx->u[IX_U(ctx, i, ctx->y - 1)] = 2.0f * p.inlet_velocity - ctx->u[IX_U(ctx, i, ctx->y - 2)];
    }
}

// Von Karman-Vortex Street

void init_karman_vortex(FluidContext* ctx, ScenarioParams p) {
    // Top and bottom walls, and the inlet column
    bound_build_outer_walls(ctx, 1, 1, 1, 0);

    // Build the cylinder obstacle
    for (size_t i = 0; i < ctx->x; i++) {
        for (size_t j = 0; j < ctx->y; j++) {
            if ((i - p.obstacle_x) * (i - p.obstacle_x) + (j - p.obstacle_y) * (j - p.obstacle_y) <= p.obstacle_radius * p.obstacle_radius) {
                ctx->solid[IX(ctx, i, j)] = 1;
            }
        }
    }

    // Initialize wind field (skip solids)
    init_freestream(ctx, p.inlet_velocity);
}

void apply_sources_karman_vortex(FluidContext* ctx, ScenarioParams p) {
    UNUSED(p);
    
    // Constant smoke injection behind the inlet
    for (size_t j = 1; j < ctx->y - 1; j++) {
        if (j > (ctx->y / 2 - 2) && j < (ctx->y / 2 + 2)) {
            ctx->smoke[IX(ctx, 2, j)] = 1.0f;
        }
    }
}

void apply_boundaries_karman_vortex(FluidContext* ctx, ScenarioParams p) {
    bound_apply_no_slip(ctx);
    bound_apply_inlet_left(ctx, p.inlet_velocity, 0.0f, 0, 0); // Wind only, smoke is handled in apply_sources
    bound_apply_outlet_right(ctx);
}

// NACA 0012 Airfoil

void init_airfoil(FluidContext* ctx, ScenarioParams p) {
    // Clear domain and reset smoke
    for (size_t i = 0; i < ctx->x * ctx->y; i++) {
        ctx->solid[i] = 0;
        ctx->smoke[i] = 0.0f; 
    }

    // Inlet column; the top and bottom stay open
    bound_build_outer_walls(ctx, 0, 0, 1, 0);

    // Airfoil dimensions and leading edge position
    float chord = p.chord_length * ctx->dx;
    float start_x = p.obstacle_x * ctx->dx;
    float center_y = p.obstacle_y * ctx->dx;

    // Points are rotated about the leading edge by the angle of attack
    float cos_a = cosf(p.angle_of_attack * PI / 180.0f);
    float sin_a = sinf(p.angle_of_attack * PI / 180.0f);

    // NACA 0012 Parameters, symmetric
    float m_camber = 0.00f; // Max camber (0%)
    float p_camber = 0.40f; // Max camber position, unused without camber
    float t_thick  = 0.12f; // Max thickness (12%)

    for (size_t i = 1; i < ctx->x - 1; i++) {
        for (size_t j = 1; j < ctx->y - 1; j++) {
            float wx = i * ctx->dx - start_x;
            float wy = j * ctx->dx - center_y;
            float px = cos_a * wx - sin_a * wy;
            float py = sin_a * wx + cos_a * wy;
            float x_c = px / chord;

            if (x_c >= 0.0f && x_c <= 1.0f) {
                float safe_x_c = (x_c > 0.0f) ? x_c : 0.0f;

                // Thickness distribution
                float y_t = 5.0f * t_thick * chord * (
                    0.2969f * sqrtf(safe_x_c) - 
                    0.1260f * x_c - 
                    0.3516f * x_c * x_c + 
                    0.2843f * x_c * x_c * x_c - 
                    0.1015f * x_c * x_c * x_c * x_c
                );

                // Trailing edge thickness guard to prevent MAC grid pressure singularities
                if (y_t < ctx->dx * 0.8f) {
                    y_t = ctx->dx * 0.8f;
                }

                // Camber line calculation
                float y_c = 0.0f;
                if (safe_x_c < p_camber) {
                    y_c = chord * (m_camber / (p_camber * p_camber)) * (2.0f * p_camber * safe_x_c - safe_x_c * safe_x_c);
                } else {
                    y_c = chord * (m_camber / ((1.0f - p_camber) * (1.0f - p_camber))) * ((1.0f - 2.0f * p_camber) + 2.0f * p_camber * safe_x_c - safe_x_c * safe_x_c);
                }

                // Flag interior solid cells
                if (py <= (y_c + y_t) && py >= (y_c - y_t)) {
                    ctx->solid[IX(ctx, i, j)] = 1;
                }
            }
        }
    }

    // Initialize wind field (skip solids)
    init_freestream(ctx, p.inlet_velocity);
}

void apply_sources_airfoil(FluidContext* ctx, ScenarioParams p) {
    // Five smoke streaks behind the inlet around the leading edge height, like a smoke tunnel
    size_t spacing = ctx->y / 32;
    size_t half_width = ctx->y / 256;
    for (int k = -2; k <= 2; k++) {
        size_t center = (size_t)(p.obstacle_y + (float)k * (float)spacing);
        for (size_t j = center - half_width; j <= center + half_width; j++)
            ctx->smoke[IX(ctx, 2, j)] = 1.0f;
    }
}

void apply_boundaries_airfoil(FluidContext* ctx, ScenarioParams p) {
    bound_apply_no_slip(ctx);
    bound_apply_inlet_left(ctx, p.inlet_velocity, 0.0f, 0, 0); // Wind only, smoke is handled in apply_sources
    bound_apply_outlet_right(ctx);
    bound_apply_opening_horizontal(ctx);
}

// Urban City

void init_urban_city(FluidContext* ctx, ScenarioParams p) {
    UNUSED(p);

    // Clear domain and smoke
    for (size_t i = 0; i < ctx->x * ctx->y; i++) {
        ctx->solid[i] = 0;
        ctx->smoke[i] = 0.0f;
    }

    // Inlet column and the top and bottom symmetry rows
    bound_build_outer_walls(ctx, 1, 1, 1, 0);

    // Zone 1: Frontal low-rise buildings
    BUILD_BLOCK(0.10f, 0.15f, 0.05f, 0.10f);
    BUILD_BLOCK(0.10f, 0.35f, 0.05f, 0.12f);
    BUILD_BLOCK(0.10f, 0.55f, 0.05f, 0.15f);
    BUILD_BLOCK(0.10f, 0.80f, 0.05f, 0.08f);

    // Zone 2: Commercial center (Creates massive wake region)
    BUILD_BLOCK(0.25f, 0.20f, 0.10f, 0.18f); 
    BUILD_BLOCK(0.22f, 0.50f, 0.15f, 0.25f); 

    // Zone 3: Narrow streets (Venturi corridors)
    BUILD_BLOCK(0.42f, 0.45f, 0.04f, 0.15f);
    BUILD_BLOCK(0.42f, 0.65f, 0.04f, 0.15f);
    BUILD_BLOCK(0.48f, 0.50f, 0.03f, 0.20f);

    // Zone 4: High-density residential (Staggered arrangement)
    BUILD_BLOCK(0.60f, 0.15f, 0.04f, 0.06f);
    BUILD_BLOCK(0.60f, 0.25f, 0.04f, 0.06f);
    BUILD_BLOCK(0.60f, 0.35f, 0.04f, 0.06f);
    
    BUILD_BLOCK(0.68f, 0.20f, 0.04f, 0.06f); 
    BUILD_BLOCK(0.68f, 0.30f, 0.04f, 0.06f);
    BUILD_BLOCK(0.68f, 0.40f, 0.04f, 0.06f);

    BUILD_BLOCK(0.60f, 0.70f, 0.06f, 0.08f);
    BUILD_BLOCK(0.60f, 0.82f, 0.06f, 0.08f);

    // Zone 5: Industrial facilities
    BUILD_BLOCK(0.80f, 0.25f, 0.08f, 0.04f); 
    BUILD_BLOCK(0.80f, 0.45f, 0.08f, 0.04f);
    BUILD_BLOCK(0.80f, 0.65f, 0.08f, 0.04f);

}

void apply_sources_urban_city(FluidContext* ctx, ScenarioParams p) {
    UNUSED(p);

    // Smoke streaks behind the inlet
    for (size_t j = 1; j < ctx->y - 1; j++)
        ctx->smoke[IX(ctx, 2, j)] = (j % 16 < 4) ? 1.0f : 0.0f;
}

void apply_boundaries_urban_city(FluidContext* ctx, ScenarioParams p) {
    bound_apply_no_slip(ctx);
    bound_apply_inlet_left(ctx, p.inlet_velocity, 0.0f, 0, 0); // Wind only, smoke is handled in apply_sources
    bound_apply_outlet_right(ctx);
    bound_apply_free_slip_horizontal(ctx);
}

// Taylor-Green Vortices

void init_taylor_green(FluidContext* ctx, ScenarioParams p) {
    // Free-slip walls on all four sides, at x and y = 0 and 2 pi
    bound_build_outer_walls(ctx, 1, 1, 1, 1);

    // Exact solution at t = 0
    float dx = ctx->dx;
    float speed = p.inlet_velocity;
    for (size_t i = 1; i < ctx->x; i++) {
        for (size_t j = 1; j < ctx->y - 1; j++) {
            float x = (float)(i - 1) * dx;
            float y = ((float)j - 0.5f) * dx;
            ctx->u[IX_U(ctx, i, j)] = speed * sinf(x) * cosf(y);
        }
    }
    for (size_t i = 1; i < ctx->x - 1; i++) {
        for (size_t j = 1; j < ctx->y; j++) {
            float x = ((float)i - 0.5f) * dx;
            float y = (float)(j - 1) * dx;
            ctx->v[IX_V(ctx, i, j)] = -speed * cosf(x) * sinf(y);
        }
    }
    for (size_t i = 1; i < ctx->x - 1; i++) {
        for (size_t j = 1; j < ctx->y - 1; j++) {
            float x = ((float)i - 0.5f) * dx;
            float y = ((float)j - 0.5f) * dx;
            ctx->p[IX(ctx, i, j)] = 0.25f * ctx->dens * speed * speed * (cosf(2.0f * x) + cosf(2.0f * y));

            // Smoke bands show the vortices turning
            ctx->smoke[IX(ctx, i, j)] = ((j - 1) * 16 / (ctx->y - 2)) % 2 ? 1.0f : 0.0f;
        }
    }
}

void apply_sources_taylor_green(FluidContext* ctx, ScenarioParams p) {
    UNUSED(ctx);
    UNUSED(p);
}

void apply_boundaries_taylor_green(FluidContext* ctx, ScenarioParams p) {
    UNUSED(p);

    bound_apply_no_slip(ctx);
    bound_apply_free_slip_horizontal(ctx);
    bound_apply_free_slip_vertical(ctx);
}

void measure_error_taylor_green(FluidContext* ctx, ScenarioParams p) {
    // Amplitude of the exact solution at the current time, unit wavenumber
    float dx = ctx->dx;
    float amplitude = p.inlet_velocity * expf(-2.0f * ctx->visc / ctx->dens * (float)ctx->time);
    double sum_sq = 0.0;
    size_t faces = 0;
    float max_err = 0.0f;

    // Wall faces are zero in both solutions and left out
    #pragma omp parallel for schedule(static) reduction(+:sum_sq, faces) reduction(max:max_err)
    for (size_t i = 2; i < ctx->x - 1; i++) {
        for (size_t j = 1; j < ctx->y - 1; j++) {
            float x = (float)(i - 1) * dx;
            float y = ((float)j - 0.5f) * dx;
            float err = fabsf(ctx->u[IX_U(ctx, i, j)] - amplitude * sinf(x) * cosf(y));
            sum_sq += (double)err * err;
            faces++;
            max_err = MAX(max_err, err);
        }
    }

    #pragma omp parallel for schedule(static) reduction(+:sum_sq, faces) reduction(max:max_err)
    for (size_t i = 1; i < ctx->x - 1; i++) {
        for (size_t j = 2; j < ctx->y - 1; j++) {
            float x = ((float)i - 0.5f) * dx;
            float y = (float)(j - 1) * dx;
            float err = fabsf(ctx->v[IX_V(ctx, i, j)] + amplitude * cosf(x) * sinf(y));
            sum_sq += (double)err * err;
            faces++;
            max_err = MAX(max_err, err);
        }
    }

    ctx->exact_error_rms = amplitude > 0.0f ? (float)sqrt(sum_sq / (double)faces) / amplitude : 0.0f;
    ctx->exact_error_max = amplitude > 0.0f ? max_err / amplitude : 0.0f;
}
