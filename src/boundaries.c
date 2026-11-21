#include "boundaries.h"

#include <stddef.h>

#include "types.h"
#include "utilities.h"

void bound_apply_no_slip(FluidContext* ctx) {
    // Zero out velocities around all solid cells (No-Slip condition)
    for (size_t i = 0; i < ctx->x; i++) {
        for (size_t j = 0; j < ctx->y; j++) {
            if (ctx->solid[IX(ctx, i, j)]) {
                ctx->u[IX_U(ctx, i, j)] = 0.0f;
                ctx->u[IX_U(ctx, i + 1, j)] = 0.0f;
                ctx->v[IX_V(ctx, i, j)] = 0.0f;
                ctx->v[IX_V(ctx, i, j + 1)] = 0.0f;
            }
        }
    }

    // Ghosts in the outer wall rows and columns mirror the fluid side, so the wall face is at rest
    for (size_t i = 1; i < ctx->x; i++) {
        if (u_face_solid(ctx, i, 0) && u_face_fluid(ctx, i, 1))
            ctx->u[IX_U(ctx, i, 0)] = -ctx->u[IX_U(ctx, i, 1)];
        if (u_face_solid(ctx, i, ctx->y - 1) && u_face_fluid(ctx, i, ctx->y - 2))
            ctx->u[IX_U(ctx, i, ctx->y - 1)] = -ctx->u[IX_U(ctx, i, ctx->y - 2)];
    }
    for (size_t j = 1; j < ctx->y; j++) {
        if (v_face_solid(ctx, 0, j) && v_face_fluid(ctx, 1, j))
            ctx->v[IX_V(ctx, 0, j)] = -ctx->v[IX_V(ctx, 1, j)];
        if (v_face_solid(ctx, ctx->x - 1, j) && v_face_fluid(ctx, ctx->x - 2, j))
            ctx->v[IX_V(ctx, ctx->x - 1, j)] = -ctx->v[IX_V(ctx, ctx->x - 2, j)];
    }
}

void bound_apply_free_slip_horizontal(FluidContext* ctx) {
    // The wall-normal faces are already zero from the solid rows; mirror the tangential velocity.
    for (size_t i = 0; i <= ctx->x; i++) {
        ctx->u[IX_U(ctx, i, 0)] = ctx->u[IX_U(ctx, i, 1)];
        ctx->u[IX_U(ctx, i, ctx->y - 1)] = ctx->u[IX_U(ctx, i, ctx->y - 2)];
    }
}

void bound_apply_free_slip_vertical(FluidContext* ctx) {
    // The wall-normal faces are already zero from the solid columns; mirror the tangential velocity.
    for (size_t j = 0; j <= ctx->y; j++) {
        ctx->v[IX_V(ctx, 0, j)] = ctx->v[IX_V(ctx, 1, j)];
        ctx->v[IX_V(ctx, ctx->x - 1, j)] = ctx->v[IX_V(ctx, ctx->x - 2, j)];
    }
}

void bound_apply_opening_horizontal(FluidContext* ctx) {
    // Tangential velocity in the boundary rows
    for (size_t i = 0; i <= ctx->x; i++) {
        ctx->u[IX_U(ctx, i, 0)] = ctx->u[IX_U(ctx, i, 1)];
        ctx->u[IX_U(ctx, i, ctx->y - 1)] = ctx->u[IX_U(ctx, i, ctx->y - 2)];
    }

    // Outer faces of the boundary rows; the faces at j = 1 and j = y - 1 belong to the projection
    for (size_t i = 0; i < ctx->x; i++) {
        ctx->v[IX_V(ctx, i, 0)] = ctx->v[IX_V(ctx, i, 1)];
        ctx->v[IX_V(ctx, i, ctx->y)] = ctx->v[IX_V(ctx, i, ctx->y - 1)];
    }
}

void bound_apply_inlet_left(FluidContext* ctx, float velocity, float smoke_density, size_t smoke_start_j, size_t smoke_end_j) {
    for (size_t j = 1; j < ctx->y - 1; j++) {
        // Apply wind velocity; the tangential ghost is mirrored by bound_apply_no_slip
        ctx->u[IX_U(ctx, 1, j)] = velocity;
        
        // Inject smoke only within the specified band
        if (j >= smoke_start_j && j <= smoke_end_j) {
            ctx->smoke[IX(ctx, 1, j)] = smoke_density; 
        } else {
            ctx->smoke[IX(ctx, 1, j)] = 0.0f; 
        }
    }
}

void bound_apply_outlet_right(FluidContext* ctx) {
    // Zero-gradient for seamless outflow; the face at i = x - 1 belongs to the projection
    for (size_t j = 1; j < ctx->y - 1; j++) {
        ctx->u[IX_U(ctx, ctx->x, j)] = ctx->u[IX_U(ctx, ctx->x - 1, j)];
        ctx->v[IX_V(ctx, ctx->x - 1, j)] = ctx->v[IX_V(ctx, ctx->x - 2, j)];
        ctx->smoke[IX(ctx, ctx->x - 1, j)] = ctx->smoke[IX(ctx, ctx->x - 2, j)];
    }
}

void bound_build_outer_walls(FluidContext* ctx, int top, int bottom, int left, int right) {
    if (top) {
        for (size_t i = 0; i < ctx->x; i++) ctx->solid[IX(ctx, i, ctx->y - 1)] = 1;
    }
    if (bottom) {
        for (size_t i = 0; i < ctx->x; i++) ctx->solid[IX(ctx, i, 0)] = 1;
    }
    if (left) {
        for (size_t j = 0; j < ctx->y; j++) ctx->solid[IX(ctx, 0, j)] = 1;
    }
    if (right) {
        for (size_t j = 0; j < ctx->y; j++) ctx->solid[IX(ctx, ctx->x - 1, j)] = 1;
    }
}