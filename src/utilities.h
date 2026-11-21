#ifndef UTILITIES_H
#define UTILITIES_H

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <stdint.h>
#include <time.h>
#include <string.h>
#include <errno.h>

#define UNUSED(x) (void)(x)

#ifndef INLINE
    #if defined(__GNUC__) || defined(__clang__)
        // GCC & Clang
        #define INLINE static inline __attribute__((always_inline))
    #elif defined(_MSC_VER)
        // MSVC
        #define INLINE __forceinline
    #else
        // Fallback to C99
        #define INLINE static inline
    #endif
#endif

#ifdef _OPENMP
    #include <omp.h>
    #define GET_TIME_SEC() (omp_get_wtime())
#else
    #include <time.h>
    #define GET_TIME_SEC() ((double)clock() / CLOCKS_PER_SEC)
#endif // _OPENMP

#if defined(__SSE__) || defined(_M_X64)
    #include <pmmintrin.h>
#endif

#define PI 3.14159265358979323846f

// Gauss-Seidel sweeps for implicit scalar diffusion.
#define DIFFUSE_ITER 20

// Stopping rule of the velocity diffusion solve
#define DIFFUSE_RTOL 1e-5f
#define DIFFUSE_ATOL 1e-9f
#define DIFFUSE_MAX_ITER 100

// RBGS and SOR measure the true residual every this many iterations.
#define RESIDUAL_CHECK_INTERVAL 10

// Max PCG restarts per solve
#define PCG_MAX_REPLACEMENTS 3

// Partial sums in dot(), divisible by 1-6, 8, 10 and 12 threads
#define DOT_BLOCKS 240

#define IX(ctx, i, j) ((size_t)(i) * (ctx)->y + (size_t)(j))
#define IX_U(ctx, i, j) ((size_t)(i) * (ctx)->y + (size_t)(j))
#define IX_V(ctx, i, j) ((size_t)(i) * ((ctx)->y + 1) + (size_t)(j))

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))

#define SWAP_PTR(x0, x) do { float* tmp = x0; x0 = x; x = tmp; } while(0)

#define BUILD_BLOCK(start_x_pct, start_y_pct, w_pct, h_pct) \
    do { \
        size_t sx = (size_t)(ctx->x * (start_x_pct)); \
        size_t sy = (size_t)(ctx->y * (start_y_pct)); \
        size_t bw = (size_t)(ctx->x * (w_pct)); \
        size_t bh = (size_t)(ctx->y * (h_pct)); \
        for (size_t i = sx; i < sx + bw; i++) { \
            for (size_t j = sy; j < sy + bh; j++) { \
                if (i < ctx->x && j < ctx->y) { \
                    ctx->solid[IX(ctx, i, j)] = 1; \
                } \
            } \
        } \
    } while(0)

// True when both cells beside the u face (i, j) are solid.
static inline int u_face_solid(const FluidContext* ctx, size_t i, size_t j) {
    return ctx->solid[IX(ctx, i - 1, j)] && ctx->solid[IX(ctx, i, j)];
}

// True when both cells beside the u face (i, j) are fluid.
static inline int u_face_fluid(const FluidContext* ctx, size_t i, size_t j) {
    return !ctx->solid[IX(ctx, i - 1, j)] && !ctx->solid[IX(ctx, i, j)];
}

// Sets every inner u face with fluid on both sides to the freestream speed.
static inline void init_freestream(FluidContext* ctx, float speed) {
    for (size_t i = 1; i < ctx->x; i++)
        for (size_t j = 0; j < ctx->y; j++)
            if (u_face_fluid(ctx, i, j))
                ctx->u[IX_U(ctx, i, j)] = speed;
}

// True when both cells beside the v face (i, j) are solid.
static inline int v_face_solid(const FluidContext* ctx, size_t i, size_t j) {
    return ctx->solid[IX(ctx, i, j - 1)] && ctx->solid[IX(ctx, i, j)];
}

// True when both cells beside the v face (i, j) are fluid.
static inline int v_face_fluid(const FluidContext* ctx, size_t i, size_t j) {
    return !ctx->solid[IX(ctx, i, j - 1)] && !ctx->solid[IX(ctx, i, j)];
}

// Fetch neighbors with Neumann BC handling for cell-centered scalar fields.
static inline float apply_scalar_laplacian(const FluidContext* ctx, const float* src, size_t i, size_t j) {
    float center = src[IX(ctx, i, j)];
    float left = ctx->solid[IX(ctx, i - 1, j)] ? center : src[IX(ctx, i - 1, j)];
    float right = ctx->solid[IX(ctx, i + 1, j)] ? center : src[IX(ctx, i + 1, j)];
    float bottom = ctx->solid[IX(ctx, i, j - 1)] ? center : src[IX(ctx, i, j - 1)];
    float top = ctx->solid[IX(ctx, i, j + 1)] ? center : src[IX(ctx, i, j + 1)];
    return left + right + bottom + top - 4.0f * center;
}

// 5-point Laplacian for u-field (no Neumann BC, Dirichlet at solids).
static inline float apply_u_laplacian(const FluidContext* ctx, const float* u, size_t i, size_t j) {
    float center = u[IX_U(ctx, i, j)];
    float left = u[IX_U(ctx, i - 1, j)];
    float right = u[IX_U(ctx, i + 1, j)];
    float bottom = u[IX_U(ctx, i, j - 1)];
    float top = u[IX_U(ctx, i, j + 1)];
    return left + right + bottom + top - 4.0f * center;
}

// 5-point Laplacian for v-field (no Neumann BC, Dirichlet at solids).
static inline float apply_v_laplacian(const FluidContext* ctx, const float* v, size_t i, size_t j) {
    float center = v[IX_V(ctx, i, j)];
    float left = v[IX_V(ctx, i - 1, j)];
    float right = v[IX_V(ctx, i + 1, j)];
    float bottom = v[IX_V(ctx, i, j - 1)];
    float top = v[IX_V(ctx, i, j + 1)];
    return left + right + bottom + top - 4.0f * center;
}

// Cell-centered horizontal velocity from the staggered MAC grid.
static inline float sample_u_centered(const FluidContext* ctx, const float* u, size_t i, size_t j) {
    return 0.5f * (u[IX_U(ctx, i, j)] + u[IX_U(ctx, i + 1, j)]);
}

// Cell-centered vertical velocity from the staggered MAC grid.
static inline float sample_v_centered(const FluidContext* ctx, const float* v, size_t i, size_t j) {
    return 0.5f * (v[IX_V(ctx, i, j)] + v[IX_V(ctx, i, j + 1)]);
}

// Vertical velocity at u face (i, j), the average of the four v faces around it.
static inline float sample_v_at_u_face(const FluidContext* ctx, const float* v, size_t i, size_t j) {
    return 0.25f * (v[IX_V(ctx, i - 1, j)] + v[IX_V(ctx, i, j)] + v[IX_V(ctx, i - 1, j + 1)] + v[IX_V(ctx, i, j + 1)]);
}

// Horizontal velocity at v face (i, j), the average of the four u faces around it.
static inline float sample_u_at_v_face(const FluidContext* ctx, const float* u, size_t i, size_t j) {
    return 0.25f * (u[IX_U(ctx, i, j - 1)] + u[IX_U(ctx, i + 1, j - 1)] + u[IX_U(ctx, i, j)] + u[IX_U(ctx, i + 1, j)]);
}

// One explicit diffusion step for a scalar field: u_new = u + a * Laplacian(u).
static inline float compute_explicit_scalar_update(const FluidContext* ctx, const float* src, float a, size_t i, size_t j) {
    return src[IX(ctx, i, j)] + a * apply_scalar_laplacian(ctx, src, i, j);
}

// One implicit Gauss-Seidel diffusion step for a scalar field.
static inline float compute_implicit_scalar_update(const FluidContext* ctx, const float* dest, const float* src, float a, size_t i, size_t j) {
    float neighbors = apply_scalar_laplacian(ctx, dest, i, j) + 4.0f * dest[IX(ctx, i, j)];
    return (src[IX(ctx, i, j)] + a * neighbors) / (1.0f + 4.0f * a);
}

// One implicit Gauss-Seidel diffusion step for u-field.
static inline float compute_implicit_u_update(const FluidContext* ctx, const float* u_dest, const float* u_src, float a, size_t i, size_t j) {
    float neighbors = apply_u_laplacian(ctx, u_dest, i, j) + 4.0f * u_dest[IX_U(ctx, i, j)];
    return (u_src[IX_U(ctx, i, j)] + a * neighbors) / (1.0f + 4.0f * a);
}

// One implicit Gauss-Seidel diffusion step for v-field.
static inline float compute_implicit_v_update(const FluidContext* ctx, const float* v_dest, const float* v_src, float a, size_t i, size_t j) {
    float neighbors = apply_v_laplacian(ctx, v_dest, i, j) + 4.0f * v_dest[IX_V(ctx, i, j)];
    return (v_src[IX_V(ctx, i, j)] + a * neighbors) / (1.0f + 4.0f * a);
}

// Dot product of two vectors. Blocks and their order do not depend on the thread count.
static inline float dot(const float* a, const float* b, size_t n) {
    double block_sums[DOT_BLOCKS];
    const size_t block = (n + DOT_BLOCKS - 1) / DOT_BLOCKS;

    #pragma omp parallel for schedule(static)
    for (size_t k = 0; k < DOT_BLOCKS; k++) {
        const size_t end = (k + 1) * block < n ? (k + 1) * block : n;
        double acc = 0.0;
        for (size_t m = k * block; m < end; m++) acc += (double)(a[m] * b[m]);
        block_sums[k] = acc;
    }

    double acc = 0.0;
    for (size_t k = 0; k < DOT_BLOCKS; k++) acc += block_sums[k];
    return (float)acc;
}

// Flushes denormal floats to zero on the calling thread and on every OpenMP thread.
static inline void flush_denormals_to_zero(void) {
#if defined(__SSE__) || defined(_M_X64)
    #pragma omp parallel
    {
        _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
        _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
    }
#endif
}

// Gauss-Seidel Poisson update: returns new pressure from neighbors and divergence rhs.
static inline float compute_poisson_update(const FluidContext* ctx, const float* p, const float* div, float cp, size_t i, size_t j) {
    float center = p[IX(ctx, i, j)];
    float left   = ctx->solid[IX(ctx, i - 1, j)] ? center : p[IX(ctx, i - 1, j)];
    float right  = ctx->solid[IX(ctx, i + 1, j)] ? center : p[IX(ctx, i + 1, j)];
    float bottom = ctx->solid[IX(ctx, i, j - 1)] ? center : p[IX(ctx, i, j - 1)];
    float top    = ctx->solid[IX(ctx, i, j + 1)] ? center : p[IX(ctx, i, j + 1)];
    return (left + right + bottom + top - div[IX(ctx, i, j)] * cp) * 0.25f;
}

// Pointwise residual of the Poisson equation: r = (Lap(p) - div*cp) at cell (i,j).
static inline float compute_cell_residual(const FluidContext* ctx, const float* p, const float* div, float cp, size_t i, size_t j) {
    float center = p[IX(ctx, i, j)];
    float left   = ctx->solid[IX(ctx, i - 1, j)] ? center : p[IX(ctx, i - 1, j)];
    float right  = ctx->solid[IX(ctx, i + 1, j)] ? center : p[IX(ctx, i + 1, j)];
    float bottom = ctx->solid[IX(ctx, i, j - 1)] ? center : p[IX(ctx, i, j - 1)];
    float top    = ctx->solid[IX(ctx, i, j + 1)] ? center : p[IX(ctx, i, j + 1)];
    return (left + right + bottom + top - 4.0f * center) - div[IX(ctx, i, j)] * cp;
}

// Milliseconds since *start; moves *start to now.
static inline double lap_ms(double* start) {
    double now = GET_TIME_SEC();
    double ms = (now - *start) * 1000.0;
    *start = now;
    return ms;
}

// Single diagnostics line for one pressure solve.
static inline void solver_report(const char* tag, const char* status, size_t iters, float delta, float residual,
                                 float rel_residual, double ms) {
    printf("[%s] %-9s after %4zu iters | Delta P: %.6e | True Res: %.6e (rel %.3e) | Time: %8.2f ms | %6.4f ms/iter\n",
           tag, status, iters, delta, residual, rel_residual, ms, iters ? ms / (double)iters : 0.0);
}

// Bilinear interpolation for advecting values at non-grid positions.
static inline float bilinear_interp(float sx0, float sx1, float sy0, float sy1, float f00, float f01, float f10, float f11) {
    return sx0 * (sy0 * f00 + sy1 * f01) + sx1 * (sy0 * f10 + sy1 * f11);
}

// Clamps index coordinates to [0.5, max_x] x [0.5, max_y] and gives the lower-left node and the upper weights.
static inline void bilinear_stencil(float idx_x, float idx_y, float max_x, float max_y, int* i0, int* j0, float* sx1, float* sy1) {
    idx_x = MIN(MAX(idx_x, 0.5f), max_x);
    idx_y = MIN(MAX(idx_y, 0.5f), max_y);
    *i0 = (int)idx_x;
    *j0 = (int)idx_y;
    *sx1 = idx_x - (float)*i0;
    *sy1 = idx_y - (float)*j0;
}

// Horizontal velocity at (x, y) in cell units, with the centre of cell (i, j) at (i, j).
static inline float sample_u(const FluidContext* ctx, const float* u, float x, float y) {
    int i0, j0;
    float sx1, sy1;
    // u face (i, j) sits at (i - 0.5, j)
    bilinear_stencil(x + 0.5f, y, (float)ctx->x - 0.5f, (float)ctx->y - 1.5f, &i0, &j0, &sx1, &sy1);

    return bilinear_interp(1.0f - sx1, sx1, 1.0f - sy1, sy1, u[IX_U(ctx, i0, j0)], u[IX_U(ctx, i0, j0 + 1)],
                           u[IX_U(ctx, i0 + 1, j0)], u[IX_U(ctx, i0 + 1, j0 + 1)]);
}

// Vertical velocity at (x, y) in cell units, with the centre of cell (i, j) at (i, j).
static inline float sample_v(const FluidContext* ctx, const float* v, float x, float y) {
    int i0, j0;
    float sx1, sy1;
    // v face (i, j) sits at (i, j - 0.5)
    bilinear_stencil(x, y + 0.5f, (float)ctx->x - 1.5f, (float)ctx->y - 0.5f, &i0, &j0, &sx1, &sy1);

    return bilinear_interp(1.0f - sx1, sx1, 1.0f - sy1, sy1, v[IX_V(ctx, i0, j0)], v[IX_V(ctx, i0, j0 + 1)],
                           v[IX_V(ctx, i0 + 1, j0)], v[IX_V(ctx, i0 + 1, j0 + 1)]);
}

// Interpolates u at (x, y) like sample_u and gives the range of the four faces it reads; returns 0 when one of them is
// a wall face or an outer face.
static inline int sample_u_range(const FluidContext* ctx, const float* u, float x, float y, float* value, float* lo, float* hi) {
    int i0, j0;
    float sx1, sy1;
    bilinear_stencil(x + 0.5f, y, (float)ctx->x - 0.5f, (float)ctx->y - 1.5f, &i0, &j0, &sx1, &sy1);

    float f00 = u[IX_U(ctx, i0, j0)];
    float f01 = u[IX_U(ctx, i0, j0 + 1)];
    float f10 = u[IX_U(ctx, i0 + 1, j0)];
    float f11 = u[IX_U(ctx, i0 + 1, j0 + 1)];
    *value = bilinear_interp(1.0f - sx1, sx1, 1.0f - sy1, sy1, f00, f01, f10, f11);
    *lo = MIN(MIN(f00, f01), MIN(f10, f11));
    *hi = MAX(MAX(f00, f01), MAX(f10, f11));

    return i0 >= 1 && i0 + 1 <= (int)ctx->x - 1 && j0 >= 1 && j0 + 1 <= (int)ctx->y - 2 &&
           u_face_fluid(ctx, i0, j0) && u_face_fluid(ctx, i0, j0 + 1) &&
           u_face_fluid(ctx, i0 + 1, j0) && u_face_fluid(ctx, i0 + 1, j0 + 1);
}

// Interpolates v at (x, y) like sample_v and gives the range of the four faces it reads; returns 0 when one of them is
// a wall face or an outer face.
static inline int sample_v_range(const FluidContext* ctx, const float* v, float x, float y, float* value, float* lo, float* hi) {
    int i0, j0;
    float sx1, sy1;
    bilinear_stencil(x, y + 0.5f, (float)ctx->x - 1.5f, (float)ctx->y - 0.5f, &i0, &j0, &sx1, &sy1);

    float f00 = v[IX_V(ctx, i0, j0)];
    float f01 = v[IX_V(ctx, i0, j0 + 1)];
    float f10 = v[IX_V(ctx, i0 + 1, j0)];
    float f11 = v[IX_V(ctx, i0 + 1, j0 + 1)];
    *value = bilinear_interp(1.0f - sx1, sx1, 1.0f - sy1, sy1, f00, f01, f10, f11);
    *lo = MIN(MIN(f00, f01), MIN(f10, f11));
    *hi = MAX(MAX(f00, f01), MAX(f10, f11));

    return i0 >= 1 && i0 + 1 <= (int)ctx->x - 2 && j0 >= 1 && j0 + 1 <= (int)ctx->y - 1 &&
           v_face_fluid(ctx, i0, j0) && v_face_fluid(ctx, i0, j0 + 1) &&
           v_face_fluid(ctx, i0 + 1, j0) && v_face_fluid(ctx, i0 + 1, j0 + 1);
}

// Cell-centred scalar at (x, y) in cell units; solid cells read as own.
static inline float sample_scalar(const FluidContext* ctx, const float* s, float x, float y, float own) {
    int i0, j0;
    float sx1, sy1;
    bilinear_stencil(x, y, (float)ctx->x - 1.5f, (float)ctx->y - 1.5f, &i0, &j0, &sx1, &sy1);

    float s00 = ctx->solid[IX(ctx, i0, j0)] ? own : s[IX(ctx, i0, j0)];
    float s01 = ctx->solid[IX(ctx, i0, j0 + 1)] ? own : s[IX(ctx, i0, j0 + 1)];
    float s10 = ctx->solid[IX(ctx, i0 + 1, j0)] ? own : s[IX(ctx, i0 + 1, j0)];
    float s11 = ctx->solid[IX(ctx, i0 + 1, j0 + 1)] ? own : s[IX(ctx, i0 + 1, j0 + 1)];
    return bilinear_interp(1.0f - sx1, sx1, 1.0f - sy1, sy1, s00, s01, s10, s11);
}

// Interpolates a scalar at (x, y) like sample_scalar and gives the range of the four cells it reads; returns 0 when one
// of them is solid or an outer cell.
static inline int sample_scalar_range(const FluidContext* ctx, const float* s, float x, float y, float own, float* value,
                                      float* lo, float* hi) {
    int i0, j0;
    float sx1, sy1;
    bilinear_stencil(x, y, (float)ctx->x - 1.5f, (float)ctx->y - 1.5f, &i0, &j0, &sx1, &sy1);

    int fluid = !ctx->solid[IX(ctx, i0, j0)] && !ctx->solid[IX(ctx, i0, j0 + 1)] &&
                !ctx->solid[IX(ctx, i0 + 1, j0)] && !ctx->solid[IX(ctx, i0 + 1, j0 + 1)];
    float s00 = ctx->solid[IX(ctx, i0, j0)] ? own : s[IX(ctx, i0, j0)];
    float s01 = ctx->solid[IX(ctx, i0, j0 + 1)] ? own : s[IX(ctx, i0, j0 + 1)];
    float s10 = ctx->solid[IX(ctx, i0 + 1, j0)] ? own : s[IX(ctx, i0 + 1, j0)];
    float s11 = ctx->solid[IX(ctx, i0 + 1, j0 + 1)] ? own : s[IX(ctx, i0 + 1, j0 + 1)];
    *value = bilinear_interp(1.0f - sx1, sx1, 1.0f - sy1, sy1, s00, s01, s10, s11);
    *lo = MIN(MIN(s00, s01), MIN(s10, s11));
    *hi = MAX(MAX(s00, s01), MAX(s10, s11));

    return fluid && i0 >= 1 && i0 + 1 <= (int)ctx->x - 2 && j0 >= 1 && j0 + 1 <= (int)ctx->y - 2;
}

// Traces (x, y) back over dt along the velocity field with midpoint RK2, from the velocity (u0, v0) at (x, y).
static inline void backtrace(const FluidContext* ctx, const float* u, const float* v, float x, float y, float u0, float v0,
                             float dt, float* x_dep, float* y_dep) {
    float scale = dt / ctx->dx;
    float x_mid = x - 0.5f * scale * u0;
    float y_mid = y - 0.5f * scale * v0;

    *x_dep = x - scale * sample_u(ctx, u, x_mid, y_mid);
    *y_dep = y - scale * sample_v(ctx, v, x_mid, y_mid);
}

// Initializes rng with a seed
static inline void rng_init_seed(uint32_t seed) {
    srand(seed);
}

// Initializes rng with current time
static inline void rng_init_time(void) {
    srand((uint32_t)time(NULL));
}

// Generates unbiased random float in [0, 1)
static inline float rng_urand01(void) {
    float inv_rand_max_plus_one = 1.0f / ((float)RAND_MAX + 1.0f);
    return (float)rand() * inv_rand_max_plus_one;
}

// Generates unbiased random float in [0, 1]
static inline float rng_urand01_closed(void) {
    float inv_rand_max = 1.0f / (float)RAND_MAX;
    return (float)rand() * inv_rand_max;
}

// Generates unbiased random float in [min, max]
static inline float rng_urand_range(float min, float max) {
    float u = rng_urand01_closed();
    return min + u * (max - min);
}

// Display matrix
static inline void mat_display(float* mat, size_t rows, size_t cols) {
    for (size_t i = 0; i < rows; i++) {
        for (size_t j = 0; j < cols; j++) {
            printf("%.3f\t", mat[i * cols + j]);
        }
        printf("\n");
    }
    printf("\n");
}

// Copy src to dest
static inline void mat_cpy(float* dest, const float* src, size_t rows, size_t cols) {
    memcpy(dest, src, rows * cols * sizeof(float));
}

// Zero out the matrix
static inline void mat_zero_float(float* mat, size_t rows, size_t cols) {
    memset(mat, 0, rows * cols * sizeof(float));
}

// Zero out the matrix
static inline void mat_zero_uint(uint8_t* mat, size_t rows, size_t cols) {
    memset(mat, 0, rows * cols);
}

// Fill the matrix with specific value
static inline void mat_value(float* mat, size_t rows, size_t cols, float val) {
    for (size_t i = 0; i < rows; i++) {
        for (size_t j = 0; j < cols; j++) {
            mat[i * cols + j] = val;
        }
    }
}

// Fill the matrix with random values in given range.
static inline void mat_random(float* mat, size_t rows, size_t cols, float min, float max) {
    for (size_t i = 0; i < rows; i++) {
        for (size_t j = 0; j < cols; j++) {
            mat[i * cols + j] = rng_urand_range(min, max);
        }
    }
}

// Save matrix to a file. Returns 0 on success, -1 if the file could not be opened.
static inline int mat_save(float* mat, const char* filename, int rows, int cols, int stride) {
    static int open_failed = 0;

    FILE* f = fopen(filename, "w");
    if (f == NULL) {
        if (!open_failed) {
            fprintf(stderr, "mat_save: cannot open '%s': %s (further warnings suppressed)\n", filename, strerror(errno));
            open_failed = 1;
        }
        return -1;
    }

    // We save the matrix in column-major order to match the way we visualize it later.
    for (int j = cols - 1; j >= 0; j--) {
        for (int i = 0; i < rows; i++) {
            fprintf(f, "%f ", mat[i * stride + j]);
        }
        fprintf(f, "\n");
    }
    fclose(f);
    return 0;
}

#endif // UTILITIES_H