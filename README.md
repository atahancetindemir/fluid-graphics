# A 2D Incompressible Navier–Stokes Solver

<p align="center"><img src="docs/media/scene_urban.gif" alt="Urban city, velocity magnitude" width="512"></p>

This project simulates two-dimensional incompressible flow and draws smoke, pressure and velocity.
The scenario, the schemes and the physical parameters can be changed during a run. A headless mode
runs the solver without a window and writes its measurements as CSV. The figures below come from
these runs.

The solver is transient and pressure-based. It uses a projection (fractional-step) method on a
uniform staggered Cartesian grid. Advection is MacCormack, and diffusion and pressure use finite
differences. Obstacles are solid cells, and the flow is laminar. The solver is written in C with
OpenMP. The viewer uses C++, OpenGL and Dear ImGui.

## Scenarios

| Scenario | In this repository |
| --- | --- |
| Lid-driven cavity | Compared with Ghia et al. (1982) |
| Kármán vortex street | Cylinder in a channel with symmetry edges |
| Airfoil | NACA 0012 at an angle of attack, open at the top and bottom, with drag and lift |
| Urban city | City blocks of different sizes in plan view, between symmetry walls |
| Taylor–Green vortex | Measures the error against the exact solution |

Each scenario has a dimensionless default setup and its own Reynolds range.

| Kármán vortex street, smoke | NACA 0012, smoke |
| --- | --- |
| ![Kármán vortex street](docs/media/scene_karman.png) | ![NACA 0012 airfoil](docs/media/scene_airfoil.png) |
| **Lid-driven cavity, velocity and vectors** | **Taylor–Green vortex, velocity** |
| ![Lid-driven cavity](docs/media/scene_lid.png) | ![Taylor-Green vortex](docs/media/scene_taylor_green.png) |

## Building

The project builds with CMake on Linux with GCC and on Windows with MSVC. CMake downloads GLFW and
Dear ImGui, and glad is in the repository. Any GPU driver with OpenGL 3.3 works. Builds use double
precision by default. Add `-DFLUID_DOUBLE=OFF` for single precision.

### Linux

On Debian or Ubuntu, including WSL2:

```bash
sudo apt install build-essential cmake git xorg-dev
git clone https://github.com/atahancetindemir/fluid-graphics
cd fluid-graphics
cmake -B build
cmake --build build -j
./build/fluid-graphics
```

Other distributions need the same tools and the X11 development packages for GLFW.

### Windows

Install Visual Studio 2022 or 2026 with the *Desktop development with C++* workload, and Git. Clone
the repository and open its folder in Visual Studio. Add an *x64-Release* configuration under
*Manage Configurations*, select it, then build and run `fluid-graphics.exe`.

To build from the command line instead, use Visual Studio's *Developer PowerShell*:

```
git clone https://github.com/atahancetindemir/fluid-graphics
cd fluid-graphics
cmake -B build
cmake --build build --config Release
.\build\Release\fluid-graphics.exe
```

## Running

```bash
./build/fluid-graphics --scenario airfoil
./build/fluid-graphics --headless --scenario karman --steps 2000 > karman.csv
```

| Option | Meaning |
| --- | --- |
| `--scenario` | `lid`, `karman`, `airfoil`, `urban` or `taylor-green` |
| `--mode` | `interactive` or `benchmark` |
| `--advection` | `maccormack` or `semi-lagrangian` |
| `--solver`, `--preconditioner` | Pressure solver and, for PCG, its preconditioner |
| `--scale K` | K times more cells per side for the same physics |
| `--headless` | Runs without a window and writes one CSV row per step to stdout: timings, solver outcome and diagnostics |
| `--steps`, `--every` | Run length and output interval |
| `--re`, `--omega` | Override the Reynolds number or fix the relaxation factor |
| `--dump`, `--history` | Write the final fields, or the residuals of the first pressure solve |

Options above `--headless` also work for the window. The ones below it need `--headless`. Run
`--help` to list them all, and set `OMP_NUM_THREADS` to choose the thread count.

In interactive mode every parameter can be changed during a run. Benchmark mode uses the preset
physics and a tighter tolerance. In the window it also locks the schemes to MacCormack and RBGS.

## Controls

![The window with the control panel and the overlay](docs/media/ui.png)

*Running on Windows.*

The panel next to the field has four groups:

- **Visualization**: smoke, pressure, velocity magnitude, vectors, or a field with vectors on top,
  plus arrow spacing and scale and the number of steps per frame
- **Scenario**: the scenario and the run mode
- **Solver**: advection scheme, pressure solver, preconditioner, and an automatic or fixed $\omega$
- **Parameters**: inlet velocity, Reynolds number and time step, locked in benchmark mode

*Restart* starts over with the current settings. *Load Defaults* brings back the preset. The overlay
in the corner shows the run state, the last solver results and the diagnostics below.

## Layout

```
src/
  core.c/.h             solver: advection, diffusion, projection, pressure solvers, diagnostics
  boundaries.c/.h       boundary condition primitives
  scenarios.c/.h        scenario geometry, sources and boundaries
  setup.c/.h            default setup of each scenario
  preconditioners.c/.h  CG preconditioners
  utilities.h           indexing macros, stencils, interpolation
  types.h               FluidContext and scenario parameters
  options.hpp           option tables shared by the window and the command line
  simulation.cpp/.hpp   starting, restarting and reloading a run
  cli.cpp/.hpp          command-line parsing
  headless.cpp/.hpp     headless runs: CSV on stdout
  viewer.cpp/.hpp       control panel and overlay, binds the solver to the renderer
  renderer.cpp/.hpp     OpenGL field and arrow rendering
  main.cpp              entry point: headless run or window loop
assets/shaders/         GLSL 3.30 field and arrow shaders
docs/bench/             measurement scripts, Ghia et al. reference data, results
docs/media/             figures, scenario images and the window screenshot
external/glad/          OpenGL loader
```

## How it works

### Equations

The solver integrates the incompressible Navier–Stokes equations. Smoke is a passive scalar $s$:

$$
\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u} \cdot \nabla)\mathbf{u}
= -\frac{1}{\rho}\nabla p + \nu \nabla^2 \mathbf{u}, \qquad \nabla \cdot \mathbf{u} = 0, \qquad
\frac{\partial s}{\partial t} + (\mathbf{u} \cdot \nabla)s = 0
$$

The Reynolds number is $\mathrm{Re} = U L / \nu$, with the scenario's velocity $U$ and length $L$.
The Reynolds slider sets $\nu$.

### Grid

The grid is a staggered MAC grid:

```
        +--------v[i][j+1]--------+
        |                         |
        |         p[i][j]         |
     u[i][j]    smoke[i][j]   u[i+1][j]
        |        div[i][j]        |
        |                         |
        +---------v[i][j]---------+
```

Obstacles are cells in a solid mask and have stair-stepped edges. The indexing macros `IX`, `IX_U`
and `IX_V` are in [src/utilities.h](src/utilities.h).

### A time step

Each step is Chorin's projection method with first-order operator splitting
([`fluid_step`](src/core.c)):

$$
\mathbf{u}^n
\xrightarrow{\text{advect}} \mathbf{u}^a
\xrightarrow{\text{diffuse}} \mathbf{u}^{\ast}
\xrightarrow{\text{project}} \mathbf{u}^{n+1}
$$

Sources are added first. Boundary conditions are applied after each stage. Smoke is advected last.

### Advection

Advection uses MacCormack's method with a limiter (Selle et al. 2008). Semi-Lagrangian advection is
the first-order alternative. Departure points are traced back with a midpoint (RK2) step. MacCormack
advects forward to $\hat\phi$, back to $\tilde\phi$, and corrects with half the difference:

$$
\phi^a = \hat\phi + \tfrac{1}{2}\left(\phi^n - \tilde\phi\right)
$$

### Diffusion

Viscosity is implicit (backward Euler) with a 5-point Laplacian. With $a = \nu \Delta t / \Delta x^2$,
each velocity face solves

$$
(1 + 4a) u_{ij} - a\left(u_{i-1,j} + u_{i+1,j} + u_{i,j-1} + u_{i,j+1}\right) = u^a_{ij}
$$

with red-black Gauss–Seidel. Smoke is only advected.

### Projection

Pressure comes from a Poisson equation, and its gradient removes the divergence:

$$
\nabla^2 p = \frac{\rho}{\Delta t} \nabla \cdot \mathbf{u}^{\ast}, \qquad
\mathbf{u}^{n+1} = \mathbf{u}^{\ast} - \frac{\Delta t}{\rho} \nabla p
$$

Solid neighbours take the centre value, which gives $\partial p / \partial n = 0$ at walls. Each solve
starts from the previous pressure. In closed domains, pressure is defined up to a constant.

### Pressure solvers

Three routines solve the Poisson equation in five configurations:

| Name | Routine | Setting |
| --- | --- | --- |
| GS | RBGS | $\omega = 1$ |
| SOR | SOR | Automatic $\omega$ |
| RBGS | RBGS | Automatic $\omega$ |
| CG | PCG | Identity preconditioner |
| PCG (Jacobi) | PCG | Jacobi preconditioner |

SOR runs on one thread. RBGS and PCG run in parallel. The Multigrid option is a placeholder that
acts as the identity. Automatic $\omega$ is the asymptotic optimum, capped on large grids:

$$
\rho_J = \frac{1}{2}\left(\cos\frac{\pi}{M} + \cos\frac{\pi}{N}\right), \qquad
\omega_{\text{opt}} = \frac{2}{1 + \sqrt{1 - \rho_J^2}}
$$

Untick *Auto Omega* to set $\omega$ yourself.

A solve stops when the residual $r = Ap - b$ meets
$\max|r| \le \max(\varepsilon_{\text{rel}} \max|b|, \varepsilon_{\text{abs}})$, or at an iteration
cap. The tolerance depends on the run mode. Each solve ends as *converged*, *capped* or *stalled*.

### Boundary conditions

Scenarios combine the primitives in [src/boundaries.h](src/boundaries.h). The outer rows and
columns are ghost cells. $u_g$ is the tangential velocity in a ghost cell.

| Condition | Velocity | Pressure | Used by |
| --- | --- | --- | --- |
| Solid | $0$ on its faces | $\partial p/\partial n = 0$ | Obstacles |
| No-slip wall | $u_g = -u$ | $\partial p/\partial n = 0$ | Cavity walls |
| Moving lid | $u_g = 2U - u$ | $\partial p/\partial n = 0$ | Cavity |
| Symmetry | $u_g = u$ | $\partial p/\partial n = 0$ | Kármán and urban edges, Taylor–Green walls |
| Inlet | $u = U$ | $\partial p/\partial n = 0$ | Kármán, airfoil, urban |
| Outlet | Zero gradient | $p = 0$ | Kármán, airfoil, urban |
| Opening | Open | $p = 0$ | Airfoil |

Smoke comes from each scenario's source term.

### Diagnostics

After every step the solver measures:

| Quantity | Meaning |
| --- | --- |
| Continuity | Divergence left after the projection, as the net flux of each cell over $U$ |
| Mass balance | Inflow and outflow through each side of the domain |
| Courant number | $\frac{\Delta t}{2\Delta x}$ times the sum of a cell's face speeds |
| Forces | Pressure and viscous force on the obstacles, as drag and lift coefficients |
| Exact error | Taylor–Green only: velocity error against the exact solution, relative to its amplitude |

## Validation

All validation runs use MacCormack advection and RBGS.

![Lid-driven cavity against Ghia et al.](docs/media/ghia.png)

*Lid-driven cavity, 128² fluid cells: u on the vertical centre line (a), v on the horizontal centre
line (b).*

| Re | Largest difference in u | Largest difference in v |
| --- | --- | --- |
| 100 | 0.0038 U | 0.0082 U |
| 400 | 0.0075 U | 0.0067 U |
| 1000 | 0.0148 U | 0.0139 U |

The reference values are in [docs/bench/ghia1982.csv](docs/bench/ghia1982.csv), as printed in the
paper. Three of them are misprints. They are flagged in the file and left out of the comparison.

![Taylor-Green vortex against the exact solution](docs/media/taylor_green.png)

*Taylor–Green vortex, Re 100.*

| Fluid cells | RMS error | Largest error | Order |
| --- | --- | --- | --- |
| 64² | 6.78e-2 | 1.47e-1 | |
| 128² | 3.40e-2 | 6.82e-2 | 0.99 |
| 256² | 1.56e-2 | 2.88e-2 | 1.12 |
| 512² | 5.35e-3 | 9.99e-3 | 1.55 |

## Performance

Measured on an Intel Core i5-12400F (6 cores, 12 threads) on Windows with MSVC, in double precision,
with threads pinned to cores.

![Grid scaling](docs/media/grid_scaling.png)

*Taylor–Green vortex, RBGS, 6 threads.*

![Parallel scaling](docs/media/parallel_scaling.png)

*Taylor–Green vortex, 512² fluid cells, median of ten runs.*

![Pressure solvers](docs/media/solvers.png)

*Lid-driven cavity, 256² fluid cells, Re 1000, starting from rest.*

## Reproducing the figures

Run these from the repository root:

```bash
python3 docs/bench/run.py accuracy
python3 docs/bench/run.py timing
python3 docs/bench/plot.py
```

You need numpy, pandas and matplotlib. `run.py` writes the CSVs to
[docs/bench/data](docs/bench/data), and `plot.py` draws the figures and prints the tables. Run the
timing on an idle machine. On Windows the command is `python`, and `run.py` finds the Visual Studio
build too.

## References

- Harlow, F. H. & Welch, J. E. (1965). Numerical calculation of time-dependent viscous
  incompressible flow of fluid with free surface. *Physics of Fluids*, 8(12), 2182–2189. The MAC
  grid.
- Chorin, A. J. (1968). Numerical solution of the Navier–Stokes equations. *Mathematics of
  Computation*, 22(104), 745–762. The projection method.
- Stam, J. (1999). Stable fluids. *Proceedings of SIGGRAPH '99*, 121–128. Semi-Lagrangian advection.
- Selle, A., Fedkiw, R., Kim, B., Liu, Y. & Rossignac, J. (2008). An unconditionally stable
  MacCormack method. *Journal of Scientific Computing*, 35(2–3), 350–371. MacCormack advection and
  its limiter.
- Barrett, R. et al. (1994). *Templates for the Solution of Linear Systems: Building Blocks for
  Iterative Methods*. SIAM. The iterative pressure solvers.
- Ghia, U., Ghia, K. N. & Shin, C. T. (1982). High-Re solutions for incompressible flow using the
  Navier-Stokes equations and a multigrid method. *Journal of Computational Physics*, 48(3),
  387–411. The cavity reference data.
- Taylor, G. I. & Green, A. E. (1937). Mechanism of the production of small eddies from large ones.
  *Proceedings of the Royal Society of London A*, 158(895), 499–521. The Taylor–Green vortex.
- Abbott, I. H. & Von Doenhoff, A. E. (1959). *Theory of Wing Sections*. Dover Publications. The
  NACA section geometry.
- Bridson, R. (2008). *Fluid Simulation for Computer Graphics*. A K Peters. The MAC grid,
  semi-Lagrangian advection and pressure projection together.
- Anderson, J. D. (1995). *Computational Fluid Dynamics: The Basics with Applications*. McGraw-Hill.
  General background on discretising the governing equations.

## Influences

Matthias Müller's [How to write an Eulerian fluid simulator with 200 lines of
code](https://www.youtube.com/watch?v=iKAVRgIrUOU) and Sebastian Lague's [Coding Adventure: Simulating
Smoke](https://youtu.be/Q78wvrQ9xsU) helped me understand the MAC grid, semi-Lagrangian advection and
the Gauss–Seidel pressure solve.

## License

MIT. See [LICENSE](LICENSE).
