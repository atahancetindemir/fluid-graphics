"""Draws the README's figures from the CSVs that run.py writes, and prints the tables behind them.

Usage, from the repository root: python3 docs/bench/plot.py
Figures go to docs/media; a figure whose data is missing is skipped. BENCH_DATA and BENCH_MEDIA replace the two
folders, for trying the scripts without touching the committed results.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = os.environ.get("BENCH_DATA", os.path.join("docs", "bench", "data"))
MEDIA = os.environ.get("BENCH_MEDIA", os.path.join("docs", "media"))
GHIA = os.path.join("docs", "bench", "ghia1982.csv")
SOLVERS = [("gs", "GS"), ("sor", "SOR"), ("rbgs", "RBGS"), ("cg", "CG"), ("pcg_jacobi", "PCG (Jacobi)")]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 11,
    "axes.titlesize": 11, "axes.titlelocation": "left",
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "legend.fancybox": False, "legend.edgecolor": "black",
})


def read(name):
    path = os.path.join(DATA, name)
    return pd.read_csv(path) if os.path.exists(path) else None


def machine():
    """Key=value lines that run.py writes about the computer of the timing runs."""
    path = os.path.join(DATA, "machine.txt")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return dict(line.rstrip("\n").split("=", 1) for line in f if "=" in line)


def save(fig, name):
    fig.tight_layout()
    os.makedirs(MEDIA, exist_ok=True)
    fig.savefig(os.path.join(MEDIA, name), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {os.path.join(MEDIA, name)}")


def markdown_table(title, columns, rows):
    print(title)
    print("| " + " | ".join(columns) + " |\n|" + "---|" * len(columns))
    for row in rows:
        print("| " + " | ".join(str(cell) for cell in row) + " |")
    print()


def grid_axis(ax, cells):
    ax.set_xticks(cells, [str(c) for c in cells])
    ax.minorticks_off()
    ax.set_xlabel("$N$ (fluid cells per side)")


# Validation

def ghia_error(profile, reference):
    """Largest difference from Ghia's points; the walls are left out."""
    points = reference[(reference.position > 0.0) & (reference.position < 1.0)]
    return np.abs(np.interp(points.position, profile.position, profile.value) - points.value.values).max()


def figure_ghia():
    present = read("cavity.csv")
    if present is None:
        print("ghia: data missing, skipped")
        return
    ghia = pd.read_csv(GHIA, comment="#")
    ghia = ghia[ghia.misprint == 0]

    fig, (ax_u, ax_v) = plt.subplots(1, 2, figsize=(10, 4.4))
    errors = []
    for k, re in enumerate((100, 400, 1000)):
        color = f"C{k}"
        u, v = (present[(present.re == re) & (present.profile == c)] for c in "uv")
        ghia_u, ghia_v = (ghia[(ghia.re == re) & (ghia.profile == c)] for c in "uv")
        errors.append((re, f"{ghia_error(u, ghia_u):.4f}", f"{ghia_error(v, ghia_v):.4f}"))

        ax_u.plot(u.value, u.position, color=color, label=f"Re = {re}")
        ax_u.plot(ghia_u.value, ghia_u.position, "o", color=color, markerfacecolor="none")
        ax_v.plot(v.position, v.value, color=color)
        ax_v.plot(ghia_v.position, ghia_v.value, "o", color=color, markerfacecolor="none")
    ax_u.plot([], [], "ko", markerfacecolor="none", label="Ghia et al. (1982)")
    ax_u.legend(loc="lower right")
    ax_u.set(title="(a)", xlabel="$u/U$", ylabel="$y/L$", ylim=(0, 1))
    ax_v.set(title="(b)", xlabel="$x/L$", ylabel="$v/U$", xlim=(0, 1))
    save(fig, "ghia.png")
    markdown_table("Lid-driven cavity, 128^2 fluid cells, largest difference from Ghia et al. (1982), in units of U:",
                   ["Re", "u", "v"], errors)


def figure_taylor_green():
    profiles, errors = read("taylor_green_profiles.csv"), read("taylor_green_errors.csv")
    if profiles is None or errors is None:
        print("taylor-green: data missing, skipped")
        return
    t = errors.time.iloc[-1]

    fig, (ax_profile, ax_error) = plt.subplots(1, 2, figsize=(10, 4.4))
    for cells, profile in profiles.groupby("cells"):
        ax_profile.plot(profile.y, profile.u, label=f"$N$ = {cells}")
    y = np.linspace(0.0, 2.0 * np.pi, 400)
    # Exact solution on x = pi/2 with U = 1, L = 1 and Re = 100: u = cos(y) exp(-2 nu t)
    ax_profile.plot(y, np.cos(y) * np.exp(-2.0 * 0.01 * t), "k--", label="exact")
    ax_profile.set_xticks(np.arange(5) * np.pi / 2, ["0", "$\\pi/2$", "$\\pi$", "$3\\pi/2$", "$2\\pi$"])
    ax_profile.set(title=f"(a)  $u$ on $x = \\pi/2$ at $t$ = {t:g}", xlabel="$y$", ylabel="$u/U$", xlim=(0, 2 * np.pi))
    ax_profile.legend(loc="lower left")

    ax_error.loglog(errors.cells, errors.rms, "ko-", label="RMS")
    ax_error.loglog(errors.cells, errors["max"], "ko--", label="largest")
    for order, style in ((1, ":"), (2, "-.")):
        guide = 0.5 * errors.rms.iloc[0] * (errors.cells / errors.cells.iloc[0]) ** (-order)
        ax_error.loglog(errors.cells, guide, style, color="gray", label=f"$\\propto N^{{-{order}}}$")
    grid_axis(ax_error, errors.cells)
    ax_error.set(title=f"(b)  velocity error at $t$ = {t:g}", ylabel="error / amplitude")
    ax_error.legend(loc="lower left")
    save(fig, "taylor_green.png")

    order = np.log2(errors.rms.shift(1) / errors.rms)
    markdown_table(f"Taylor-Green vortex, error relative to the amplitude at t = {t:g}:",
                   ["Fluid cells", "RMS", "Largest", "Order (RMS)"],
                   [(f"{c}²", f"{rms:.3e}", f"{top:.3e}", "" if np.isnan(o) else f"{o:.2f}")
                    for c, rms, top, o in zip(errors.cells, errors.rms, errors["max"], order)])


# Performance

def figure_grid_scaling():
    data = read("grid_scaling.csv")
    if data is None:
        print("grid scaling: data missing, skipped")
        return
    median = data.groupby("cells")[["ms_per_step", "iterations"]].median().reset_index()
    cells, ms, iterations = median.cells, median.ms_per_step, median.iterations

    fig, (ax_time, ax_iterations) = plt.subplots(1, 2, figsize=(10, 4.4))
    ax_time.loglog(cells, ms, "o-", label="measured")
    ax_time.loglog(cells, ms[0] * (cells / cells[0]) ** 2, ":", color="gray", label="$\\propto N^2$")
    ax_time.loglog(cells, ms[0] * (cells / cells[0]) ** 3, "-.", color="gray", label="$\\propto N^3$")
    ax_time.set(title="(a)  wall time per step", ylabel="time (ms)")
    ax_iterations.loglog(cells, iterations, "o-", label="measured")
    ax_iterations.loglog(cells, iterations[0] * cells / cells[0], ":", color="gray", label="$\\propto N$")
    ax_iterations.set(title="(b)  pressure iterations per step", ylabel="iterations")
    for ax in (ax_time, ax_iterations):
        grid_axis(ax, cells)
        ax.legend(loc="upper left")
    save(fig, "grid_scaling.png")
    markdown_table("Grid scaling, Taylor-Green vortex, median of the runs:", ["Fluid cells", "ms per step", "Iterations"],
                   [(f"{c}²", f"{m:.4g}", f"{i:.0f}") for c, m, i in zip(cells, ms, iterations)])


def figure_parallel_scaling():
    data = read("parallel_scaling.csv")
    if data is None:
        print("parallel scaling: data missing, skipped")
        return
    cores = int(machine().get("cores", data.threads.max()))
    median = data.groupby("threads").ms_per_step.median()
    threads, speedup = median.index, median.iloc[0] / median

    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.axvspan(cores + 0.5, threads.max() + 0.5, color="0.92")
    ax.text(cores + 0.8, 0.4, "second hardware thread\nof each core", color="0.3")
    ax.plot([1, cores], [1, cores], "--", color="gray", label="ideal")
    ax.plot(threads, speedup, "o-", label="measured")
    ax.set_xticks(threads)
    ax.set(xlabel="threads", ylabel="speed-up over one thread", xlim=(0.5, threads.max() + 0.5), ylim=(0, cores + 0.5))
    ax.legend(loc="upper left")
    save(fig, "parallel_scaling.png")
    markdown_table("Parallel scaling, Taylor-Green vortex, 512^2 fluid cells, median of the runs:",
                   ["Threads", "ms per step", "Speed-up", "Efficiency"],
                   [(t, f"{m:.1f}", f"{s:.2f}", f"{s / t:.0%}") for t, m, s in zip(threads, median, speedup)])


def figure_solvers():
    data = read("solvers.csv")
    if data is None:
        print("solvers: data missing, skipped")
        return
    last = data.step.max()

    fig, (ax_iterations, ax_time) = plt.subplots(1, 2, figsize=(10, 4.4))
    rows = []
    for key, name in SOLVERS:
        run = data[data.solver == key]
        ax_iterations.semilogy(run.step, run.p_iterations, label=name)
        ax_time.plot(run.step, run.step_ms.cumsum() / 1000.0, label=name)
        # The settled state is the second half of the run
        settled = run[run.step > last // 2]
        rows.append((name, run.p_iterations.iloc[0], f"{settled.p_iterations.median():.0f}",
                     f"{settled.p_solve_ms.sum() / settled.p_iterations.sum():.3f}",
                     f"{1000.0 / settled.step_ms.mean():.0f}"))
    ax_iterations.set(title="(a)  pressure iterations per step", xlabel="step", ylabel="iterations", xlim=(1, last))
    ax_time.set(title="(b)  cumulative wall time from rest", xlabel="step", ylabel="time (s)", xlim=(0, last),
                ylim=(0, None))
    ax_iterations.legend(loc="upper right")
    save(fig, "solvers.png")
    markdown_table(f"Pressure solvers, lid-driven cavity, 256^2 fluid cells, Re 1000, {last} steps from rest:",
                   ["Solver", "First step iterations", "Settled iterations", "ms per iteration", "Steps per second"],
                   rows)


if __name__ == "__main__":
    figure_ghia()
    figure_taylor_green()
    figure_grid_scaling()
    figure_parallel_scaling()
    figure_solvers()
