"""Runs the measurements behind the README's figures and writes their CSVs to docs/bench/data.

Usage, from the repository root:
    python3 docs/bench/run.py accuracy    validation runs, any time (about 20 minutes)
    python3 docs/bench/run.py timing      timing runs, on an otherwise idle computer (about 15 minutes)
Options:
    --bin PATH    the fluid-graphics executable (default: the build from the command line or from Visual Studio)
    --out DIR     where the CSVs go (default docs/bench/data)
    --quick       a few steps per case, to check the script rather than to measure
Then python3 docs/bench/plot.py draws the figures.
"""

import argparse
import datetime
import io
import os
import platform
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

METHOD = ["--advection", "maccormack", "--solver", "rbgs"]
args = None


def note(text):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {text}", flush=True)


def steps(count):
    return min(count, 12) if args.quick else count


def headless(options, threads=None, env=None):
    """Runs one headless case and returns its per-step rows as a table."""
    run_env = dict(os.environ, **(env or {}))
    if threads is not None:
        run_env["OMP_NUM_THREADS"] = str(threads)
    text = subprocess.run([args.bin, "--headless"] + options, capture_output=True, text=True, check=True,
                          env=run_env).stdout
    return pd.read_csv(io.StringIO(text), comment="#")


def save(table, name):
    table.to_csv(os.path.join(args.out, name), index=False, float_format="%.6g")


def read_dump(path):
    """Cell-centred u and v of a --dump file as two arrays indexed [i, j]."""
    cells = pd.read_csv(path, comment="#")
    nx, ny = cells.i.max() + 1, cells.j.max() + 1
    u, v = np.zeros((nx, ny)), np.zeros((nx, ny))
    u[cells.i, cells.j] = cells.u
    v[cells.i, cells.j] = cells.v
    return u, v


def default_binary():
    candidates = [os.path.join("build", "fluid-graphics"), os.path.join("build", "Release", "fluid-graphics.exe"),
                  os.path.join("out", "build", "x64-Release", "fluid-graphics.exe")]
    return next((path for path in candidates if os.path.exists(path)), candidates[0])


def cpu_name():
    if sys.platform.startswith("linux"):
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def physical_cores():
    if sys.platform == "win32":
        query = "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum"
        return int(subprocess.run(["powershell", "-NoProfile", "-Command", query], capture_output=True, text=True,
                                  check=True).stdout)
    try:
        listing = subprocess.run(["lscpu", "-p=CORE"], capture_output=True, text=True, check=True).stdout
        return len({line for line in listing.splitlines() if not line.startswith("#")})
    except (OSError, subprocess.CalledProcessError):
        return max(1, (os.cpu_count() or 2) // 2)


# Validation: lid-driven cavity against Ghia et al. (1982), Taylor-Green vortex against its exact solution

def cavity(re):
    """u on x = 0.5 and v on y = 0.5 at t = 60, where the flow is steady, walls included."""
    note(f"cavity Re {re}")
    count = str(steps(15000))
    with tempfile.TemporaryDirectory() as tmp:
        dump = os.path.join(tmp, "fields.csv")
        headless(["--scenario", "lid", "--re", str(re), "--steps", count, "--every", count, "--dump", dump] + METHOD)
        u, v = read_dump(dump)
    # One solid cell on each side; an even fluid count puts each centre line between two cell columns
    n = u.shape[0] - 2
    centres = (np.arange(1, n + 1) - 0.5) / n
    u_line = 0.5 * (u[n // 2, 1:n + 1] + u[n // 2 + 1, 1:n + 1])
    v_line = 0.5 * (v[1:n + 1, n // 2] + v[1:n + 1, n // 2 + 1])
    rows = [("u", 0.0, 0.0)] + list(zip(["u"] * n, centres, u_line)) + [("u", 1.0, 1.0)]
    rows += [("v", 0.0, 0.0)] + list(zip(["v"] * n, centres, v_line)) + [("v", 1.0, 0.0)]
    return pd.DataFrame(rows, columns=["profile", "position", "value"]).assign(re=re)


def taylor_green(scale, with_profile):
    """Runs the vortex to t = 20; returns the error against the exact solution and, if asked, u on x = pi/2."""
    cells = int(128 * scale)
    note(f"taylor-green {cells}^2")
    count = str(steps(int(1000 * scale)))
    options = ["--scenario", "taylor-green", "--mode", "benchmark", "--scale", str(scale), "--steps", count,
               "--every", count] + METHOD
    with tempfile.TemporaryDirectory() as tmp:
        dump = os.path.join(tmp, "fields.csv")
        last = headless(options + (["--dump", dump] if with_profile else [])).iloc[-1]
        error = (cells, last.time, last.exact_rms, last.exact_max)
        if not with_profile:
            return error, None
        u, _ = read_dump(dump)
    # The line x = pi/2 lies between cell columns n/4 and n/4 + 1
    n = u.shape[0] - 2
    y = (np.arange(1, n + 1) - 0.5) * 2.0 * np.pi / n
    line = 0.5 * (u[n // 4, 1:n + 1] + u[n // 4 + 1, 1:n + 1])
    return error, pd.DataFrame({"cells": cells, "y": y, "u": line})


def accuracy():
    save(pd.concat([cavity(re) for re in (100, 400, 1000)]), "cavity.csv")
    errors, profiles = [], []
    for scale in (0.5, 1, 2, 4):
        error, profile = taylor_green(scale, with_profile=scale <= 2)
        errors.append(error)
        if profile is not None:
            profiles.append(profile)
    save(pd.DataFrame(errors, columns=["cells", "time", "rms", "max"]), "taylor_green_errors.csv")
    save(pd.concat(profiles), "taylor_green_profiles.csv")


# Timing: grid scaling, thread scaling and the pressure solvers

def mean_step(table, skip):
    """Mean wall time and pressure iterations per step after the first `skip` steps."""
    settled = table[table.step > min(skip, len(table) // 2)]
    return settled.step_ms.mean(), settled.p_iterations.mean()


def timing():
    cores = physical_cores()
    with open(os.path.join(args.out, "machine.txt"), "w") as f:
        f.write(f"date={datetime.datetime.now().isoformat(timespec='seconds')}\n")
        f.write(f"cpu={cpu_name()}\ncores={cores}\nthreads={os.cpu_count()}\nsystem={platform.platform()}\n")

    # One thread per physical core until they run out, then the second hardware thread of each core
    pinned = {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}

    # Grid scaling on the Taylor-Green vortex: no obstacles, no cold start, the same problem on every grid
    rows = []
    for scale, count in ((0.5, 110), (1, 110), (2, 110), (4, 60), (8, 30)):
        for run in range(1 if args.quick else 3):
            note(f"grid scale {scale} run {run + 1}")
            table = headless(["--scenario", "taylor-green", "--scale", str(scale), "--steps", str(steps(count))]
                             + METHOD, threads=cores, env=pinned)
            rows.append((int(128 * scale), run + 1) + mean_step(table, 10))
    save(pd.DataFrame(rows, columns=["cells", "run", "ms_per_step", "iterations"]), "grid_scaling.csv")

    # Thread scaling on the 512^2 vortex: every thread count does exactly the same work
    rows = []
    for threads in range(1, (os.cpu_count() or 1) + 1):
        for run in range(1 if args.quick else 10):
            note(f"threads {threads} run {run + 1}")
            table = headless(["--scenario", "taylor-green", "--scale", "4", "--steps", str(steps(40))] + METHOD,
                             threads=threads, env=pinned)
            rows.append((threads, run + 1) + mean_step(table, 10))
    save(pd.DataFrame(rows, columns=["threads", "run", "ms_per_step", "iterations"]), "parallel_scaling.csv")

    # Pressure solvers on the 256^2 cavity at Re 1000, from rest: the first step solves from p = 0
    tables = []
    for key, options in (("gs", ["--solver", "rbgs", "--omega", "1"]), ("sor", ["--solver", "sor"]),
                         ("rbgs", ["--solver", "rbgs"]), ("cg", ["--solver", "pcg"]),
                         ("pcg_jacobi", ["--solver", "pcg", "--preconditioner", "jacobi"])):
        note(f"solver {key}")
        table = headless(["--scenario", "lid", "--scale", "2", "--steps", str(steps(60))] + options,
                         threads=cores, env=pinned)
        tables.append(table[["step", "step_ms", "p_iterations", "p_solve_ms"]].assign(solver=key))
    save(pd.concat(tables), "solvers.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=("accuracy", "timing"))
    parser.add_argument("--bin", default=default_binary())
    parser.add_argument("--out", default=os.path.join("docs", "bench", "data"))
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    {"accuracy": accuracy, "timing": timing}[args.part]()
    note("done")
