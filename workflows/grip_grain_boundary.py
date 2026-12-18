"""
Grand canonical optimization of a grain boundary with
[GRIP](https://github.com/enze-chen/grip) (GRand canonical Interface Predictor,
Chen & Frolov): random translations, GB-plane atom fractions and MD
annealing sample many boundary structures, each relaxed with LAMMPS.

The boundary is chosen with the CSL generator `GrainBoundaryOptions`
(`sigma`, crystal structure, row `index` of the option table) and translated
into GRIP's grain orientations; element, structure and potential are set once
in `GripMaterial`, and the lattice constants and cohesive energy GRIP needs are
relaxed with LAMMPS for that potential.  GRIP is a script collection, so it is
cloned and run as independent processes (one per worker, in parallel).

Default: Cu Σ5 (210) symmetric tilt, EAM potential from GRIP's examples, short
sampling for a quick test.  Raise `nruns`, `n_workers` and `MD_max` for
production.  Requires `git` and a LAMMPS binary (`lmp` on PATH).  For another
element, set `symbol`, `crystal`, `potential`, `pair_style` and `sigma`, then
pick `index` from the `options` table (`wf.options`).

## Outputs
- `table`: sampled structures (n, Egb in J/m², shifts, T, MD steps, file)
- `plot`: Egb vs. n, the GCO plot
- `view3d`: interactive 3D view of the structure in table row `index` of `selected`
- `views`: the lowest-energy structures cropped to the boundary, coloured by atomic excess energy

"""

from typing import Literal

import numpy as np
from aiflow.core import Workflow, as_function_node, run_external
from aiflow.core.stdlib import Map, ThreadPoolExecutor

from aiflow_nodes.atomistic.structure.build_gb import GrainBoundaryOptions
from aiflow_nodes.atomistic.structure.view import Plot3d, PlotCNA

# ── Local node definitions ──────────────────────


@as_function_node("grip_dir")
def FetchGrip(
    grip_dir: str = "grip",
    repo_url: str = "https://github.com/enze-chen/grip.git",
):
    """Clone GRIP (GRand canonical Interface Predictor) unless it is already there.

    GRIP is a collection of scripts, not an installable package, so the
    workflow runs its ``main.py`` in a subprocess.  Returns the absolute path.
    """
    import os
    import subprocess

    grip_dir = os.path.abspath(grip_dir)
    if not os.path.exists(os.path.join(grip_dir, "main.py")):
        subprocess.run(["git", "clone", "--depth", "1", repo_url, grip_dir], check=True)
    return grip_dir


@as_function_node(["symbol", "crystal", "pair_style", "potential", "lammps_bin"])
def GripMaterial(
    grip_dir: str,
    symbol: str = "Cu",
    crystal: Literal["fcc", "bcc", "hcp", "diamond"] = "fcc",
    pair_style: str = "eam/alloy",
    potential: str = "",
    lammps_bin: str = "",
):
    """Element, crystal structure and interatomic potential: the single source.

    ``potential`` is the potential file used as ``pair_coeff * * <file> <symbol>``;
    empty means the Cu EAM file in GRIP's examples.  ``lammps_bin`` empty means
    the ``lmp`` on the PATH.
    """
    import os
    import shutil

    potential = os.path.abspath(
        potential or os.path.join(grip_dir, ".examples", "Cu_210_tilt", "Cu.eam.alloy")
    )
    if not os.path.isfile(potential):
        raise FileNotFoundError(f"Potential file not found: {potential}")
    lammps_bin = lammps_bin or shutil.which("lmp")
    if not lammps_bin:
        raise FileNotFoundError("No LAMMPS binary: set lammps_bin or put `lmp` on PATH")
    return symbol, crystal, pair_style, potential, lammps_bin


@as_function_node(["a", "c", "Ecoh"])
def RelaxBulkLammps(
    symbol: str,
    crystal: str,
    pair_style: str,
    potential: str,
    lammps_bin: str,
):
    """Equilibrium lattice constants and cohesive energy of the potential.

    GRIP needs ``a``, ``c`` (hcp) and ``Ecoh`` of the potential used for the
    sampling.  The cubic (or, for hcp, orthorhombic) bulk cell is relaxed with
    LAMMPS ``fix box/relax``.  ``c`` is ``a`` for cubic crystals.
    """
    import os
    import tempfile

    from ase.build import bulk
    from ase.io import write

    hexagonal = crystal == "hcp"
    atoms = bulk(symbol, crystal, orthorhombic=hexagonal, cubic=not hexagonal)
    relax = "aniso 0.0" if hexagonal else "iso 0.0"
    with tempfile.TemporaryDirectory() as tmp:
        write(
            os.path.join(tmp, "bulk.data"),
            atoms,
            format="lammps-data",
            specorder=[symbol],
        )
        with open(os.path.join(tmp, "in.relax"), "w") as f:
            f.write(f"""units metal
boundary p p p
read_data bulk.data
pair_style {pair_style}
pair_coeff * * {potential} {symbol}
fix relax all box/relax {relax} vmax 0.001
minimize 0 1e-12 10000 100000
unfix relax
fix relax all box/relax {relax} vmax 0.001
minimize 0 1e-12 10000 100000
variable epa equal pe/atoms
print "RESULT ${{epa}} $(lx) $(ly) $(lz)"
""")
        result = run_external(
            [lammps_bin, "-in", "in.relax", "-log", "none"],
            cwd=tmp,
            shell=False,
            label="LAMMPS bulk relaxation",
        )
    line = next(
        (ln for ln in (result.stdout or "").splitlines() if ln.startswith("RESULT")),
        None,
    )
    if result.returncode != 0 or line is None:
        raise RuntimeError(f"LAMMPS bulk relaxation failed:\n{result.stdout[-1500:]}")
    epa, lx, _ly, lz = (float(v) for v in line.split()[1:])
    a, c = round(lx, 4), round(lz if hexagonal else lx, 4)
    return a, c, round(epa, 4)


@as_function_node(["upper_dirs", "lower_dirs", "description"])
def GripGrainBoundaryDirections(options, index: int = 1):
    """Translate a ``GrainBoundaryOptions`` row into GRIP's grain orientations.

    GRIP builds the bicrystal from three orthogonal lattice directions per
    grain, ``[x, y, z]`` with ``z`` the boundary normal and ``x × y = z``.  They
    are derived from the same CSL option ``BuildGrainBoundary`` would build, in
    integer Miller indices (Miller-Bravais for hcp), with the in-plane
    directions ``x`` and ``y`` of equal length in both grains so the two slabs
    are commensurate.  The result is returned as strings (``[[u, v, w], ...]``).
    """
    import json

    option = options.iloc[index]
    R, Lm, normal = option["R"], option["Lm"], option["gb_normal"]
    hexagonal = option["crystalstructure"] == "hcp"
    axis = option["axis"]
    if hexagonal:
        axis = np.array([0.0, 0, 1.0]) if len(axis) == 4 else Lm @ np.asarray(axis)
    axis = np.asarray(axis, dtype=float)

    if option["boundary_type"] == "twist":
        ref = next(v for v in np.eye(3) if np.linalg.norm(np.cross(normal, v)) > 1e-6)
        y = np.cross(normal, ref)
    else:
        y = axis
    lab = [np.cross(y, normal), y, normal]

    def crystal_coords(v):
        # lattice direction of a Cartesian vector, 3-index; 4-index for hcp
        if not hexagonal:
            return v
        u, v_, w = np.linalg.solve(Lm, v)
        return np.array([(2 * u - v_) / 3, (2 * v_ - u) / 3, -(u + v_) / 3, w])

    def integer_vector(v, tol=2e-3, kmax=500):
        v = v / np.abs(v).max()
        for k in range(1, kmax + 1):
            if np.abs(k * v - np.round(k * v)).max() < tol:
                ints = np.round(k * v).astype(int)
                return ints // np.gcd.reduce(ints), k
        raise ValueError("Orientation is not a rational lattice direction")

    lower, upper = [], []
    for i, e in enumerate(lab):
        lo, up = crystal_coords(e), crystal_coords(R.T @ e)
        lo_int, _ = integer_vector(lo)
        scale = lo_int[np.argmax(np.abs(lo))] / lo[np.argmax(np.abs(lo))]
        if i < 2:  # x and y must have the same length in both grains
            up_scaled = up * scale
            for m in range(1, 500):
                if np.abs(m * up_scaled - np.round(m * up_scaled)).max() < 2e-3:
                    break
            else:
                raise ValueError("No commensurate in-plane directions found")
            lower.append([int(x) for x in m * lo_int])
            upper.append([int(x) for x in np.round(m * up_scaled)])
        else:  # the normal needs no common length
            lower.append([int(x) for x in lo_int])
            upper.append([int(x) for x in integer_vector(up)[0]])

    description = (
        f"sigma={option['sigma']} {option['boundary_type']} "
        f"axis={option['axis']} angle={option['angle_deg']:.2f} deg; "
        f"normal lower {lower[2]}, upper {upper[2]}"
    )
    return json.dumps(upper), json.dumps(lower), description


@as_function_node("jobs")
def MakeGripJobs(
    grip_dir: str,
    symbol: str,
    crystal: str,
    pair_style: str,
    potential: str,
    lammps_bin: str,
    a: float,
    c: float,
    Ecoh: float,
    upper_dirs: str,
    lower_dirs: str,
    n_workers: int = 2,
):
    """One job (dict of ``RunGrip`` inputs) per independent GRIP process."""
    shared = {
        "grip_dir": grip_dir,
        "symbol": symbol,
        "crystal": crystal,
        "pair_style": pair_style,
        "potential": potential,
        "lammps_bin": lammps_bin,
        "a": a,
        "c": c,
        "Ecoh": Ecoh,
        "upper_dirs": upper_dirs,
        "lower_dirs": lower_dirs,
    }
    jobs = [{**shared, "worker": i} for i in range(n_workers)]
    return jobs


@as_function_node("worker_dir")
def RunGrip(
    grip_dir: str = "",
    worker: int = 0,
    work_dir: str = "grip_runs/cu_tilt",
    lammps_bin: str = "",
    potential: str = "",
    symbol: str = "Cu",
    crystal: Literal["fcc", "bcc", "hcp", "diamond"] = "fcc",
    a: float = 3.615,
    c: float = 3.615,
    Ecoh: float = -3.54,
    pair_style: str = "eam/alloy",
    upper_dirs: str = "[[2, 1, 0], [0, 0, -1], [-1, 2, 0]]",
    lower_dirs: str = "[[2, -1, 0], [0, 0, -1], [1, 2, 0]]",
    nruns: int = 3,
    Tmin: int = 300,
    Tmax: int = 900,
    MD_min: int = 1000,
    MD_max: int = 10000,
    gb_thick: float = 10.0,
    size_max: str = "[2, 4, 15]",
    max_files: int = 15,
):
    """Run one GRIP process (``main.py``) in its own directory.

    ``nruns`` is the number of sampled structures for this process (0 would
    loop forever, so it is not allowed here).  The orientations
    ``upper_dirs``/``lower_dirs`` are lists of three lattice directions
    ``[x, y, z]`` (``z`` = boundary normal), 4-index for hcp.  The sampled
    structures end up in ``<worker_dir>/best``.
    """
    import json
    import os
    import shutil
    import sys

    import yaml
    from ase.data import atomic_masses, atomic_numbers

    if nruns < 1:
        raise ValueError("nruns must be >= 1 (GRIP would otherwise run forever)")

    worker_dir = os.path.abspath(os.path.join(work_dir, f"worker_{worker}"))
    os.makedirs(worker_dir, exist_ok=True)
    # GRIP copies its LAMMPS input templates from ./simul_files of the cwd
    simul_files = os.path.join(worker_dir, "simul_files")
    if not os.path.exists(simul_files):
        shutil.copytree(os.path.join(grip_dir, "simul_files"), simul_files)

    params = {
        "algo": {
            "dir_struct": "best",
            "dir_calcs": "calc_procs",
            "ngrid": 100,
            "frac_min": 0.0,
            "frac_max": 1.0,
            "gb_gap": 0.3,
            "perturb_u": 0.3,
            "perturb_l": 0.0,
            "gb_thick": gb_thick,
            "pad": 10,
            "vacuum": 1,
            "inter_p": 0.0,
            "inter_s": symbol,
            "inter_n": 2,
            "inter_t": 1.5,
            "inter_u": False,
            "inter_r": True,
            "inter_w": 2,
            "MD_run": 0.95,
            "Tmin": Tmin,
            "Tmax": Tmax,
            "MD_min": MD_min,
            "MD_max": MD_max,
            "var_steps": 2,
            "lammps_bin": lammps_bin,
            "Emult": 2,
            "nruns": nruns,
            "clear_freq": 50,
            "max_files": max_files,
            "max_files_per_n": max_files,  # the code reads this name, the template max_files
        },
        "struct": {
            "user": False,
            "cutoff": 35,
            "write": True,
            "size_min": [1, 1, 1],
            "size_max": json.loads(size_max),
            "reps": 2,
            "upper_dirs": json.loads(upper_dirs),
            "lower_dirs": json.loads(lower_dirs),
            "symbol": symbol,
            "crystal": "dc" if crystal == "diamond" else crystal,
            "mass": float(atomic_masses[atomic_numbers[symbol]]),
            "a": a,
            "c": c,
            "dlat": 0,
            "Ecoh": Ecoh,
            "pair_style": pair_style,
            "pair_coeff": f"* * {potential} {symbol}",
        },
    }
    with open(os.path.join(worker_dir, "params.yaml"), "w") as f:
        yaml.safe_dump(params, f, sort_keys=False)

    result = run_external(
        [sys.executable, os.path.join(grip_dir, "main.py"), "-i", "params.yaml"],
        cwd=worker_dir,
        shell=False,
        label=f"GRIP worker {worker}",
    )
    with open(os.path.join(worker_dir, "grip.log"), "w") as f:
        f.write(result.stdout or "")
        f.write(result.stderr or "")
    if result.returncode != 0:
        raise RuntimeError(
            f"GRIP worker {worker} failed (see {worker_dir}/grip.log):\n"
            f"{(result.stderr or '')[-1500:]}"
        )
    return worker_dir


@as_function_node("table")
def CollectGripResults(worker_dirs: list, emult: float = 2.0):
    """Gather the ``best/`` structures of all workers into one table.

    GRIP names each file ``lammps_<Egb>_<n>_<dx>_<dy>_<rx>_<ry>_<T>_<steps>``;
    ``Egb`` is the grain boundary energy in J/m², ``n`` the fraction of atoms
    kept in the GB plane.  Rows above ``emult`` x the lowest energy are dropped.
    """
    import os

    import pandas as pd

    rows = []
    for d in worker_dirs:
        best = os.path.join(d, "best")
        if not os.path.isdir(best):
            continue
        for name in os.listdir(best):
            parts = name.split("_")
            if parts[0] != "lammps" or len(parts) != 9:
                continue
            egb, n, dx, dy, rx, ry, temp, steps = (float(p) for p in parts[1:])
            rows.append(
                {
                    "n": n,
                    "Egb": egb,
                    "dx": dx,
                    "dy": dy,
                    "rx": int(rx),
                    "ry": int(ry),
                    "T": int(temp),
                    "steps": int(steps),
                    "file": os.path.join(best, name),
                }
            )
    table = pd.DataFrame(
        rows, columns=["n", "Egb", "dx", "dy", "rx", "ry", "T", "steps", "file"]
    )
    if len(table):
        table = table[table.Egb <= emult * table.Egb.min()]
        table = table.sort_values(["Egb", "n"]).reset_index(drop=True)
    return table


@as_function_node("figure")
def PlotGripGCO(table):
    """Grand canonical optimization plot: Egb [J/m²] against the plane fraction n."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.scatter(table["n"], table["Egb"], s=18, c=table["T"], cmap="viridis")
    if len(table):
        low = table.loc[table.groupby("n")["Egb"].idxmin()].sort_values("n")
        ax.plot(low["n"], low["Egb"], "k-", lw=0.8, label="lowest per n")
        ax.legend()
    ax.set_xlabel("[n] (fraction of GB-plane atoms)")
    ax.set_ylabel(r"$E_\mathrm{gb}$ (J/m$^2$)")
    fig.tight_layout()
    return fig


@as_function_node("figure")
def PlotGripGBStructures(
    table,
    symbol: str,
    Ecoh: float,
    n_lowest: int = 4,
    window: float = 10.0,
    min_width: float = 18.0,
    max_excess: float = 0.4,
):
    """Show the ``n_lowest`` lowest-energy GB structures, cropped to the boundary.

    GRIP stores each structure as a LAMMPS dump with the energy of every atom.
    The boundary is located at the peak of the excess energy
    ``E_atom - Ecoh`` along z (the outer 8 Å with the free surfaces are
    ignored); the plot shows the slab within ``window`` Å of it, looking along
    y (the tilt axis), with atoms coloured by excess energy (eV, saturating at
    ``max_excess``).  The cell is repeated in x up to ``min_width`` Å.
    """
    import matplotlib.pyplot as plt
    from ase.data import atomic_numbers, covalent_radii
    from ase.io import read
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Circle

    rows = table.head(n_lowest)
    radius = covalent_radii[atomic_numbers[symbol]]
    fig, axes = plt.subplots(
        1, max(len(rows), 1), figsize=(3.6 * max(len(rows), 1), 4.6), squeeze=False
    )
    mappable = None
    for ax, (_, row) in zip(axes[0], rows.iterrows()):
        atoms = read(row["file"], format="lammps-dump-text")
        excess = atoms.arrays["c_eng"] - Ecoh
        z = atoms.positions[:, 2]
        inner = (z > z.min() + 8) & (z < z.max() - 8)
        bins = np.arange(z[inner].min(), z[inner].max() + 1.0, 1.0)
        profile, edges = np.histogram(z[inner], bins, weights=excess[inner])
        z_gb = 0.5 * (edges[profile.argmax()] + edges[profile.argmax() + 1])

        width = atoms.cell[0, 0]
        reps = max(1, round(min_width / width))
        near = np.abs(z - z_gb) < window
        x = np.concatenate([atoms.positions[near, 0] + i * width for i in range(reps)])
        y = np.tile(atoms.positions[near, 1], reps)
        zz = np.tile(z[near], reps)
        e = np.tile(excess[near], reps)
        order = np.argsort(y)  # atoms nearer the viewer are drawn last
        patches = PatchCollection(
            [Circle((x[i], zz[i] - z_gb), 0.6 * radius) for i in order],
            cmap="YlOrRd",
            edgecolor="0.4",
            linewidth=0.3,
        )
        patches.set_array(np.clip(e[order], 0.0, max_excess))
        patches.set_clim(0.0, max_excess)
        ax.add_collection(patches)
        mappable = patches
        ax.set_xlim(-radius, reps * width)
        ax.set_ylim(-window, window)
        ax.set_aspect("equal")
        ax.axhline(0, color="c", lw=0.5, ls=":")
        ax.set_title(
            f"Egb {row['Egb']:.3f} J/m²\nn={row['n']:.2f}, T={row['T']} K", fontsize=9
        )
        ax.set_xlabel("x (Å)")
    axes[0][0].set_ylabel("z - z_GB (Å)")
    if mappable is not None:
        fig.colorbar(
            mappable, ax=axes[0].tolist(), label="E_atom - Ecoh (eV)", pad=0.02
        )
    return fig


@as_function_node("structure")
def LoadGripStructure(table, symbol: str, index: int = 0):
    """Read row ``index`` of the results table (0 = lowest energy) as ASE ``Atoms``.

    GRIP stores each structure as a LAMMPS dump; the atom type is mapped to
    ``symbol`` and the cell is periodic in x and y only.
    """
    from ase.io import read

    atoms = read(table["file"].iloc[index], format="lammps-dump-text")
    atoms.set_chemical_symbols([symbol] * len(atoms))
    atoms.pbc = (True, True, False)
    return atoms


wf = Workflow("grip_grain_boundary")
wf.storage_enabled = True

wf.grip = FetchGrip()

wf.pool = ThreadPoolExecutor(max_workers=2)

wf.worker = RunGrip()

wf.material = GripMaterial(grip_dir=wf.grip)

wf.bulk = RelaxBulkLammps(
    symbol=wf.material.outputs.symbol,
    crystal=wf.material.outputs.crystal,
    pair_style=wf.material.outputs.pair_style,
    potential=wf.material.outputs.potential,
    lammps_bin=wf.material.outputs.lammps_bin,
)

wf.options = GrainBoundaryOptions(
    sigma=5,
    crystalstructure=wf.material.outputs.crystal,
    a=wf.bulk.outputs.a,
    c=wf.bulk.outputs.c,
)

wf.orientations = GripGrainBoundaryDirections(options=wf.options)

wf.jobs = MakeGripJobs(
    grip_dir=wf.grip,
    symbol=wf.material.outputs.symbol,
    crystal=wf.material.outputs.crystal,
    pair_style=wf.material.outputs.pair_style,
    potential=wf.material.outputs.potential,
    lammps_bin=wf.material.outputs.lammps_bin,
    a=wf.bulk.outputs.a,
    c=wf.bulk.outputs.c,
    Ecoh=wf.bulk.outputs.Ecoh,
    upper_dirs=wf.orientations.outputs.upper_dirs,
    lower_dirs=wf.orientations.outputs.lower_dirs,
)

wf.sampling = Map(
    node=wf.worker,
    input_label="grip_dir,symbol,crystal,pair_style,potential,lammps_bin,a,c,Ecoh,upper_dirs,lower_dirs,worker",
    values=wf.jobs,
    executor=wf.pool,
)

wf.table = CollectGripResults(worker_dirs=wf.sampling, store=True)

wf.plot = PlotGripGCO(table=wf.table)

wf.views = PlotGripGBStructures(
    table=wf.table, symbol=wf.material.outputs.symbol, Ecoh=wf.bulk.outputs.Ecoh
)

wf.selected = LoadGripStructure(
    table=wf.table, symbol=wf.material.outputs.symbol, index=3
)

wf.view3d = Plot3d(structure=wf.selected, view_plane=[0, 1, 0])

wf.PlotCNA = PlotCNA(structure=wf.selected)
