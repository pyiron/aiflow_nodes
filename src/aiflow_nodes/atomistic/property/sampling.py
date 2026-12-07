"""Equilibrium sampling for free-energy perturbation (FEP).

``SelectUncorrelatedSnapshots`` turns an equilibrium MD run into statistically
independent configurations; ``FreeEnergyPerturbation`` turns the energies of a
reference and a target model on those configurations into the free-energy
difference between the two models (e.g. an interatomic potential and DFT).
"""

from typing import Literal

from aiflow.core import as_function_node

from aiflow_nodes.atomistic.calculator.data import OutputCalcMD


@as_function_node
def SelectUncorrelatedSnapshots(
    md_output: OutputCalcMD,
    n_discard: int | None = None,
    n_snapshots: int | None = None,
    group_species: bool = True,
):
    """Statistically independent snapshots from an equilibrium MD run.

    The statistical inefficiency ``g`` of the potential energy is the number of
    frames between independent samples; frames ``g`` apart are kept.  Use it on
    an NPT/NVT run at the temperature of interest (e.g. ``ParseLammpsOutput``),
    not on calphy's switching trajectories, which are out of equilibrium.

    Parameters
    ----------
    md_output : OutputCalcMD
        Parsed MD run.  ``energies_pot`` and the dumped frames must coincide
        (LAMMPS writes both every ``n_print`` steps).
    n_discard : int | None
        Frames to drop as equilibration.  ``None`` applies the marginal
        standard error rule (MSER): the start ``d <= N/2`` minimising
        ``var(E[d:]) / (N - d)``.  Unlike maximising the number of independent
        samples (pymbar's ``detect_equilibration``), it is not fooled by an
        outlying first frame such as the ideal lattice.
    n_snapshots : int | None
        Keep at most this many, evenly spread over the independent ones.
    group_species : bool
        Order the atoms of each snapshot as one block per species (``Ni24Ti24``)
        instead of the order of the simulation cell (``Ni2Ti2Ni2Ti2…`` for a
        repeated 4-atom cell).  Blocks follow the first appearance of each
        species.  The atoms are the same, only listed differently; energies are
        unaffected.

    Returns
    -------
    snapshots : list[Atoms]
        ``atoms.info`` holds ``step``, ``energy_pot`` (eV) and ``temperature`` (K).
    statistical_inefficiency : float
        ``g`` in frames, after the discarded equilibration.
    n_discarded : int
        Frames dropped as equilibration.
    """
    import numpy as np
    from ase import Atoms

    def _statistical_inefficiency(x, mintime: int = 3) -> float:
        """g = 1 + 2 sum_t (1 - t/N) C(t), summed until C(t) first drops to zero
        after ``mintime`` (the estimator of pymbar's ``statistical_inefficiency``)."""
        x = np.asarray(x, dtype=float)
        n = len(x)
        dx = x - x.mean()
        var = dx.var()
        if n < 3 or var == 0:
            return 1.0
        f = np.fft.rfft(dx, 2 * n)
        acov = np.fft.irfft(f * np.conj(f))[:n]
        lags = np.arange(1, n - 1)
        c = acov[1 : n - 1] / (var * (n - lags))
        stop = np.nonzero((c <= 0) & (lags > mintime))[0]
        end = stop[0] if len(stop) else len(lags)
        g = 1.0 + 2.0 * np.sum(c[:end] * (1.0 - lags[:end] / n))
        return max(float(g), 1.0)

    energies = np.asarray(md_output.energies_pot, dtype=float)
    positions = np.asarray(md_output.positions)
    cells = np.asarray(md_output.cells)
    n = len(energies)
    if n == 0 or len(positions) != n or len(cells) != n:
        raise ValueError(
            f"{n} energies but {len(positions)} position and {len(cells)} cell "
            "frames; thermo output and dump must share the same interval."
        )

    if n_discard is None:
        # MSER: the start d <= n/2 minimising var(E[d:]) / (n - d).
        tail_n = np.arange(n, 0, -1)
        tail_sum = np.cumsum(energies[::-1])[::-1]
        tail_sq = np.cumsum((energies - energies.mean())[::-1] ** 2)[::-1]
        tail_mean = tail_sum / tail_n - energies.mean()
        mser = (tail_sq / tail_n - tail_mean**2) / tail_n
        n_discard = int(np.argmin(mser[: n // 2 + 1]))
    n_discarded = int(n_discard)
    statistical_inefficiency = _statistical_inefficiency(energies[n_discarded:])

    m = n - n_discarded
    frames = n_discarded + np.unique(
        np.round(
            np.arange(int(m / statistical_inefficiency)) * statistical_inefficiency
        ).astype(int)
    )
    frames = frames[frames < n]
    if n_snapshots is not None and len(frames) > n_snapshots:
        frames = frames[
            np.round(np.linspace(0, len(frames) - 1, n_snapshots)).astype(int)
        ]

    steps = np.asarray(md_output.steps)
    temperatures = np.asarray(md_output.temperatures)
    species = list(md_output.species)
    order = np.arange(len(species))
    if group_species:
        first = {sym: i for i, sym in reversed(list(enumerate(species)))}
        order = np.argsort([first[sym] for sym in species], kind="stable")
    snapshots = []
    for k in frames:
        atoms = Atoms(
            symbols=[species[i] for i in order],
            positions=positions[k][order],
            cell=cells[k],
            pbc=True,
        )
        atoms.info["step"] = int(steps[k]) if len(steps) == n else int(k)
        atoms.info["energy_pot"] = float(energies[k])
        if len(temperatures) == n:
            atoms.info["temperature"] = float(temperatures[k])
        snapshots.append(atoms)
    return snapshots, statistical_inefficiency, n_discarded


@as_function_node
def CollectEnergies(snapshots: list, table, energy_column: str = "energy"):
    """Pair the sampling-model and target-model energies of the same snapshots.

    Parameters
    ----------
    snapshots : list[Atoms]
        Output of ``SelectUncorrelatedSnapshots``; ``atoms.info["energy_pot"]``
        is the energy of the model that generated them.
    table : pandas.DataFrame
        Target-model energies, one row per snapshot in the same order (e.g.
        ``IterToDataFrame`` over ``StaticEnergy``).
    energy_column : str
        Column of ``table`` holding the target energies.

    Returns
    -------
    e_reference, e_target : list[float]
        Inputs for ``FreeEnergyPerturbation``, in eV.
    """
    if len(table) != len(snapshots):
        raise ValueError(
            f"{len(snapshots)} snapshots but {len(table)} rows in table; "
            "failed evaluations must be resolved before pairing."
        )
    e_reference = [float(a.info["energy_pot"]) for a in snapshots]
    e_target = [float(e) for e in table[energy_column]]
    return e_reference, e_target


@as_function_node
def FreeEnergyPerturbation(
    e_reference: list[float],
    e_target: list[float],
    temperature: float,
    n_bootstrap: int = 200,
    seed: int = 0,
):
    """Free-energy difference between two models by exponential averaging.

    ``ΔG = -kT ln < exp(-(U_target - U_reference) / kT) >_reference`` over
    configurations sampled with the *reference* model (e.g. MEAM snapshots from
    ``SelectUncorrelatedSnapshots``, re-evaluated with DFT).  Energies are
    totals per configuration in eV, on identical cells; with NPT snapshots P·V
    cancels and ΔG is a Gibbs energy difference.  A constant offset between the
    models (per-element reference energies) passes straight into ΔG and cancels
    between phases of the same composition.

    The average is dominated by the rare snapshots with low ``U_target -
    U_reference`` once the spread σ of the difference exceeds ~2 kT.  It grows
    with system size, so check ``sigma_over_kt`` and ``effective_sample_size``;
    ``delta_g_cumulant`` (``<ΔU> - σ²/2kT``) is exact for Gaussian ΔU and a
    useful cross-check.

    Returns
    -------
    delta_g, delta_g_error, delta_g_cumulant : float
        ΔG, its bootstrap standard error, and the second-order cumulant
        estimate, in eV per configuration.
    sigma_over_kt : float
        Spread of ΔU in units of kT.
    effective_sample_size : float
        Kish effective number of snapshots carrying the exponential average.
    """
    import warnings

    import numpy as np

    kb_ev_per_k = 8.617333262e-5  # Boltzmann constant, eV/K
    if temperature is None:
        raise ValueError("temperature (K) is required")
    if np.shape(e_target) != np.shape(e_reference):
        raise ValueError("e_reference and e_target must have the same length")
    du = np.asarray(e_target, dtype=float) - np.asarray(e_reference, dtype=float)
    beta = 1.0 / (kb_ev_per_k * temperature)

    def exp_average(sample):
        x = -beta * (sample - sample.mean())
        top = x.max()
        return sample.mean() - (top + np.log(np.mean(np.exp(x - top)))) / beta

    delta_g = float(exp_average(du))
    rng = np.random.default_rng(seed)
    resampled = [
        exp_average(du[rng.integers(0, len(du), len(du))]) for _ in range(n_bootstrap)
    ]
    delta_g_error = float(np.std(resampled))
    sigma = du.std(ddof=1) if len(du) > 1 else 0.0
    delta_g_cumulant = float(du.mean() - beta * sigma**2 / 2)
    sigma_over_kt = float(beta * sigma)
    w = np.exp(-beta * (du - du.mean()) - np.max(-beta * (du - du.mean())))
    effective_sample_size = float(w.sum() ** 2 / np.sum(w**2))
    if sigma_over_kt > 2.0:
        warnings.warn(
            f"σ(ΔU) = {sigma_over_kt:.1f} kT: the exponential average rests on "
            f"~{effective_sample_size:.0f} of {len(du)} snapshots and is likely "
            "biased.  Use more snapshots, a smaller cell, or a closer reference.",
            stacklevel=2,
        )
    return (
        delta_g,
        delta_g_error,
        delta_g_cumulant,
        sigma_over_kt,
        effective_sample_size,
    )


@as_function_node
def BenchmarkFepModels(
    e_reference: list[float],
    e_vasp: list[float],
    table,
    snapshots: list,
    temperature: float,
    model_column: str = "model",
    energies_column: str = "energies",
):
    """How well does each model stand in for DFT in a free-energy perturbation?

    ``e_reference`` are the energies of the snapshots with the sampling model
    (e.g. MEAM), ``e_vasp`` those of the same snapshots with DFT, and ``table``
    holds, per candidate model, its energies of the same snapshots (e.g. the
    ``IterToDataFrame`` result of a ``GraceEnergies`` sweep).  A constant energy
    offset between a model and DFT cancels between phases of the same
    composition, so it is reported but not penalised; what is scored is the
    configuration-dependent part of ``dU = E_model - E_reference``.

    Returns
    -------
    DataFrame, one row per model, best first (smallest ``rmse_mev_atom``):
    ``offset_mev_atom``
        mean of ``E_model - E_vasp``;
    ``rmse_mev_atom``
        rms of the mean-removed ``E_model - E_vasp``;
    ``pearson_r``
        correlation of ``dU_model`` with ``dU_vasp``;
    ``dg_fluct_error_mev_atom``, ``dg_fluct_error_err``
        difference of the exponential-average fluctuation terms
        ``-kT ln <exp(-(dU - <dU>)/kT)>`` of model and DFT, with bootstrap error;
    ``sigma_over_kt``, ``n_eff``
        overlap of reference and model (spread of ``dU`` in kT, effective
        number of snapshots);
    ``vasp_sigma_over_kt``, ``vasp_n_eff``
        the same for DFT, repeated on every row.
    """
    import numpy as np
    import pandas as pd

    kb_ev_per_k = 8.617333262e-5  # Boltzmann constant, eV/K
    if temperature is None:
        raise ValueError("temperature (K) is required")
    beta = 1.0 / (kb_ev_per_k * temperature)
    ref = np.asarray(e_reference, dtype=float)
    vasp = np.asarray(e_vasp, dtype=float)
    n = len(ref)
    if len(vasp) != n or len(snapshots) != n:
        raise ValueError(
            f"{n} reference energies, {len(vasp)} DFT energies and "
            f"{len(snapshots)} snapshots must have the same length"
        )
    n_atoms = len(snapshots[0])
    to_mev_atom = 1000.0 / n_atoms

    def exp_average(sample):
        x = -beta * (sample - sample.mean())
        top = x.max()
        return sample.mean() - (top + np.log(np.mean(np.exp(x - top)))) / beta

    def fluctuation(sample):
        return exp_average(sample) - sample.mean()

    def overlap(sample):
        x = -beta * (sample - sample.mean())
        w = np.exp(x - x.max())
        sigma_kt = beta * sample.std(ddof=1) if len(sample) > 1 else 0.0
        return float(sigma_kt), float(w.sum() ** 2 / np.sum(w**2))

    du_vasp = vasp - ref
    vasp_sigma, vasp_n_eff = overlap(du_vasp)
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, n, n) for _ in range(200)]

    rows = []
    for model, energies in zip(table[model_column], table[energies_column]):
        e = np.asarray(energies, dtype=float)
        if len(e) != n:
            raise ValueError(f"{model}: {len(e)} energies for {n} snapshots")
        du_model = e - ref
        residual = e - vasp
        centred = residual - residual.mean()
        both_vary = du_model.std() > 0 and du_vasp.std() > 0
        pearson_r = float(np.corrcoef(du_model, du_vasp)[0, 1]) if both_vary else np.nan
        error = fluctuation(du_model) - fluctuation(du_vasp)
        resampled = [fluctuation(du_model[i]) - fluctuation(du_vasp[i]) for i in draws]
        sigma, n_eff = overlap(du_model)
        rows.append(
            {
                "model": model,
                "offset_mev_atom": float(residual.mean() * to_mev_atom),
                "rmse_mev_atom": float(np.sqrt(np.mean(centred**2)) * to_mev_atom),
                "pearson_r": pearson_r,
                "dg_fluct_error_mev_atom": float(error * to_mev_atom),
                "dg_fluct_error_err": float(np.std(resampled) * to_mev_atom),
                "sigma_over_kt": sigma,
                "n_eff": n_eff,
                "vasp_sigma_over_kt": vasp_sigma,
                "vasp_n_eff": vasp_n_eff,
            }
        )
    benchmark = pd.DataFrame(rows).sort_values("rmse_mev_atom").reset_index(drop=True)
    return benchmark


@as_function_node("fig")
def PlotFepModelBenchmark(table):
    """Bar charts of a ``BenchmarkFepModels`` table, best model at the top.

    Four panels share the model axis: the rms error of the configuration
    dependence against DFT (the ranking), the correlation of ``dU`` with DFT's,
    the error of the free-energy fluctuation term with its bootstrap error, and
    the constant offset to DFT (information only).  The text below names the
    best model and warns when DFT's own perturbation is poorly sampled, since the
    free-energy comparison then rests on a few snapshots while the energy
    comparison stays informative.
    """
    import textwrap

    import numpy as np
    from matplotlib import pyplot as plt

    df = table.sort_values("rmse_mev_atom").reset_index(drop=True)
    n_models = len(df)
    y = np.arange(n_models)[::-1]
    fig, axes = plt.subplots(
        1, 4, figsize=(16, max(4.5, 0.4 * n_models + 2.5)), sharey=True
    )
    panels = (
        ("rmse_mev_atom", None, "RMSE of E_model - E_VASP, offset removed (meV/atom)"),
        ("pearson_r", None, "correlation of dU with dU_VASP"),
        (
            "dg_fluct_error_mev_atom",
            "dg_fluct_error_err",
            "free-energy fluctuation term error (meV/atom)",
        ),
        ("offset_mev_atom", None, "offset to VASP (meV/atom)"),
    )
    for ax, (column, error, label) in zip(axes, panels):
        ax.barh(
            y,
            df[column],
            xerr=df[error] if error else None,
            color="tab:blue" if column != "offset_mev_atom" else "tab:gray",
        )
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel(label, fontsize=8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(df["model"], fontsize=8)
    axes[1].set_xlim(min(0.0, float(np.nanmin(df["pearson_r"]))) - 0.05, 1.0)

    best = df.iloc[0]
    lines = [
        f"Best by configuration dependence: {best['model']} "
        f"(RMSE {best['rmse_mev_atom']:.2f} meV/atom, r = {best['pearson_r']:.3f}, "
        f"free-energy fluctuation error {best['dg_fluct_error_mev_atom']:.2f} "
        f"+- {best['dg_fluct_error_err']:.2f} meV/atom)."
    ]
    vasp_sigma = float(best["vasp_sigma_over_kt"])
    vasp_n_eff = float(best["vasp_n_eff"])
    if vasp_sigma > 2.0 or vasp_n_eff < 10:
        lines.append(
            f"The VASP perturbation itself is poorly sampled (sigma(dU) = "
            f"{vasp_sigma:.1f} kT, N_eff = {vasp_n_eff:.1f}): the free-energy "
            "column rests on a few snapshots, rely on RMSE and correlation."
        )
    lines.append(
        "The offset to VASP is a constant and cancels between phases of the same "
        "composition; it is not part of the ranking."
    )
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.text(
        0.02,
        0.12,
        "\n".join(textwrap.fill(f"- {line}", 150) for line in lines),
        fontsize=9,
        va="top",
    )
    return fig


@as_function_node("seeds")
def ReplicaSeeds(n_replicas: int = 10, first_seed: int = 0):
    """Consecutive integer seeds, the values to sweep for independent replicas."""
    seeds = list(range(first_seed, first_seed + n_replicas))
    return seeds


@as_function_node
def CombineReplicas(
    table, snapshots_column: str = "snapshots", trace_column: str = "trace"
):
    """Merge the per-replica results of a ``GraceNPTSnapshots`` seed sweep.

    Parameters
    ----------
    table : DataFrame
        ``IterToDataFrame`` result with one row per replica.

    Returns
    -------
    snapshots : list[Atoms]
        All snapshots in replica order; ``atoms.info["replica"]`` is the row.
    trace : DataFrame
        The replicas' traces (dicts of columns or DataFrames), concatenated.
    """
    import pandas as pd

    snapshots = []
    for replica, replica_snapshots in enumerate(table[snapshots_column]):
        for atoms in replica_snapshots:
            atoms.info["replica"] = replica
            snapshots.append(atoms)
    trace = pd.concat([pd.DataFrame(t) for t in table[trace_column]], ignore_index=True)
    return snapshots, trace


@as_function_node(["dg_mev_atom", "dg_error_mev_atom"])
def FepPerAtom(delta_g: float, delta_g_error: float, snapshots: list):
    """A ``FreeEnergyPerturbation`` result per atom, in meV/atom.

    Cells of different phases have different atom counts, so only the per-atom
    values can be compared.
    """
    n_atoms = len(snapshots[0])
    dg_mev_atom = 1000.0 * delta_g / n_atoms
    dg_error_mev_atom = 1000.0 * delta_g_error / n_atoms
    return dg_mev_atom, dg_error_mev_atom


@as_function_node("fig")
def PlotSamplingTrace(
    trace,
    n_equilibration: int = 2000,
    angle_tolerance: float = 3.0,
    shape_tolerance: float = 0.05,
):
    """Did the replicas equilibrate, and did the structure stay what it was?

    Four panels against the MD step, every replica a line: potential energy and
    volume per atom, then the cell lengths and the cell angles (mean over the
    replicas with their spread).  The dashed line is the end of the
    equilibration.  The text below reports the spread of the replicas' mean
    energy after equilibration, and warns when the cell angles moved by more than
    ``angle_tolerance`` degrees or a length ratio b/a, c/a by more than
    ``shape_tolerance`` since the start, which suggests a phase transformation
    (B2 is mechanically unstable at low temperature).
    """
    import textwrap

    from matplotlib import pyplot as plt

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(11, 9))
    for seed, group in trace.groupby("seed"):
        ax1.plot(group["step"], 1000 * group["epot_per_atom"], lw=0.8)
        ax2.plot(group["step"], group["volume_per_atom"], lw=0.8)
    ax1.set_ylabel("potential energy per atom (meV, shifted)")
    ax1.set_yticks([])
    ax2.set_ylabel("volume per atom (A^3)")
    for ax in (ax1, ax2):
        ax.axvline(n_equilibration, color="k", ls="--", lw=1)
        ax.set_xlabel("MD step")

    by_step = trace.groupby("step")
    for column, colour in (("a", "tab:blue"), ("b", "tab:orange"), ("c", "tab:green")):
        mean, std = by_step[column].mean(), by_step[column].std().fillna(0.0)
        ax3.plot(mean.index, mean, color=colour, label=column)
        ax3.fill_between(mean.index, mean - std, mean + std, color=colour, alpha=0.25)
    for column, colour in (
        ("alpha", "tab:blue"),
        ("beta", "tab:orange"),
        ("gamma", "tab:green"),
    ):
        mean, std = by_step[column].mean(), by_step[column].std().fillna(0.0)
        ax4.plot(mean.index, mean, color=colour, label=column)
        ax4.fill_between(mean.index, mean - std, mean + std, color=colour, alpha=0.25)
    ax3.set_ylabel("cell length (A)")
    ax4.set_ylabel("cell angle (deg)")
    for ax in (ax3, ax4):
        ax.axvline(n_equilibration, color="k", ls="--", lw=1)
        ax.set_xlabel("MD step")
        ax.legend()

    lines = []
    after = trace[trace["step"] >= n_equilibration]
    if after["seed"].nunique() > 1:
        per_replica = after.groupby("seed")["epot_per_atom"].mean()
        lines.append(
            f"{trace['seed'].nunique()} replicas; after equilibration their mean "
            f"energies differ by {1000 * per_replica.std():.2f} meV/atom (standard "
            "deviation)."
        )
    first, last = by_step.mean(numeric_only=True).iloc[[0, -1]].to_dict("records")
    angle_change = max(abs(last[k] - first[k]) for k in ("alpha", "beta", "gamma"))
    ratio_change = max(
        abs(last["b"] / last["a"] - first["b"] / first["a"]),
        abs(last["c"] / last["a"] - first["c"] / first["a"]),
    )
    if angle_change > angle_tolerance or ratio_change > shape_tolerance:
        lines.append(
            f"WARNING: the cell changed shape since the start (largest angle change "
            f"{angle_change:.1f} deg, largest change of b/a or c/a {ratio_change:.2f}); "
            "the structure may have transformed, so this ensemble may not be the "
            "intended phase."
        )
    else:
        lines.append(
            f"The cell kept its shape (largest angle change {angle_change:.1f} deg, "
            f"largest change of b/a or c/a {ratio_change:.2f})."
        )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.text(
        0.02,
        0.08,
        "\n".join(textwrap.fill(f"- {line}", 130) for line in lines),
        fontsize=9,
        va="top",
    )
    return fig


@as_function_node
def ConvergenceGrid(
    snapshots: list,
    energy_cutoffs: list[float] = [400.0, 500.0, 600.0],  # noqa: B006  # never mutated
    kpoints_list: list[str] = ["2 2 2", "3 3 3", "4 4 4"],  # noqa: B006  # never mutated
    base_energy_cutoff: float = 500.0,
    base_kpoints: str = "3 3 3",
    n_configs: int = 3,
    mode: Literal["separate", "energy_cutoff", "kpoints", "full"] = "separate",
):
    """Sweep values for a DFT convergence check on a few MD snapshots.

    Picks ``n_configs`` snapshots evenly spread over *snapshots* and pairs each
    with settings chosen by ``mode``:

    ``"separate"``
        One parameter at a time: the energy-cutoff series at ``base_kpoints``
        and the k-mesh series at ``base_energy_cutoff``; the base setting
        appears once.  ``a + b - 1`` settings instead of ``a * b``.
    ``"energy_cutoff"`` / ``"kpoints"``
        Only that series, at the base value of the other.  Use one after the
        other: converge the cutoff first, then set ``base_energy_cutoff`` to the
        result and run ``"kpoints"``.
    ``"full"``
        Every combination of the two lists (``a * b`` settings).

    The base values only anchor the *other* series: ``base_kpoints`` fixes the
    k-mesh of the cutoff series and ``base_energy_cutoff`` the cutoff of the
    k-mesh series.  So changing ``base_energy_cutoff`` leaves the cutoff series
    (the first entries of each snapshot) untouched and moves only the k-mesh
    series, and in ``"energy_cutoff"`` mode it matters only if it adds a cutoff
    not in ``energy_cutoffs``.

    Feed the result to
    ``IterToDataFrame`` with ``input_label="structure,energy_cutoff,kpoints"``
    and the DataFrame to ``PlotDftConvergence``.

    Returns
    -------
    grid : list[tuple[Atoms, float, str]]
        One ``(structure, energy_cutoff, kpoints)`` per calculation.
    """
    import numpy as np

    if not 1 <= n_configs <= len(snapshots):
        raise ValueError(f"n_configs must be in 1..{len(snapshots)}, got {n_configs}")
    picks = np.unique(
        np.round(np.linspace(0, len(snapshots) - 1, n_configs)).astype(int)
    )
    base_e = float(base_energy_cutoff)
    if mode == "full":
        settings = [(float(e), k) for e in energy_cutoffs for k in kpoints_list]
    elif mode in ("separate", "energy_cutoff", "kpoints"):
        settings = []
        if mode != "kpoints":
            settings += [(float(e), base_kpoints) for e in energy_cutoffs]
        if mode != "energy_cutoff":
            settings += [(base_e, k) for k in kpoints_list]
        settings.append((base_e, base_kpoints))
    else:
        raise ValueError(f"unknown mode {mode!r}")
    settings = list(dict.fromkeys(settings))  # drop repeats, keep order
    grid = [(snapshots[i], e, k) for i in picks for e, k in settings]
    return grid


@as_function_node("fig")
def PlotDftConvergence(
    table,
    energy_column: str = "energy_last",
    base_energy_cutoff: float | None = None,
    base_kpoints: str | None = None,
    tolerance_mev_per_atom: float = 1.0,
):
    """Does the DFT setting change how ΔE = E_DFT - E_reference varies across snapshots?

    ``table`` is the ``IterToDataFrame`` result of a ``ConvergenceGrid`` sweep
    (columns ``structure``, ``energy_cutoff``, ``kpoints`` and *energy_column*);
    the reference energy of each snapshot is ``atoms.info["energy_pot"]``.  For
    a free-energy perturbation only the *differences of ΔE between snapshots*
    matter (a constant offset cancels), so each setting's ΔE is shifted by its
    mean over the snapshots.  Two panels, energy cutoff at the base k-mesh and
    k-mesh at the base cutoff, show those shifted ΔE per snapshot.  A setting
    counts as converged when its shifted ΔE agrees with that of the most
    expensive setting in the series to within ``tolerance_mev_per_atom``.

    ``base_energy_cutoff`` / ``base_kpoints`` default to the most frequent value
    in the table.
    """
    import textwrap

    import numpy as np
    import pandas as pd
    from matplotlib import pyplot as plt

    df = pd.DataFrame(table).copy()
    df["n_atoms"] = [len(a) for a in df["structure"]]
    df["e_ref"] = [float(a.info["energy_pot"]) for a in df["structure"]]
    df["snapshot"] = [int(a.info.get("step", i)) for i, a in enumerate(df["structure"])]
    df["delta_e"] = (df[energy_column].astype(float) - df["e_ref"]) / df["n_atoms"]
    if base_energy_cutoff is None:
        base_energy_cutoff = df["energy_cutoff"].mode().iloc[0]
    if base_kpoints is None:
        base_kpoints = df["kpoints"].mode().iloc[0]

    def series(frame, key):
        # shifted ΔE (meV/atom): setting -> {snapshot: value}
        frame = frame.copy()
        frame["shifted"] = 1000.0 * (
            frame["delta_e"] - frame.groupby(key)["delta_e"].transform("mean")
        )
        return frame

    cut = series(df[df["kpoints"] == base_kpoints], "energy_cutoff")
    kpt = series(df[df["energy_cutoff"] == base_energy_cutoff], "kpoints")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
    lines, worst = [], 0.0
    for ax, frame, key, title in (
        (ax1, cut, "energy_cutoff", f"Energy cutoff (k-mesh {base_kpoints})"),
        (ax2, kpt, "kpoints", f"k-mesh (cutoff {base_energy_cutoff:g} eV)"),
    ):
        if key == "energy_cutoff":
            order = sorted(frame[key].unique())
        else:
            order = sorted(
                frame[key].unique(),
                key=lambda k: np.prod([float(x) for x in k.split()]),
            )
        if len(order) < 2:
            ax.text(
                0.5,
                0.5,
                f"{key.replace('_', ' ')} not scanned",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title(title)
            continue
        position = {v: i for i, v in enumerate(order)}
        for snap, grp in frame.groupby("snapshot"):
            grp = grp.sort_values(key, key=lambda col: col.map(position))
            ax.plot(
                grp[key].map(position), grp["shifted"], "o-", label=f"snapshot {snap}"
            )
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([str(v) for v in order])
        ax.set_xlabel(key.replace("_", " "))
        ax.set_ylabel("ΔE - <ΔE> over snapshots (meV/atom)")
        ax.set_title(title)
        ax.axhline(0, color="k", lw=0.5)
        ax.legend(fontsize=8)
        best = order[-1]
        ref = frame[frame[key] == best].set_index("snapshot")["shifted"]
        dev = frame.assign(dev=lambda f: (f["shifted"] - f["snapshot"].map(ref)).abs())
        per_setting = dev.groupby(key)["dev"].max()
        for value in order[:-1]:
            if per_setting[value] > tolerance_mev_per_atom:
                lines.append(
                    f"{key} = {value}: ΔE pattern differs from {best} by "
                    f"{per_setting[value]:.2f} meV/atom (> {tolerance_mev_per_atom:g})."
                )
        worst = max(worst, per_setting.iloc[:-1].max())

    converged = not lines
    status = "CONVERGED" if converged else "NOT CONVERGED"
    if converged:
        lines = [
            f"All settings agree with the most expensive one within "
            f"{tolerance_mev_per_atom:g} meV/atom (largest deviation {worst:.2f}); "
            "the cheapest setting in the table is sufficient for the FEP."
        ]
    else:
        lines.append(
            "Use the cheapest setting that agrees with the most expensive one, or "
            "extend the series (higher cutoff, denser k-mesh) and re-check."
        )
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.text(
        0.02,
        0.185,
        f"DFT convergence: {status}",
        color="green" if converged else "red",
        weight="bold",
        fontsize=13,
        va="top",
    )
    fig.text(
        0.02,
        0.15,
        "\n".join(textwrap.fill(f"• {line}", 120) for line in lines),
        fontsize=9,
        va="top",
    )
    return fig


@as_function_node("fig")
def PlotFepDiagnostics(
    e_reference: list[float],
    e_target: list[float],
    temperature: float,
):
    """Four panels for judging whether a ``FreeEnergyPerturbation`` is trustworthy.

    1. *Energy correlation*: ``U_target`` against ``U_reference`` per snapshot,
       both shifted by their means.  A tight line of slope ~1 means the models
       agree on which configurations are low in energy, so the perturbation is
       small and well-behaved.
    2. *ΔU distribution* ``(ΔU - <ΔU>) / kT`` with the Gaussian of the same
       width, and the snapshots' exponential weights as a stem plot.  If a
       single stem towers over the rest, the average rests on that snapshot.
    3. *Convergence*: ΔG from the first *n* snapshots, with the second-cumulant
       estimate for comparison.  It should flatten; a downward staircase means
       the tail of the distribution is still being discovered.
    4. *ΔU along the trajectory*: ΔU against snapshot index, which is time order.
       Outliers or a drift at the start mean the MD was not equilibrated, and
       the first snapshots should be discarded (raise ``n_discard`` in
       ``SelectUncorrelatedSnapshots``).
    """
    import textwrap

    import numpy as np
    from matplotlib import pyplot as plt

    kb_ev_per_k = 8.617333262e-5  # Boltzmann constant, eV/K
    if temperature is None:
        raise ValueError("temperature (K) is required")

    def _fep_report(du, beta):
        """Verdict and advice on a FEP run from the energy differences ``du`` (eV).

        Returns ``(status, lines)`` with ``status`` one of ``"CONVERGED"``,
        ``"MARGINAL"`` or ``"FAILED"``.  ``FAILED``: σ(ΔU) > 2 kT or fewer than 10
        effective snapshots, where the exponential average is dominated by the rare
        lowest-ΔU snapshots and is biased.  ``MARGINAL``: the estimate is usable but
        one of the cross-checks (cumulant agreement, flat running estimate,
        equilibration) is off.
        """
        du = np.asarray(du, dtype=float)
        n = len(du)
        sigma_kt = beta * du.std(ddof=1) if n > 1 else 0.0
        w = np.exp(-beta * (du - du.mean()) - np.max(-beta * (du - du.mean())))
        n_eff = w.sum() ** 2 / np.sum(w**2)

        def exp_average(sample):
            y = -beta * (sample - sample.mean())
            top = y.max()
            return sample.mean() - (top + np.log(np.mean(np.exp(y - top)))) / beta

        dg = exp_average(du)
        cumulant = du.mean() - beta * du.std(ddof=1) ** 2 / 2 if n > 1 else dg
        gap_kt = abs(dg - cumulant) * beta
        k = max(3, n // 10)
        head, tail = du[:k], du[k:]
        equilibrated = len(tail) < 3 or abs(head.mean() - tail.mean()) <= 3 * np.sqrt(
            head.var(ddof=1) / k + tail.var(ddof=1) / len(tail)
        )
        third = max(2, n // 3)
        drift_kt = (
            abs(exp_average(du) - exp_average(du[:-third])) * beta if n > third else 0.0
        )

        failed = sigma_kt > 2.0 or n_eff < 10
        flags = []
        if failed:
            flags.append(
                f"σ(ΔU) = {sigma_kt:.1f} kT and N_eff = {n_eff:.1f} of {n}: the "
                "exponential average rests on a handful of snapshots and is biased."
            )
        if gap_kt > 1.0:
            flags.append(
                f"Exponential and cumulant estimates differ by {gap_kt:.1f} kT "
                "(they agree when the sampling is adequate)."
            )
        if drift_kt > 0.5:
            flags.append(
                f"Running ΔG still moved {drift_kt:.1f} kT over the last third of the "
                "snapshots."
            )
        if not equilibrated:
            flags.append(
                "The first snapshots differ significantly from the rest: the MD "
                "looks under-equilibrated."
            )

        status = "FAILED" if failed else ("MARGINAL" if flags else "CONVERGED")
        advice = []
        if failed:
            advice.append(
                "Do not use ΔG. Use a smaller cell (σ grows as √N), a closer "
                "reference, or split the path into λ-windows; more snapshots alone "
                "will not fix poor overlap."
            )
        if not equilibrated:
            advice.append(
                "Discard the early snapshots (raise n_discard) or run longer."
            )
        if (gap_kt > 1.0 or drift_kt > 0.5) and not failed:
            advice.append("Add more uncorrelated snapshots and re-check convergence.")
        if status == "CONVERGED":
            advice.append(
                f"ΔG = {dg:.3f} eV per cell (σ(ΔU) = {sigma_kt:.1f} kT, N_eff = "
                f"{n_eff:.0f}). A constant energy offset between the models is "
                "included; it cancels between phases of the same composition."
            )
        return status, flags + advice

    ref = np.asarray(e_reference, dtype=float)
    tgt = np.asarray(e_target, dtype=float)
    if ref.shape != tgt.shape:
        raise ValueError("e_reference and e_target must have the same length")
    du = tgt - ref
    beta = 1.0 / (kb_ev_per_k * temperature)
    x = -beta * (du - du.mean())
    weights = np.exp(x - x.max())
    weights /= weights.sum()

    def exp_average(sample):
        y = -beta * (sample - sample.mean())
        top = y.max()
        return sample.mean() - (top + np.log(np.mean(np.exp(y - top)))) / beta

    n = np.arange(1, len(du) + 1)
    running = np.array([exp_average(du[:k]) for k in n])
    running_cumulant = np.array(
        [
            du[:k].mean() - beta * du[:k].std(ddof=1) ** 2 / 2 if k > 1 else np.nan
            for k in n
        ]
    )

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(11, 10))

    ax1.scatter(ref - ref.mean(), tgt - tgt.mean(), s=12)
    lim = np.array(
        [
            min(ref.min() - ref.mean(), tgt.min() - tgt.mean()),
            max(ref.max() - ref.mean(), tgt.max() - tgt.mean()),
        ]
    )
    ax1.plot(lim, lim, "k--", lw=1, label="slope 1")
    ax1.set_xlabel("U_reference - <U_reference> (eV)")
    ax1.set_ylabel("U_target - <U_target> (eV)")
    ax1.set_title("Energy correlation")
    ax1.legend()

    z = (du - du.mean()) * beta
    ax2.hist(
        z,
        bins=min(30, max(5, len(z) // 3)),
        density=True,
        alpha=0.6,
        label="ΔU histogram",
    )
    sigma = z.std(ddof=1) if len(z) > 1 else 1.0
    grid = np.linspace(z.min(), z.max(), 200)
    ax2.plot(
        grid,
        np.exp(-(grid**2) / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi)),
        "k-",
        label=f"Gaussian, σ = {sigma:.1f} kT",
    )
    ax2.set_xlabel("(ΔU - <ΔU>) / kT")
    ax2.set_ylabel("density")
    ax2b = ax2.twinx()
    ax2b.vlines(z, 0, weights, color="r", lw=1.5, label="exp. weight")
    ax2b.set_ylabel("normalised weight exp(-ΔU/kT)", color="r")
    ax2b.set_ylim(0, 1)
    ax2.set_title(f"ΔU spread, effective N = {1 / np.sum(weights**2):.1f}")
    ax2.legend(loc="upper left")

    ax3.plot(n, running, label="exponential average")
    ax3.plot(n, running_cumulant, label="2nd cumulant")
    ax3.set_xlabel("number of snapshots")
    ax3.set_ylabel("ΔG (eV per cell)")
    ax3.set_title("Convergence")
    ax3.legend()

    ax4.plot(n - 1, du, "o-", ms=4, lw=0.8)
    ax4.axhline(du.mean(), color="k", ls="--", lw=1, label="mean")
    ax4.set_xlabel("snapshot index (time order)")
    ax4.set_ylabel("ΔU = U_target - U_reference (eV)")
    ax4.set_title("ΔU along the trajectory")
    ax4.legend()

    status, lines = _fep_report(du, beta)
    colour = {"CONVERGED": "green", "MARGINAL": "darkorange", "FAILED": "red"}[status]
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.text(
        0.02,
        0.185,
        f"FEP verdict: {status}",
        color=colour,
        weight="bold",
        fontsize=13,
        va="top",
    )
    fig.text(
        0.02,
        0.15,
        "\n".join(textwrap.fill(f"• {line}", 120) for line in lines),
        fontsize=9,
        va="top",
    )
    return fig
