import unittest
import warnings

import numpy as np
import pandas as pd
from ase import Atoms

from aiflow_nodes.atomistic.calculator.data import OutputCalcMD
from aiflow_nodes.atomistic.property.sampling import (
    BenchmarkFepModels,
    CollectEnergies,
    CombineReplicas,
    ConvergenceGrid,
    FepPerAtom,
    FreeEnergyPerturbation,
    PlotDftConvergence,
    PlotFepDiagnostics,
    PlotFepModelBenchmark,
    PlotSamplingTrace,
    ReplicaSeeds,
    SelectUncorrelatedSnapshots,
)

KB = 8.617333262e-5  # eV/K


def _ar1(n, phi, seed=0, sigma=1.0):
    """AR(1) series x_t = phi x_{t-1} + noise; its statistical inefficiency
    is (1 + phi) / (1 - phi)."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(scale=sigma, size=n)
    x = np.empty(n)
    x[0] = noise[0] / np.sqrt(1 - phi**2)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + noise[i]
    return x


def _md_output(energies):
    """An OutputCalcMD for a 2-atom trajectory whose frame k is tagged by k."""
    n = len(energies)
    out = OutputCalcMD.pure_dataclass()
    out.energies_pot = np.asarray(energies)
    out.steps = np.arange(n) * 10
    out.temperatures = np.full(n, 300.0)
    out.species = ["Ni", "Ti"]
    out.positions = np.zeros((n, 2, 3))
    out.positions[:, 1, 0] = np.arange(n) * 1e-4
    out.cells = np.repeat(np.eye(3)[None] * 3.0, n, axis=0)
    out.cells[:, 0, 1] = np.arange(n) * 1e-5
    return out


def _select(md_output, **kwargs):
    # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
    return SelectUncorrelatedSnapshots().func(md_output=md_output, **kwargs)


class TestSelectUncorrelatedSnapshots(unittest.TestCase):
    def test_statistical_inefficiency_of_an_ar1_series(self):
        phi = 0.9
        snapshots, g, _ = _select(_md_output(_ar1(50_000, phi)), n_discard=0)
        self.assertAlmostEqual(g, (1 + phi) / (1 - phi), delta=0.2 * 19)
        frames = [a.info["step"] // 10 for a in snapshots]
        self.assertGreaterEqual(min(np.diff(frames)), int(g))

    def test_uncorrelated_series_keeps_every_frame(self):
        energies = np.random.default_rng(1).normal(size=2000)
        snapshots, g, _ = _select(_md_output(energies), n_discard=0)
        self.assertLess(g, 1.3)
        self.assertGreater(len(snapshots), 1500)

    def test_detects_and_drops_the_equilibration_transient(self):
        t = np.arange(20_000)
        energies = _ar1(len(t), 0.5) + 50.0 * np.exp(-t / 300.0)
        snapshots, _, n_discarded = _select(_md_output(energies))
        self.assertGreater(n_discarded, 900)
        self.assertLess(n_discarded, 10_000)
        self.assertGreaterEqual(
            min(a.info["step"] for a in snapshots), 10 * n_discarded
        )

    def test_an_outlying_first_frame_is_discarded(self):
        """MD starts from the ideal lattice: frame 0 is far below the rest, and
        a short relaxation follows.  Neither may end up among the snapshots."""
        energies = _ar1(200, 0.6, seed=7)
        energies[0] -= 9.0 * energies.std()
        energies[1:12] += 3.0 * energies.std()
        _, _, n_discarded = _select(_md_output(energies))
        self.assertGreaterEqual(n_discarded, 12)

    def test_explicit_n_discard_is_honoured(self):
        energies = np.random.default_rng(2).normal(size=1000)
        snapshots, _, n_discarded = _select(_md_output(energies), n_discard=400)
        self.assertEqual(n_discarded, 400)
        self.assertEqual(snapshots[0].info["step"], 4000)

    def test_snapshots_carry_the_frame_they_came_from(self):
        energies = np.random.default_rng(3).normal(size=500)
        md = _md_output(energies)
        snapshots, _, _ = _select(md, n_discard=0)
        for atoms in snapshots:
            k = atoms.info["step"] // 10
            self.assertEqual(atoms.get_chemical_symbols(), ["Ni", "Ti"])
            np.testing.assert_allclose(atoms.positions, md.positions[k])
            np.testing.assert_allclose(atoms.cell[:], md.cells[k])
            self.assertEqual(atoms.info["energy_pot"], energies[k])
            self.assertEqual(atoms.info["temperature"], 300.0)

    def test_n_snapshots_caps_the_selection_evenly(self):
        energies = np.random.default_rng(4).normal(size=2000)
        snapshots, _, _ = _select(_md_output(energies), n_discard=0, n_snapshots=10)
        self.assertEqual(len(snapshots), 10)
        frames = [a.info["step"] // 10 for a in snapshots]
        self.assertGreater(frames[-1], 1800)

    def test_mismatched_energy_and_frame_counts_raise(self):
        md = _md_output(np.zeros(100))
        md.energies_pot = np.zeros(99)
        with self.assertRaises(ValueError):
            _select(md)


def _fep(e_ref, e_target, temperature, **kwargs):
    # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
    return FreeEnergyPerturbation().func(
        e_reference=e_ref, e_target=e_target, temperature=temperature, **kwargs
    )


class TestFreeEnergyPerturbation(unittest.TestCase):
    def test_gaussian_energy_difference_matches_second_cumulant(self):
        temperature = 300.0
        kt = KB * temperature
        rng = np.random.default_rng(5)
        e_ref = rng.normal(scale=10.0, size=200_000)
        # A large constant offset, as between MEAM and DFT, must not overflow.
        du = 1000.0 + rng.normal(scale=0.5 * kt, size=e_ref.size)
        dg, err, dg_cumulant, sigma_kt, ess = _fep(e_ref, e_ref + du, temperature)
        exact = 1000.0 - (0.5 * kt) ** 2 / (2 * kt)
        self.assertAlmostEqual(dg, exact, delta=5 * err + 1e-6)
        self.assertAlmostEqual(dg_cumulant, exact, delta=5 * err + 1e-6)
        self.assertAlmostEqual(sigma_kt, 0.5, delta=0.01)
        self.assertGreater(ess, 0.5 * e_ref.size)

    def test_constant_energy_difference_is_exact(self):
        e_ref = np.linspace(0.0, 1.0, 50)
        dg, err, dg_cumulant, sigma_kt, ess = _fep(e_ref, e_ref - 2.5, 500.0)
        self.assertAlmostEqual(dg, -2.5, places=12)
        self.assertAlmostEqual(dg_cumulant, -2.5, places=12)
        self.assertAlmostEqual(err, 0.0, places=12)
        self.assertAlmostEqual(sigma_kt, 0.0, places=12)
        self.assertAlmostEqual(ess, 50.0)

    def test_warns_when_the_energy_difference_spread_is_large(self):
        kt = KB * 300.0
        e_ref = np.zeros(500)
        du = np.random.default_rng(6).normal(scale=4 * kt, size=500)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _fep(e_ref, du, 300.0)
        self.assertTrue(any("kT" in str(w.message) for w in caught))

    def test_mismatched_lengths_raise(self):
        with self.assertRaises(ValueError):
            _fep([0.0, 1.0], [0.0], 300.0)


class TestGroupSpecies(unittest.TestCase):
    def test_atoms_are_grouped_by_species_with_matching_positions(self):
        md = _md_output(np.linspace(0, 1, 20))
        md.species = ["Ti", "Ni"]
        grouped = _select(md, n_snapshots=2)[0][0]
        self.assertEqual(grouped.get_chemical_symbols(), ["Ti", "Ni"])

    def test_interleaved_cell_becomes_blocks(self):
        n = 6
        md = _md_output(np.linspace(0, 1, 20))
        md.positions = np.tile(np.arange(n * 3, dtype=float).reshape(n, 3), (20, 1, 1))
        md.species = ["Ni", "Ni", "Ti", "Ti", "Ni", "Ti"]
        snap = _select(md, n_snapshots=2)[0][0]
        self.assertEqual(snap.get_chemical_symbols(), ["Ni"] * 3 + ["Ti"] * 3)
        self.assertEqual(
            snap.positions[:, 0].tolist(), [0.0, 3.0, 12.0, 6.0, 9.0, 15.0]
        )
        ungrouped = _select(md, n_snapshots=2, group_species=False)[0][0]
        self.assertEqual(ungrouped.get_chemical_symbols(), md.species)


class TestCollectEnergies(unittest.TestCase):
    @staticmethod
    def _snapshots(energies):
        out = []
        for e in energies:
            atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]])
            atoms.info["energy_pot"] = e
            out.append(atoms)
        return out

    def test_pairs_reference_and_target(self):
        # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
        ref, target = CollectEnergies().func(
            snapshots=self._snapshots([-1.0, -2.0]),
            table=pd.DataFrame({"energy": [-1.5, -2.5]}),
        )
        self.assertEqual(ref, [-1.0, -2.0])
        self.assertEqual(target, [-1.5, -2.5])

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
            CollectEnergies().func(
                snapshots=self._snapshots([-1.0, -2.0]),
                table=pd.DataFrame({"energy": [-1.5]}),
            )


class TestPlotFepDiagnostics(unittest.TestCase):
    def test_returns_four_panel_figure(self):
        import matplotlib

        matplotlib.use("Agg")
        rng = np.random.default_rng(0)
        e_ref = rng.normal(size=30)
        # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
        fig = PlotFepDiagnostics().func(
            e_reference=e_ref,
            e_target=e_ref + rng.normal(scale=0.05, size=30) - 3.0,
            temperature=300.0,
        )
        self.assertEqual(len(fig.axes), 5)  # four panels plus the twin axis

    def test_mismatched_lengths_raise(self):
        with self.assertRaises(ValueError):
            # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
            PlotFepDiagnostics().func(
                e_reference=[0.0, 1.0], e_target=[0.0], temperature=300.0
            )


class TestPlotDftConvergenceSingleSeries(unittest.TestCase):
    def test_unscanned_parameter_is_tolerated(self):
        import matplotlib

        matplotlib.use("Agg")
        table = TestPlotDftConvergence._table(0.0)
        # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
        fig = PlotDftConvergence().func(table=table)
        self.assertIn(
            "kpoints not scanned", " ".join(t.get_text() for t in fig.axes[1].texts)
        )


class TestFepReport(unittest.TestCase):
    """The verdict banner of ``PlotFepDiagnostics``."""

    @staticmethod
    def _banner(du):
        import matplotlib

        matplotlib.use("Agg")
        du = np.asarray(du, dtype=float)
        # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
        fig = PlotFepDiagnostics().func(
            e_reference=np.zeros(len(du)), e_target=du, temperature=300.0
        )
        return " ".join(t.get_text() for t in fig.texts)

    def test_narrow_spread_is_converged(self):
        du = -3.0 + np.random.default_rng(0).normal(scale=0.01, size=100)
        self.assertIn("FEP verdict: CONVERGED", self._banner(du))

    def test_wide_spread_fails(self):
        du = -3.0 + np.random.default_rng(0).normal(scale=0.5, size=100)
        banner = self._banner(du)
        self.assertIn("FEP verdict: FAILED", banner)
        self.assertIn("Do not use", banner)

    def test_early_outliers_flag_equilibration(self):
        du = -3.0 + np.random.default_rng(0).normal(scale=0.005, size=100)
        du[:10] += 0.1
        banner = self._banner(du)
        self.assertNotIn("CONVERGED", banner)
        self.assertIn("equilibrat", banner)

    def test_missing_temperature_is_named(self):
        # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
        with self.assertRaisesRegex(ValueError, "temperature"):
            PlotFepDiagnostics().func(
                e_reference=[0.0, 1.0], e_target=[0.0, 1.0], temperature=None
            )


class TestNodesAreSelfContained(unittest.TestCase):
    """A node restored from its stored source runs without the module's globals.

    The database rebuilds a node by exec'ing its source in a namespace that has
    only aiflow's decorators, so module-level imports, constants and helpers are
    missing there.
    """

    @staticmethod
    def _rebuilt(node_class):
        from aiflow.core.graph_to_workflow import _get_node_source
        from aiflow.core.node import create_node_from_source

        node = node_class()
        node_rebuilt, error = create_node_from_source(
            _get_node_source(node), type(node).__name__
        )
        assert node_rebuilt is not None, error
        return node_rebuilt

    def test_fep_nodes_run_from_stored_source(self):
        import matplotlib

        matplotlib.use("Agg")
        rng = np.random.default_rng(0)
        e_ref = rng.normal(size=30)
        e_target = e_ref - 3.0 + rng.normal(scale=0.02, size=30)
        out = self._rebuilt(FreeEnergyPerturbation).func(
            e_reference=e_ref, e_target=e_target, temperature=300.0
        )
        self.assertAlmostEqual(out[0], -3.0, places=1)
        fig = self._rebuilt(PlotFepDiagnostics).func(
            e_reference=e_ref, e_target=e_target, temperature=300.0
        )
        self.assertIn("FEP verdict", " ".join(t.get_text() for t in fig.texts))

    def test_snapshot_and_grid_nodes_run_from_stored_source(self):
        md = _md_output(np.linspace(0, 1, 20))
        snapshots = self._rebuilt(SelectUncorrelatedSnapshots).func(
            md_output=md, n_snapshots=3
        )[0]
        self.assertGreaterEqual(len(snapshots), 2)
        grid = self._rebuilt(ConvergenceGrid).func(snapshots=snapshots, n_configs=2)
        self.assertEqual(len(grid), 2 * 5)


def _atoms_list(n):
    out = []
    for i in range(n):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]])
        atoms.info["energy_pot"] = -1.0 + 0.1 * i
        atoms.info["step"] = 100 * i
        out.append(atoms)
    return out


class TestConvergenceGrid(unittest.TestCase):
    @staticmethod
    def _grid(mode, n_configs=2):
        # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
        return ConvergenceGrid().func(
            snapshots=_atoms_list(10),
            energy_cutoffs=[400.0, 500.0, 600.0],
            kpoints_list=["2 2 2", "3 3 3", "4 4 4"],
            base_energy_cutoff=500.0,
            base_kpoints="3 3 3",
            n_configs=n_configs,
            mode=mode,
        )

    def test_modes_set_number_of_calculations(self):
        # 3 cutoffs + 3 k-meshes share the base: 5 separate, 9 full, 3 per series
        self.assertEqual(len(self._grid("separate")), 2 * 5)
        self.assertEqual(len(self._grid("full")), 2 * 9)
        self.assertEqual(len(self._grid("energy_cutoff")), 2 * 3)
        self.assertEqual(len(self._grid("kpoints")), 2 * 3)

    def test_single_series_varies_only_that_parameter(self):
        cut = self._grid("energy_cutoff")
        self.assertEqual({g[2] for g in cut}, {"3 3 3"})
        kpt = self._grid("kpoints")
        self.assertEqual({g[1] for g in kpt}, {500.0})

    def test_base_energy_cutoff_moves_only_the_kpoints_series(self):
        # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
        def settings(base_e):
            grid = ConvergenceGrid().func(
                snapshots=_atoms_list(10),
                energy_cutoffs=[400.0, 500.0, 600.0],
                kpoints_list=["2 2 2", "3 3 3", "4 4 4"],
                base_energy_cutoff=base_e,
                base_kpoints="3 3 3",
                n_configs=1,
            )
            return [(e, k) for _, e, k in grid]

        low, high = settings(500.0), settings(600.0)
        self.assertEqual(low[:3], high[:3])  # the cutoff series is the same
        self.assertNotEqual(low, high)  # the k-mesh series moved with the base
        self.assertEqual({e for e, _ in high[3:]}, {600.0})

    def test_inputs_have_defaults(self):
        # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
        grid = ConvergenceGrid().func(snapshots=_atoms_list(5), n_configs=1)
        self.assertEqual(len(grid), 5)

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            self._grid("diagonal")

    def test_grid_has_base_once_per_snapshot(self):
        # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
        grid = ConvergenceGrid().func(
            snapshots=_atoms_list(10),
            energy_cutoffs=[400.0, 500.0, 600.0],
            kpoints_list=["2 2 2", "4 4 4"],
            base_energy_cutoff=500.0,
            base_kpoints="2 2 2",
            n_configs=3,
        )
        # per snapshot: 400/500/600 at 2 2 2, plus 500 at 4 4 4 (the base is shared)
        self.assertEqual(len(grid), 3 * 4)
        self.assertEqual(
            {round(g[0].info["energy_pot"], 3) for g in grid}, {-1.0, -0.6, -0.1}
        )

    def test_too_many_configs_raises(self):
        with self.assertRaises(ValueError):
            # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
            ConvergenceGrid().func(
                snapshots=_atoms_list(2),
                energy_cutoffs=[],
                kpoints_list=[],
                base_energy_cutoff=400.0,
                base_kpoints="1 1 1",
                n_configs=3,
            )


class TestPlotDftConvergence(unittest.TestCase):
    @staticmethod
    def _table(shift_at_low_cutoff):
        snaps = _atoms_list(3)
        rows = []
        for i, atoms in enumerate(snaps):
            for cut in (400.0, 500.0, 600.0):
                e = atoms.info["energy_pot"] - 3.0
                if cut == 400.0:
                    e += shift_at_low_cutoff * (
                        i - 1
                    )  # changes the pattern across snapshots
                rows.append(
                    {
                        "structure": atoms,
                        "energy_cutoff": cut,
                        "kpoints": "2 2 2",
                        "energy_last": e,
                    }
                )
        return pd.DataFrame(rows)

    def _verdict(self, shift):
        import matplotlib

        matplotlib.use("Agg")
        # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
        fig = PlotDftConvergence().func(table=self._table(shift))
        return " ".join(t.get_text() for t in fig.texts)

    def test_converged_when_pattern_is_unchanged(self):
        self.assertIn("DFT convergence: CONVERGED", self._verdict(0.0))

    def test_flags_setting_that_changes_the_pattern(self):
        verdict = self._verdict(0.05)  # 0.05 eV/cell = 25 meV/atom
        self.assertIn("NOT CONVERGED", verdict)
        self.assertIn("energy_cutoff = 400.0", verdict)


class TestBenchmarkFepModels(unittest.TestCase):
    @staticmethod
    def _data(n=40, seed=0):
        rng = np.random.default_rng(seed)
        snapshots = _atoms_list(n)  # two atoms each
        e_ref = rng.normal(size=n)
        e_vasp = e_ref - 3.0 + rng.normal(scale=0.03, size=n)
        return snapshots, e_ref, e_vasp

    def _benchmark(self, models, **kwargs):
        snapshots, e_ref, e_vasp = self._data()
        table = pd.DataFrame(
            {"model": list(models), "energies": [models[m](e_vasp) for m in models]}
        )
        # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
        return BenchmarkFepModels().func(
            e_reference=e_ref,
            e_vasp=e_vasp,
            table=table,
            snapshots=snapshots,
            temperature=300.0,
            **kwargs,
        )

    def test_offset_is_reported_but_not_penalised(self):
        rng = np.random.default_rng(1)
        out = self._benchmark(
            {
                "shifted": lambda e: e + 0.5,  # same pattern, constant offset
                "noisy": lambda e: e + rng.normal(scale=0.1, size=len(e)),
            }
        )
        self.assertEqual(out["model"].tolist(), ["shifted", "noisy"])
        best = out.iloc[0]
        self.assertAlmostEqual(best["rmse_mev_atom"], 0.0, places=6)
        self.assertAlmostEqual(
            best["offset_mev_atom"], 500.0 / 2, places=6
        )  # 0.5 eV / 2 atoms
        self.assertAlmostEqual(best["pearson_r"], 1.0, places=6)
        self.assertAlmostEqual(best["dg_fluct_error_mev_atom"], 0.0, places=6)
        self.assertGreater(out.iloc[1]["rmse_mev_atom"], 10.0)

    def test_dft_overlap_is_repeated_on_every_row(self):
        out = self._benchmark({"a": lambda e: e, "b": lambda e: e + 1})
        self.assertEqual(out["vasp_n_eff"].nunique(), 1)

    def test_wrong_length_raises(self):
        with self.assertRaises(ValueError):
            self._benchmark({"short": lambda e: e[:-1]})

    def test_missing_temperature_is_named(self):
        snapshots, e_ref, e_vasp = self._data(5)
        table = pd.DataFrame({"model": ["m"], "energies": [list(e_vasp)]})
        # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
        with self.assertRaisesRegex(ValueError, "temperature"):
            BenchmarkFepModels().func(
                e_reference=e_ref,
                e_vasp=e_vasp,
                table=table,
                snapshots=snapshots,
                temperature=None,
            )

    def test_runs_from_stored_source(self):
        snapshots, e_ref, e_vasp = self._data()
        table = pd.DataFrame({"model": ["m"], "energies": [list(e_vasp + 0.1)]})
        out = TestNodesAreSelfContained._rebuilt(BenchmarkFepModels).func(
            e_reference=e_ref,
            e_vasp=e_vasp,
            table=table,
            snapshots=snapshots,
            temperature=300.0,
        )
        self.assertEqual(len(out), 1)


class TestPlotFepModelBenchmark(unittest.TestCase):
    @staticmethod
    def _figure(n_eff_vasp):
        import matplotlib

        matplotlib.use("Agg")
        table = pd.DataFrame(
            {
                "model": ["good", "bad"],
                "offset_mev_atom": [10.0, -30.0],
                "rmse_mev_atom": [0.5, 8.0],
                "pearson_r": [0.99, 0.4],
                "dg_fluct_error_mev_atom": [0.1, 3.0],
                "dg_fluct_error_err": [0.2, 1.0],
                "sigma_over_kt": [1.0, 2.0],
                "n_eff": [20.0, 5.0],
                "vasp_sigma_over_kt": [1.0 if n_eff_vasp > 10 else 5.0] * 2,
                "vasp_n_eff": [n_eff_vasp] * 2,
            }
        )
        # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
        return PlotFepModelBenchmark().func(table=table)

    def test_names_the_best_model(self):
        fig = self._figure(25.0)
        text = " ".join(t.get_text() for t in fig.texts)
        self.assertIn("Best by configuration dependence: good", text)
        self.assertNotIn("poorly sampled", text)

    def test_warns_when_the_vasp_perturbation_is_poorly_sampled(self):
        text = " ".join(t.get_text() for t in self._figure(2.0).texts)
        self.assertIn("poorly sampled", text)


def _trace(seeds=3, steps=(0, 50, 100, 150), angle=97.8):
    rows = []
    for seed in range(seeds):
        for k, step in enumerate(steps):
            rows.append(
                {
                    "seed": seed,
                    "step": step,
                    "epot_per_atom": -5.0 + 0.001 * seed,
                    "temperature": 300.0,
                    "volume_per_atom": 14.0,
                    "a": 8.6,
                    "b": 8.2,
                    "c": 9.3,
                    "alpha": 90.0,
                    "beta": 97.8 + (angle - 97.8) * k / (len(steps) - 1),
                    "gamma": 90.0,
                }
            )
    return pd.DataFrame(rows)


class TestReplicaNodes(unittest.TestCase):
    def test_replica_seeds(self):
        # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
        self.assertEqual(ReplicaSeeds().func(n_replicas=3, first_seed=5), [5, 6, 7])

    def test_combine_replicas_flattens_in_order(self):
        table = pd.DataFrame(
            {
                "seed": [0, 1],
                "snapshots": [_atoms_list(2), _atoms_list(3)],
                "trace": [_trace(1), _trace(1).to_dict("list")],  # DataFrame or dict
            }
        )
        # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
        snapshots, trace = CombineReplicas().func(table=table)
        self.assertEqual([a.info["replica"] for a in snapshots], [0, 0, 1, 1, 1])
        self.assertEqual(len(trace), 8)

    def test_fep_per_atom_divides_by_the_atom_count(self):
        # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
        dg, err = FepPerAtom().func(
            delta_g=-0.2, delta_g_error=0.01, snapshots=_atoms_list(1)
        )
        self.assertAlmostEqual(dg, -100.0)  # -0.2 eV over the 2 atoms of the fixture
        self.assertAlmostEqual(err, 5.0)


class TestPlotSamplingTrace(unittest.TestCase):
    @staticmethod
    def _text(trace):
        import matplotlib

        matplotlib.use("Agg")
        # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
        fig = PlotSamplingTrace().func(trace=trace, n_equilibration=50)
        return " ".join(t.get_text() for t in fig.texts)

    def test_stable_cell(self):
        text = self._text(_trace())
        self.assertIn("kept its shape", text)
        self.assertNotIn("WARNING", text)

    def test_cell_angle_drift_warns(self):
        self.assertIn("WARNING", self._text(_trace(angle=88.0)))
