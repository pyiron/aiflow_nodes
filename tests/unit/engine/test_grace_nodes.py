import sys
import types
import unittest
from unittest import mock

from ase.build import bulk
from ase.calculators.emt import EMT

from aiflow_nodes.atomistic.engine.ase import GraceEnergies, GraceModelList


class TestGraceModelList(unittest.TestCase):
    @staticmethod
    def _models(**kwargs):
        # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
        return GraceModelList().func(**kwargs)

    def test_all_models_without_download(self):
        models = self._models(download=False)
        self.assertEqual(len(models), 21)
        self.assertIn("GRACE-FS-OAM", models)

    def test_name_filter(self):
        models = self._models(name_filter="2L-OMAT-large", download=False)
        self.assertEqual(len(models), 3)
        self.assertTrue(all("2L-OMAT-large" in m for m in models))

    def test_no_match_raises(self):
        with self.assertRaises(ValueError):
            self._models(name_filter="not-a-model", download=False)

    def test_download_asks_for_each_selected_model(self):
        fetched = []
        module = types.ModuleType("tensorpotential.calculator.foundation_models")
        module.get_or_download_model = fetched.append
        with mock.patch.dict(
            sys.modules,
            {
                "tensorpotential": types.ModuleType("tensorpotential"),
                "tensorpotential.calculator": types.ModuleType(
                    "tensorpotential.calculator"
                ),
                "tensorpotential.calculator.foundation_models": module,
            },
        ):
            self._models(name_filter="FS-", download=True)
        self.assertEqual(fetched, ["GRACE-FS-OAM", "GRACE-FS-OMAT"])


class TestGraceEnergies(unittest.TestCase):
    def test_energies_come_from_the_named_model_and_inputs_are_untouched(self):
        asked = []

        def grace_fm(model):
            asked.append(model)
            return EMT()

        module = types.ModuleType("tensorpotential.calculator")
        module.grace_fm = grace_fm
        atoms = [bulk("Cu", cubic=True), bulk("Cu", cubic=True, a=3.7)]
        with mock.patch.dict(
            sys.modules,
            {
                "tensorpotential": types.ModuleType("tensorpotential"),
                "tensorpotential.calculator": module,
            },
        ):
            # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
            energies = GraceEnergies().func(structures=atoms, model="GRACE-1L-OAM")
        self.assertEqual(asked, ["GRACE-1L-OAM"])
        self.assertEqual(len(energies), 2)
        self.assertNotEqual(energies[0], energies[1])
        self.assertTrue(all(a.calc is None for a in atoms))


class TestGraceNPTSnapshots(unittest.TestCase):
    @staticmethod
    def _stub():
        module = types.ModuleType("tensorpotential.calculator")
        module.grace_fm = lambda model: EMT()
        return mock.patch.dict(
            sys.modules,
            {
                "tensorpotential": types.ModuleType("tensorpotential"),
                "tensorpotential.calculator": module,
            },
        )

    def _run(self, node=None, **kwargs):
        from aiflow_nodes.atomistic.engine.ase import GraceNPTSnapshots

        node = node or GraceNPTSnapshots()
        settings = {
            "structure": bulk("Cu", cubic=True).repeat(2),
            "temperature": 300.0,
            "timestep_fs": 5.0,
            "n_equilibration": 20,
            "n_snapshots": 3,
            "snapshot_interval": 10,
            "trace_interval": 5,
            "seed": 0,
        }
        settings.update(kwargs)
        with self._stub():
            # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
            return node.func(**settings)

    def test_snapshots_and_trace(self):
        snapshots, trace = self._run()
        self.assertEqual(len(snapshots), 3)
        self.assertEqual([s.info["step"] for s in snapshots], [20, 30, 40])
        for key in ("energy_pot", "temperature", "seed"):
            self.assertIn(key, snapshots[0].info)
        self.assertTrue(all(s.calc is None for s in snapshots))
        self.assertIsInstance(trace, dict)  # IterToDataFrame would spread a DataFrame
        self.assertEqual(
            list(trace),
            [
                "seed",
                "step",
                "epot_per_atom",
                "temperature",
                "volume_per_atom",
                "a",
                "b",
                "c",
                "alpha",
                "beta",
                "gamma",
            ],
        )
        self.assertEqual(trace["step"][-1], 40)

    def test_same_seed_repeats_and_other_seed_differs(self):
        first = self._run(seed=1)[0][0].positions
        again = self._run(seed=1)[0][0].positions
        other = self._run(seed=2)[0][0].positions
        self.assertTrue((first == again).all())
        self.assertFalse((first == other).all())

    def test_runs_from_stored_source(self):
        from aiflow.core.graph_to_workflow import _get_node_source
        from aiflow.core.node import create_node_from_source

        from aiflow_nodes.atomistic.engine.ase import GraceNPTSnapshots

        rebuilt, error = create_node_from_source(
            _get_node_source(GraceNPTSnapshots()), "GraceNPTSnapshots"
        )
        self.assertIsNotNone(rebuilt, error)
        snapshots, _ = self._run(node=rebuilt)
        self.assertEqual(len(snapshots), 3)
