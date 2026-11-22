import pickle
import unittest

from ase.build import bulk
from ase.calculators.emt import EMT

from aiflow_nodes.atomistic.calculator.ase import StaticEnergy
from aiflow_nodes.atomistic.engine.generic import OutputEngine


class TestStaticEnergy(unittest.TestCase):
    def test_leaves_input_structure_without_calculator(self):
        """A calculator left on the input (GRACE: unpicklable) breaks storing any
        output that holds the structure, e.g. an ``IterToDataFrame`` sweep."""
        atoms = bulk("Cu", cubic=True)
        # pylint: disable-next=no-value-for-parameter  # a node call, not the bare function
        energy = StaticEnergy().func(
            structure=atoms, engine=OutputEngine(calculator=EMT())
        )
        self.assertIsInstance(energy, float)
        self.assertIsNone(atoms.calc)
        pickle.dumps(atoms)
