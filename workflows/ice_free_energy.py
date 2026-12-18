"""Free energy of proton-disordered ice Ih with the Ibrahim et al. ACE potential.

calphy cannot drive a TIP3P water model (it has bonds and long-range Coulomb
interactions), so the free energy is computed with the ACE potential of
arXiv:2601.12947, an ordinary many-body pair style that calphy handles:

1. ``IceIh`` builds a proton-disordered ice Ih cell that obeys the ice rules.
2. calphy computes the Helmholtz/Gibbs free energy of that cell at one
   temperature with the Einstein-crystal method (thermodynamic integration) and
   then over the whole temperature range by reversible scaling.
3. ``AddPaulingEntropy`` adds the configurational entropy k_B ln(3/2) per
   molecule of the many equivalent proton arrangements.

LAMMPS must be found by calphy: put ``lmp`` on the PATH or set
``CALPHY_LAMMPS_EXECUTABLE``.  The potential files must be in the folder named
below.  The settings are a quick demo (a few minutes); the values in comments are
closer to production.
"""

import os

from aiflow.core import Workflow

from aiflow_nodes.atomistic.property.calphy import (
    MD,
    InputClass,
    SolidFreeEnergyWithTemp,
    Tolerance,
)
from aiflow_nodes.atomistic.structure.ice import IceIh
from aiflow_nodes.atomistic.thermodynamics.ice import (
    AddPaulingEntropy,
    PlotIceFreeEnergy,
)
from aiflow_nodes.PotentialNodes import InputPotential

POTENTIAL_FILE = os.path.expanduser(
    "~/Downloads/ACE_water_revPBE-D3_potential/interim_potential_ladder_step_1.yace"
)

wf = Workflow("ice_free_energy")

wf.Potential = InputPotential(
    name="Ibrahim-ACE-water",
    filename=POTENTIAL_FILE,
    species="H, O",
    config=f"pair_style pace; pair_coeff * * {POTENTIAL_FILE} H O",
)

# 64 molecules; production: nx=ny=nz=3 or larger
wf.Ice = IceIh(nx=2, ny=2, nz=2, seed=42)

# The hydrogens need a small time step (0.5 fs).
wf.MD = MD(
    timestep=0.0005,
    n_small_steps=2000,
    n_every_steps=10,
    n_repeat_steps=5,
    n_cycles=20,
    thermostat_damping=0.1,
    barostat_damping=0.1,
)

# The pressure of a 192-atom cell fluctuates by about 500 bar, so its mean over a
# short run is only known to about 50 bar.  calphy's default of 1 bar would never
# be met; 50 bar changes the free energy by less than 1e-6 eV/atom.
# calphy's melting check only knows bcc, fcc, hcp, sc and diamond crystals and
# would call ice melted from the start, so it is switched off (solid_fraction=0):
# keep temperature_stop well below the melting point of the potential.
wf.Tolerance = Tolerance(pressure=50.0, solid_fraction=0.0)

# calphy's own estimate of the spring constants (about 0.4 eV/A^2) is too soft for
# ice: while the interactions are switched off the hydrogens drift next to a
# neighbouring molecule's oxygen, fall into a deep unphysical well of the potential
# and the run blows up.  Springs of 3 eV/A^2 (H, O) keep every atom within ~0.05 A
# of its site, so the molecules stay intact throughout.
# production: n_equilibration_steps=25000, n_switching_steps=50000, n_iterations=3
wf.Input = InputClass(
    md=wf.MD,
    tolerance=wf.Tolerance,
    spring_constants=[3.0, 3.0],
    temperature=100,
    temperature_stop=240,
    pressure=0,
    npt=True,
    n_equilibration_steps=2000,
    n_switching_steps=5000,
    n_print_steps=500,
    n_iterations=1,
    melting_cycle=False,
)

wf.FreeEnergy = SolidFreeEnergyWithTemp(
    inp=wf.Input,
    structure=wf.Ice,
    potential=wf.Potential,
    working_directory="./ice_free_energy_calphy",
)

wf.Disordered = AddPaulingEntropy(
    free_energy=wf.FreeEnergy.outputs.free_energy,
    temperature=wf.FreeEnergy.outputs.temperature,
)

wf.Plot = PlotIceFreeEnergy(
    temperature=wf.FreeEnergy.outputs.temperature,
    free_energy=wf.FreeEnergy.outputs.free_energy,
    free_energy_disordered=wf.Disordered,
)
