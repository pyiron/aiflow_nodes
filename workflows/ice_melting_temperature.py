"""Melting temperature of ice Ih with the Ibrahim et al. ACE potential.

calphy's liquid leg cannot be used for water (it switches the interactions off to a
reference fluid of free atoms, from which molecules would have to re-form), so the
melting temperature comes from direct coexistence:

1. ``IceIh`` builds proton-disordered ice, long in y.
2. ``IceLiquidInterface`` melts a slab in the middle of the cell at constant volume,
   leaving two ice-liquid interfaces normal to y.
3. ``IceCoexistenceSweep`` runs that cell at constant pressure at several
   temperatures, side by side (one LAMMPS process each), and measures the fraction
   of ice-like molecules over time with a tetrahedral order parameter.
4. ``MeltingTemperatureFromRates`` fits the change of the ice fraction in time at
   every temperature; the melting temperature lies between the highest temperature
   at which the ice does not melt and the lowest at which it does, and the
   half-width of that bracket is its uncertainty.

LAMMPS must be found through ``ASE_LAMMPSRUN_COMMAND`` (e.g. ``/path/to/lmp``) or
``lmp`` on the PATH; the potential files must be in the folder named below.

The settings are a demo.  The ACE potential costs about 50 µs per atom and step,
so 576 atoms run at ~30 steps/s and the demo covers a few tens of ps, far short of
the ns that coexistence runs need near the melting temperature: the slopes are only
measurable well away from it, and the result is a rough estimate (see the notes with
the values below).  For production use a larger cell, longer runs and temperatures
spread closely around the expected melting temperature.
"""

import os

from aiflow.core import Workflow

from aiflow_nodes.atomistic.structure.ice import IceIh
from aiflow_nodes.atomistic.thermodynamics.ice_melting import (
    IceCoexistenceSweep,
    IceLiquidInterface,
    MeltingTemperatureFromRates,
)

POTENTIAL_FILE = os.path.expanduser(
    "~/Downloads/ACE_water_revPBE-D3_potential/interim_potential_ladder_step_1.yace"
)

wf = Workflow("ice_melting_temperature")

# 192 molecules, 9.0 x 47.0 x 14.7 A; production: at least 3 x 10 x 4 cells
wf.Ice = IceIh(nx=2, ny=6, nz=2, seed=42)

# melts the middle half of the cell: 20000 steps = 10 ps at 0.5 fs.  The node
# refuses a slab that is still ice-like: 450 K only superheated the crystal, which
# then froze back at once at every temperature below ~330 K.
wf.Interface = IceLiquidInterface(
    structure=wf.Ice,
    potential_file=POTENTIAL_FILE,
    liquid_fraction=0.5,
    liquid_temperature=650.0,
    ice_temperature=100.0,
    n_steps=20000,
    working_directory="./ice_melting_interface",
)

# production: ns-long runs (n_steps in the millions), temperatures every 5 K
wf.Sweep = IceCoexistenceSweep(
    interface=wf.Interface,
    potential_file=POTENTIAL_FILE,
    temperatures=[260.0, 290.0, 320.0, 350.0, 380.0, 410.0],
    pressure=1.0,
    n_steps=40000,
    n_frames=20,
    max_workers=6,
    working_directory="./ice_melting_coexistence",
)

wf.Melting = MeltingTemperatureFromRates(ice_fraction=wf.Sweep, skip=0.2)
