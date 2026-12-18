from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

import pandas as pd
from aiflow.core import (
    PortList,
    as_function_node,
)
from ase import Atoms

from aiflow_nodes.atomistic.structure._atoms import _ase_to_data, _resolve_atoms


@dataclass(frozen=True)
class Stoichiometry(Sequence):
    stoichiometry: tuple[dict[str, int]]

    @property
    def elements(self) -> set[str]:
        """Set of elements present in stoichiometry."""
        e = set()
        for s in self.stoichiometry:
            s = e.union(s.keys())
        return s

    # FIXME: Self only availabe in >=3.11
    def __add__(self, other: "Stoichiometry") -> "Stoichiometry":
        """Extend underlying list of stoichiometries."""
        return Stoichiometry(self.stoichiometry + other.stoichiometry)

    def __or__(self, other: "Stoichiometry") -> "Stoichiometry":
        """Inner product of underlying stoichiometries.

        Must not share elements with other stoichiometry."""
        assert self.elements.isdisjoint(other.elements), (
            "Can only or stoichiometries of different elements!"
        )
        s = ()
        for me, you in zip(self.stoichiometry, other.stoichiometry, strict=False):
            s += (me | you,)
        return Stoichiometry(s)

    def __mul__(self, other: "Stoichiometry") -> "Stoichiometry":
        """Outer product of underlying stoichiometries.

        Must not share elements with other stoichiometry."""
        assert self.elements.isdisjoint(other.elements), (
            "Can only multiply stoichiometries of different elements!"
        )
        s = ()
        for me, you in product(self.stoichiometry, other.stoichiometry):
            s += (me | you,)
        return Stoichiometry(s)

    # Sequence Impl'
    def __getitem__(self, index: int) -> dict[str, int]:
        return self.stoichiometry[index]

    def __len__(self) -> int:
        return len(self.stoichiometry)


@as_function_node
def ElementInput(
    element: str,
    min_ion: int = 1,
    max_ion: int = 10,
    step_ion: int = 1,
) -> Stoichiometry:
    stoichiometry = Stoichiometry(
        tuple({element: i} for i in range(min_ion, max_ion + 1, step_ion))
    )
    return stoichiometry


@as_function_node("df")
def StoichiometryTable(stoichiometry: Stoichiometry) -> pd.DataFrame:
    return pd.DataFrame(stoichiometry.stoichiometry)


@as_function_node("filtered")
def FilterSize(
    elements: Stoichiometry,
    min: int | None = 0,
    max: int | None = None,
):
    """Filter a Stoichiometry by the number of atoms per structure.

    Args:
        min (int): keep only compositions with at least this many atoms
        max (int): keep only compositions with at most this many atoms

    Returns:
        Stoichiometry: filtered object
    """
    import math

    if max is None:
        max = math.inf
    return Stoichiometry(tuple(s for s in elements if min <= sum(s.values()) <= max))


def _molecular_pyxtal(spacegroups, molecules, num_molecules, rng) -> list[Atoms]:
    """Random symmetric molecular crystals; incompatible groups are skipped."""
    from pyxtal import pyxtal as PyXtal

    structures = []
    for group in spacegroups:
        crystal = PyXtal(molecular=True)
        try:
            crystal.from_random(
                3, group, list(molecules), list(num_molecules), random_state=rng
            )
        except Exception:  # pylint: disable=broad-except  # pyxtal raises several incompatibility errors
            continue
        structures.append(crystal.to_ase())
    return structures


@as_function_node
def SpaceGroupSampling(
    elements: Stoichiometry,
    spacegroups: list[int] | tuple[int, ...] | None = None,
    max_atoms: int = 4,
    max_structures: int = 10,
    molecular: bool = False,
    seed: int = 42,
    store: bool = False,
) -> list[Atoms]:
    """
    Create symmetric random structures.

    Args:
        elements (Stoichiometry): list of compositions, one per structure
        spacegroups (list of int): which space groups to generate; all 230 by default
        max_atoms (int): do not generate structures larger than this
        max_structures (int): generate at most this many structures
        molecular (bool): treat the keys of the compositions as molecules (e.g.
            ``{"H2O": 4}``) and place intact molecules instead of single atoms
        seed (int): seed of the random number generator; the same inputs and
            seed always give the same structures
    Returns:
        list of Atoms: generated structures
    """
    import math
    from warnings import catch_warnings

    import numpy as np
    from assyst.crystals import pyxtal
    from tqdm.auto import tqdm

    rng = np.random.default_rng(seed)
    if spacegroups is None:
        spacegroups = list(range(1, 231))
    if max_structures is None:
        max_structures = math.inf

    structures = []
    with catch_warnings(category=UserWarning, action="ignore"):
        for stoich in (bar := tqdm(elements)):
            symbols, num_ions = zip(*stoich.items(), strict=False)
            stoich_str = "".join(
                f"{s}{n}" for s, n in zip(symbols, num_ions, strict=False)
            )
            bar.set_description(stoich_str)
            if molecular:
                generated = _molecular_pyxtal(spacegroups, symbols, num_ions, rng)
            else:
                generated = [
                    s["atoms"] for s in pyxtal(spacegroups, symbols, num_ions, rng=rng)
                ]
            structures += [_ase_to_data(s) for s in generated]
            if len(structures) > max_structures:
                structures = structures[:max_structures]
                break
        bar.close()
    return structures


@as_function_node
def CombineStructureSets(
    sets: PortList = PortList(
        ["spacegroups", "volume_relax", "full_relax", "rattle", "stretch"],
        required=False,
    ),
) -> list[Atoms]:
    """Combine any number of structure sets into a full training set.

    Add, rename and remove inputs with the "+" and "x" buttons on the node.
    The default port names follow the stages of the ASSYST pipeline.
    """
    import logging

    structures = [s for values in sets.values() if values for s in values]
    if len(structures) == 0:
        logging.warning(
            "Either no inputs given or all inputs are empty. Returning the empty list!"
        )
    return structures


@as_function_node
def CombineStructures(
    set1: list[Atoms],
    set2: list[Atoms],
    set3: list[Atoms] | None,
    set4: list[Atoms] | None,
    set5: list[Atoms] | None,
) -> list[Atoms]:
    """Deprecated: use ``CombineStructureSets``, which takes any number of sets."""
    set3 = set3 or []
    set4 = set4 or []
    set5 = set5 or []
    structures = set1 + set2 + set3 + set4 + set5
    return structures


@as_function_node("path")
def SaveStructures(structures: list[Atoms], filename: str):
    """Save list of structures into a pickled dataframe.

    Columns are:
        'name': a structure label
        'ase_atoms': the ASE object for the actual structure
        'number_of_atoms': the number of atoms inside the structure

    If `filename` does not end with 'pckl.gz', it is added.

    Args:
        structures (list of Atoms): structures to save
        filename (str): path where the dataframe is written to
    """
    import os.path

    import pandas as pd

    structures = [_resolve_atoms(s) for s in structures]
    df = pd.DataFrame(
        [
            {
                "name": s.info.get("label", f"structure_{i}"),
                "ase_atoms": s,
                "number_of_atoms": len(s),
            }
            for i, s in enumerate(structures)
        ]
    )
    if not filename.endswith("pckl.gz"):
        filename += ".pckl.gz"
    dirname = os.path.dirname(filename)
    if dirname:  # a bare filename has no directory part
        os.makedirs(dirname, exist_ok=True)
    df.to_pickle(filename)
    return filename


@as_function_node("path")
def SaveLabelledStructures(df: pd.DataFrame, filename: str):
    """Save structures with their reference energies and forces for potential fitting.

    The pickled dataframe can be read by ``ReadPickledDatasetAsDataframe``
    (``atomistic.ml_potentials.fitting.linearfit``). Columns are:
        'name': a structure label
        'ase_atoms': the ASE object for the actual structure
        'NUMBER_OF_ATOMS': the number of atoms inside the structure
        'energy_corrected': total energy in eV
        'forces': forces in eV/Å, shape (number of atoms, 3)
        'stress': stress, if present in `df`
        'pbc': True if the structure is periodic in all directions

    If `filename` does not end with 'pckl.gz', it is added.

    Args:
        df (DataFrame): needs the columns 'structure', 'energy' and 'forces', as
            returned by ``MapCalculatorOnStructures`` with ``t_forces=True`` and
            ``store_structures=True``
        filename (str): path where the dataframe is written to
    """
    import os.path

    import numpy as np
    import pandas as pd

    missing = {"structure", "energy", "forces"} - set(df.columns)
    if missing:
        raise ValueError(f"df lacks the columns {sorted(missing)}")

    atoms = [_resolve_atoms(s) for s in df["structure"]]
    out = pd.DataFrame(
        {
            "name": [
                a.info.get("label", f"structure_{i}") for i, a in enumerate(atoms)
            ],
            "ase_atoms": atoms,
            "NUMBER_OF_ATOMS": [len(a) for a in atoms],
            "energy_corrected": np.asarray(df["energy"], dtype=float),
            "forces": [np.asarray(f, dtype=float) for f in df["forces"]],
            "pbc": [bool(a.pbc.all()) for a in atoms],
        }
    )
    if "stress" in df.columns:
        out["stress"] = list(df["stress"])
    if not filename.endswith("pckl.gz"):
        filename += ".pckl.gz"
    dirname = os.path.dirname(filename)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    out.to_pickle(filename)
    return filename


@as_function_node("filtered")
def FilterLabelledStructures(
    df: pd.DataFrame,
    max_energy_above_min: float | None = None,
    max_force: float | None = None,
) -> pd.DataFrame:
    """Drop structures with too high energies or forces.

    Random ASSYST structures include strongly compressed or strained ones whose
    energies and forces dominate a fit; this removes that tail.

    Args:
        df (DataFrame): needs the columns 'structure', 'energy' and 'forces', as
            returned by ``MapCalculatorOnStructures`` with ``t_forces=True`` and
            ``store_structures=True``
        max_energy_above_min (float): keep structures whose energy per atom is at
            most this many eV above the lowest energy per atom in `df`; no limit
            if None
        max_force (float): keep structures whose largest atomic force (norm, in
            eV/Å) is at most this; no limit if None
    Returns:
        DataFrame: the rows that pass both limits, with a fresh index
    """
    import logging

    import numpy as np

    missing = {"structure", "energy", "forces"} - set(df.columns)
    if missing:
        raise ValueError(f"df lacks the columns {sorted(missing)}")

    keep = np.ones(len(df), dtype=bool)
    if max_energy_above_min is not None and len(df) > 0:
        n_atoms = np.array([len(_resolve_atoms(s)) for s in df["structure"]])
        epa = np.asarray(df["energy"], dtype=float) / n_atoms
        keep &= epa - epa.min() <= max_energy_above_min
    if max_force is not None:
        largest = np.array(
            [np.linalg.norm(np.asarray(f), axis=1).max() for f in df["forces"]]
        )
        keep &= largest <= max_force
    if not keep.all():
        logging.warning(
            "Dropped %d of %d structures with too high energy or force.",
            int((~keep).sum()),
            len(df),
        )
    return df[keep].reset_index(drop=True)
