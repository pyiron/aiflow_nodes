"""ASSYST perturbations that keep water molecules intact (rigid molecules)."""

from aiflow.core import as_function_node
from ase import Atoms

from aiflow_nodes.atomistic.structure._atoms import _ase_to_data, _resolve_atoms

OH_CUTOFF = (
    1.3  # Å; the O-H bond is ~0.96 Å, a hydrogen farther from every O is not bonded
)


def _water_molecules(atoms: Atoms) -> list[tuple[int, int, int]]:
    """Return the (O, H, H) indices of every water molecule in `atoms`.

    Every H belongs to its nearest O, so a close contact with a neighbouring
    molecule's O is not mistaken for a bond.

    Raises:
        ValueError: if the atoms are not made of intact water molecules only.
    """
    symbols = atoms.get_chemical_symbols()
    oxygens = [i for i, s in enumerate(symbols) if s == "O"]
    hydrogens = [i for i, s in enumerate(symbols) if s == "H"]
    if len(oxygens) + len(hydrogens) != len(atoms) or len(hydrogens) != 2 * len(
        oxygens
    ):
        raise ValueError("Structure is not made of H2O molecules only.")

    owned = {o: [] for o in oxygens}
    for h in hydrogens:
        distances = atoms.get_distances(h, oxygens, mic=True)
        nearest = int(distances.argmin())
        if distances[nearest] >= OH_CUTOFF:
            raise ValueError(f"Hydrogen {h} is not bonded to any oxygen.")
        owned[oxygens[nearest]].append(h)
    for o, hs in owned.items():
        if len(hs) != 2:
            raise ValueError(f"Oxygen {o} is not part of an intact H2O molecule.")
    return [(o, *hs) for o, hs in owned.items()]


def _unwrapped_molecule(atoms: Atoms, molecule: tuple[int, int, int]):
    """Positions of a molecule made whole around its oxygen, and its centre of mass."""
    import numpy as np

    o, *hs = molecule
    positions = np.array(
        [atoms.positions[o]]
        + [
            atoms.positions[o] + atoms.get_distance(o, h, mic=True, vector=True)
            for h in hs
        ]
    )
    masses = atoms.get_masses()[list(molecule)]
    return positions, masses @ positions / masses.sum()


@as_function_node
def RattleMolecules(
    structures: list[Atoms], sigma: float, angle: float, samples: int, seed: int = 42
) -> list[Atoms]:
    """Rigidly displace and rotate every water molecule, `samples` times per structure.

    Args:
        structures (list of Atoms): crystals made of H2O molecules only
        sigma (float): standard deviation of the translation of each molecule in Å
        angle (float): standard deviation of each rotation-vector component in rad
        samples (int): number of perturbed copies per input structure
        seed (int): seed of the random number generator; the same inputs and
            seed always give the same structures
    Returns:
        list of Atoms: perturbed structures with unchanged molecular geometry
    """
    import numpy as np
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(seed)
    perturbed = []
    for structure in structures:
        structure = _resolve_atoms(structure)
        molecules = _water_molecules(structure)
        for _ in range(samples):
            new = structure.copy()
            for molecule in molecules:
                positions, com = _unwrapped_molecule(structure, molecule)
                rotation = Rotation.from_rotvec(rng.normal(0, angle, 3))
                new.positions[list(molecule)] = (
                    com + rng.normal(0, sigma, 3) + rotation.apply(positions - com)
                )
            new.wrap()
            perturbed.append(_ase_to_data(new))
    return perturbed


@as_function_node
def StretchMolecules(
    structures: list[Atoms],
    hydro: float,
    shear: float,
    samples: int,
    hydro_shear_ratio: float = 0.7,
    seed: int = 42,
) -> list[Atoms]:
    """Randomly strain the cell, moving only the molecular centres of mass.

    As ``Stretch``, but the molecules are not deformed: each one is translated
    with the strain of its centre of mass and keeps its internal geometry.

    Args:
        structures (list of Atoms): crystals made of H2O molecules only
        hydro (float): amplitude of the diagonal strain in hydrostatic-like draws
        shear (float): amplitude of the off-diagonal strain in shear-like draws
        samples (int): number of strained copies per input structure
        hydro_shear_ratio (float): probability of a predominantly hydrostatic draw
        seed (int): seed of the random number generator; the same inputs and
            seed always give the same structures
    Returns:
        list of Atoms: strained structures with unchanged molecular geometry
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    strained = []
    for structure in structures:
        structure = _resolve_atoms(structure)
        molecules = _water_molecules(structure)
        for _ in range(samples):
            if rng.random() < hydro_shear_ratio:
                h, s = hydro, 0.05
            else:
                h, s = 0.05, shear
            strain = s * (2 * rng.random((3, 3)) - 1)
            strain = 0.5 * (strain + strain.T)
            np.fill_diagonal(strain, 1 + h * (2 * rng.random(3) - 1))

            new = structure.copy()
            new_cell = structure.cell.array @ strain
            new.set_cell(new_cell, scale_atoms=False)
            for molecule in molecules:
                positions, com = _unwrapped_molecule(structure, molecule)
                new_com = structure.cell.scaled_positions(com) @ new_cell
                new.positions[list(molecule)] = positions - com + new_com
            new.wrap()
            strained.append(_ase_to_data(new))
    return strained


@as_function_node("energies")
def EnergyPerMolecule(df):
    """Energy of every row of a labelled structure DataFrame per water molecule.

    Args:
        df (DataFrame): needs the columns ``structure`` and ``energy``
    Returns:
        numpy.ndarray: energy divided by the number of H2O molecules (oxygen atoms)
    """
    import numpy as np

    n_molecules = [
        _resolve_atoms(s).get_chemical_symbols().count("O") for s in df["structure"]
    ]
    return np.asarray(df["energy"].tolist()) / np.asarray(n_molecules)


@as_function_node("intact")
def KeepIntactWater(structures: list[Atoms]) -> list[Atoms]:
    """Keep only the structures that consist of intact H2O molecules.

    Relaxation can dissociate molecules (proton transfer, H3O/OH fragments);
    such structures are dropped, with a warning stating how many.

    Args:
        structures (list of Atoms): structures to check
    Returns:
        list of Atoms: the structures in which every O has exactly its own two H
    """
    import logging

    intact = []
    for structure in structures:
        try:
            _water_molecules(_resolve_atoms(structure))
        except ValueError:
            continue
        intact.append(structure)
    if len(intact) < len(structures):
        logging.warning(
            "Dropped %d of %d structures without intact H2O molecules.",
            len(structures) - len(intact),
            len(structures),
        )
    return intact


@as_function_node("energy")
def IsolatedMoleculeEnergy(
    engine, molecule: str = "H2O", fmax: float = 0.01, max_steps: int = 200
) -> float:
    """Energy of a single relaxed molecule in vacuum, to mark the gas-phase limit.

    Args:
        engine: engine providing the calculator, e.g. ``GRACE``
        molecule (str): name of an ``ase.build.molecule`` structure
        fmax (float): force convergence criterion in eV/Å
        max_steps (int): maximum number of relaxation steps
    Returns:
        float: total energy in eV of the relaxed molecule
    """
    from ase.build import molecule as build_molecule
    from ase.optimize import LBFGS

    atoms = build_molecule(molecule)
    atoms.center(vacuum=10.0)
    atoms.pbc = False
    atoms.calc = engine.calculator
    LBFGS(atoms, logfile=None).run(fmax=fmax, steps=max_steps)
    return atoms.get_potential_energy()
