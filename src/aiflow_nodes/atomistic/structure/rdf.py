"""Pair correlation functions of periodic structures."""

from aiflow.core import as_function_node
from ase import Atoms


@as_function_node
def PairCorrelation(
    structures: list[Atoms],
    element_a: str,
    element_b: str,
    r_max: float = 6.0,
    bins: int = 120,
    exclude_intramolecular: bool = False,
):
    """Pair correlation function g(r) between two elements, averaged over structures.

    For every `element_a` atom the number of `element_b` atoms in the shell
    [r, r + dr] is compared with the number an ideal gas of the same density would
    have, so g(r) tends to 1 for uncorrelated atoms. Each structure contributes
    with equal weight; structures lacking one of the two elements are skipped.
    Periodic images are counted, so `r_max` may exceed the cell size.

    With `exclude_intramolecular` the pairs inside one H2O molecule (the O-H
    bonds and the H-H distance) are left out, so that the intermolecular
    structure is not hidden by their sharp peaks. The densities stay those of
    all atoms, so g(r) still tends to 1. Structures whose molecules cannot be
    identified (for example an H closer to another molecule's O than to its
    own) are skipped, with a warning.

    Args:
        structures (list of Atoms): periodic structures
        element_a (str): central element, e.g. "O"
        element_b (str): neighbour element, e.g. "H"
        r_max (float): largest distance in Å
        bins (int): number of distance bins
        exclude_intramolecular (bool): leave out pairs within one H2O molecule;
            needs structures made of H2O molecules only
    Returns:
        r (numpy.ndarray): bin centres in Å
        g (numpy.ndarray): g(r) averaged over the structures
    """
    import logging

    import numpy as np
    from ase.neighborlist import neighbor_list

    from aiflow_nodes.atomistic.assyst2.molecules import _water_molecules
    from aiflow_nodes.atomistic.structure._atoms import _resolve_atoms

    edges = np.linspace(0.0, r_max, bins + 1)
    r = 0.5 * (edges[1:] + edges[:-1])
    shell_volume = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)

    g_total = np.zeros(bins)
    n_used = 0
    n_unidentified = 0
    for structure in structures:
        atoms = _resolve_atoms(structure)
        symbols = np.array(atoms.get_chemical_symbols())
        n_a = int((symbols == element_a).sum())
        n_b = int((symbols == element_b).sum())
        if n_a == 0 or n_b == 0:
            continue
        volume = atoms.cell.volume
        if volume <= 0.0:
            raise ValueError("Pair correlation needs structures with a cell volume.")
        i, j, distances = neighbor_list("ijd", atoms, r_max)
        pairs = (symbols[i] == element_a) & (symbols[j] == element_b)
        if exclude_intramolecular:
            try:
                molecules = _water_molecules(atoms)
            except ValueError:
                n_unidentified += 1
                continue
            # distance of each intramolecular pair; periodic images of the same
            # molecule are at other distances and stay in
            intra = np.full((len(atoms), len(atoms)), np.nan)
            for molecule in molecules:
                for m, n in ((0, 1), (0, 2), (1, 2)):
                    a, b = molecule[m], molecule[n]
                    intra[a, b] = intra[b, a] = atoms.get_distance(a, b, mic=True)
            pairs &= ~(np.abs(distances - intra[i, j]) < 1e-6)
        counts, _ = np.histogram(distances[pairs], bins=edges)
        g_total += counts / (n_a * shell_volume * n_b / volume)
        n_used += 1
    if n_unidentified:
        logging.warning(
            "Skipped %d structures whose H2O molecules could not be identified.",
            n_unidentified,
        )
    if n_used == 0:
        what = (
            "intact H2O molecules"
            if exclude_intramolecular
            else f"both {element_a} and {element_b}"
        )
        raise ValueError(f"No structure contains {what}.")
    g = g_total / n_used
    return r, g
