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


@as_function_node
def PairCorrelation2D(
    structures: list[Atoms],
    r_max: float = 6.0,
    bins: int = 60,
    slab: float = 1.0,
):
    """Two-dimensional pair correlation of the H and O atoms around an H2O molecule.

    Every oxygen is put in the origin, in a frame that moves and turns with its
    molecule: y points along the mean of the two O-H vectors, so the hydrogens
    of the central molecule are always at +y, x lies in the molecular plane,
    perpendicular to y, and z is the plane's normal. The neighbours of all
    molecules are collected in this frame, so the map shows where the
    surrounding hydrogens and oxygens sit relative to a molecule.

    Only atoms within `slab` Å of the molecular plane (|z| < slab) enter the
    map, and the two hydrogens are equivalent, so x and -x are averaged. The
    maps are normalised separately for each element: the number of atoms in
    a bin is compared with that of an ideal gas of the same density (the slab
    has the volume 2 * slab * bin area), so both tend to 1 for uncorrelated
    atoms. The atoms of the central molecule are left out; periodic images
    are counted. Each structure has equal weight; structures whose molecules
    cannot be identified are skipped, with a warning.

    Args:
        structures (list of Atoms): periodic structures made of H2O molecules only
        r_max (float): the map covers x and y from -r_max to r_max, in Å
        bins (int): number of bins along x and along y
        slab (float): half thickness of the slab around the molecular plane, in Å
    Returns:
        x (numpy.ndarray): bin centres along x in Å
        y (numpy.ndarray): bin centres along y in Å
        g_hydrogen (numpy.ndarray): hydrogen map, array of shape (len(y), len(x))
        g_oxygen (numpy.ndarray): oxygen map, array of shape (len(y), len(x))
    """
    import logging

    import numpy as np
    from ase.neighborlist import neighbor_list

    from aiflow_nodes.atomistic.assyst2.molecules import OH_CUTOFF, _water_molecules
    from aiflow_nodes.atomistic.structure._atoms import _resolve_atoms

    edges = np.linspace(-r_max, r_max, bins + 1)
    centres = 0.5 * (edges[1:] + edges[:-1])
    bin_area = (edges[1] - edges[0]) ** 2
    # the square of the map reaches beyond r_max in the corners
    cutoff = np.sqrt(2.0 * r_max**2 + slab**2)

    g_hydrogen = np.zeros((bins, bins))
    g_oxygen = np.zeros((bins, bins))
    n_used = 0
    n_unidentified = 0
    for structure in structures:
        atoms = _resolve_atoms(structure)
        volume = atoms.cell.volume
        if volume <= 0.0:
            raise ValueError("Pair correlation needs structures with a cell volume.")
        try:
            molecules = _water_molecules(atoms)
        except ValueError:
            n_unidentified += 1
            continue
        is_hydrogen = atoms.symbols == "H"
        i, j, vectors, distances = neighbor_list("ijDd", atoms, cutoff)

        counts_hydrogen = np.zeros((bins, bins))
        counts_oxygen = np.zeros((bins, bins))
        for o, h1, h2 in molecules:
            bond1, bond2 = (
                atoms.get_distance(o, h, mic=True, vector=True) for h in (h1, h2)
            )
            y_axis = bond1 + bond2
            y_axis /= np.linalg.norm(y_axis)
            z_axis = np.cross(bond1, bond2)
            z_axis /= np.linalg.norm(z_axis)
            x_axis = np.cross(y_axis, z_axis)

            around = i == o
            # the bonds of the central molecule; its periodic images stay in
            around &= ~(np.isin(j, (h1, h2)) & (distances < OH_CUTOFF))
            frame = np.array([x_axis, y_axis, z_axis])
            x, y, z = (vectors[around] @ frame.T).T
            in_slab = np.abs(z) < slab
            hydrogen = is_hydrogen[j[around]] & in_slab
            oxygen = ~is_hydrogen[j[around]] & in_slab
            for counts, chosen in (
                (counts_hydrogen, hydrogen),
                (counts_oxygen, oxygen),
            ):
                counts += np.histogram2d(x[chosen], y[chosen], bins=[edges, edges])[0]

        n_centres = len(molecules)
        for counts, density, total in (
            (counts_hydrogen, 2 * n_centres / volume, g_hydrogen),
            (counts_oxygen, n_centres / volume, g_oxygen),
        ):
            counts = 0.5 * (counts + counts[::-1, :])  # x and -x are equivalent
            # counts[ix, iy]: transposed so that the rows are y
            total += counts.T / (n_centres * density * bin_area * 2.0 * slab)
        n_used += 1
    if n_unidentified:
        logging.warning(
            "Skipped %d structures whose H2O molecules could not be identified.",
            n_unidentified,
        )
    if n_used == 0:
        raise ValueError("No structure consists of intact H2O molecules.")
    x = centres
    y = centres
    g_hydrogen = g_hydrogen / n_used
    g_oxygen = g_oxygen / n_used
    return x, y, g_hydrogen, g_oxygen


@as_function_node("fig")
def PlotPairCorrelation2D(x, y, g_hydrogen, g_oxygen):
    """Map of ``g_hydrogen - g_oxygen``: hydrogen is positive, oxygen negative.

    The colour scale is symmetric and ends at the 99th percentile of the
    absolute values, so that a single sharp peak does not wash out the rest;
    the colour bar shows the clipped ends as arrows. The oxygen of the central
    molecule is the black dot in the origin; its hydrogens are at +y.

    Args:
        x (array): bin centres along x
        y (array): bin centres along y
        g_hydrogen (array): hydrogen map with the shape (len(y), len(x))
        g_oxygen (array): oxygen map with the shape (len(y), len(x))
    Returns:
        matplotlib.figure.Figure: the map
    """
    import matplotlib.pyplot as plt
    import numpy as np

    x = np.asarray(x)
    y = np.asarray(y)
    difference = np.asarray(g_hydrogen) - np.asarray(g_oxygen)
    limit = float(np.percentile(np.abs(difference), 99)) or 1.0
    half_x = 0.5 * (x[1] - x[0])
    half_y = 0.5 * (y[1] - y[0])

    fig, ax = plt.subplots()
    image = ax.imshow(
        difference,
        origin="lower",
        extent=(x[0] - half_x, x[-1] + half_x, y[0] - half_y, y[-1] + half_y),
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
    )
    ax.plot(0.0, 0.0, "o", color="black", markersize=6)
    ax.set_xlabel("x (Å), in the molecular plane")
    ax.set_ylabel("y (Å), along the mean O-H vector")
    fig.colorbar(image, ax=ax, extend="both", label="g(H) - g(O)")
    return fig
