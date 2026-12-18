"""Proton-disordered ice Ih."""

from aiflow.core import as_function_node
from ase import Atoms


def _hydrogen_bonds(oxygens: Atoms, cutoff: float):
    """The O-O bonds of the oxygen lattice as (i, j, vector from i to j) triples."""
    import numpy as np
    from ase.neighborlist import neighbor_list

    i, j, vectors = neighbor_list("ijD", oxygens, cutoff)
    keep = i < j
    i, j, vectors = i[keep], j[keep], vectors[keep]
    pairs = set(zip(i.tolist(), j.tolist(), strict=True))
    if len(pairs) != len(i):
        raise ValueError(
            "The cell is too small: two oxygens are bonded through two periodic "
            "images. Repeat the cell along its short axis."
        )
    coordination = np.bincount(np.concatenate([i, j]), minlength=len(oxygens))
    if not (coordination == 4).all():
        raise ValueError("Every oxygen of ice Ih must have four neighbours.")
    return i, j, vectors


def _orient_bonds(n_oxygens: int, i, j, vectors, rng, n_loops: int):
    """Give every bond one hydrogen so that each oxygen keeps exactly two.

    Returns ``donor`` and ``acceptor`` arrays: the hydrogen of bond b sits on
    oxygen ``donor[b]`` and points at ``acceptor[b]``. Two hydrogens on every
    oxygen and one on every bond are the Bernal-Fowler ice rules.
    """
    import numpy as np

    n_bonds = len(i)
    flip = rng.random(n_bonds) < 0.5
    donor = np.where(flip, j, i)
    acceptor = np.where(flip, i, j)

    def outgoing():
        edges = [[] for _ in range(n_oxygens)]
        for b in range(n_bonds):
            edges[donor[b]].append(b)
        return edges

    def reverse(bonds):
        for b in bonds:
            donor[b], acceptor[b] = acceptor[b], donor[b]

    # Bring every oxygen to two hydrogens: move the surplus along a directed
    # path of bonds to an oxygen that has too few.
    edges = outgoing()
    while True:
        surplus = [o for o in range(n_oxygens) if len(edges[o]) > 2]
        if not surplus:
            break
        start = surplus[0]
        previous = {start: None}
        queue = [start]
        goal = None
        while queue and goal is None:
            node = queue.pop(0)
            for b in edges[node]:
                nxt = int(acceptor[b])
                if nxt not in previous:
                    previous[nxt] = (node, b)
                    if len(edges[nxt]) < 2:
                        goal = nxt
                        break
                    queue.append(nxt)
        path = []
        node = goal
        while previous[node] is not None:
            node, b = previous[node]
            path.append(b)
        reverse(path)
        edges = outgoing()

    # Randomise by reversing closed loops of bonds, which keeps the counts.
    def random_loop():
        node = int(rng.integers(n_oxygens))
        seen = {node: 0}
        walk = []
        while True:
            b = edges[node][int(rng.integers(2))]
            walk.append(b)
            node = int(acceptor[b])
            if node in seen:
                return walk[seen[node] :]
            seen[node] = len(walk)

    def dipole():
        direction = vectors / np.linalg.norm(vectors, axis=1)[:, None]
        sign = np.where(donor == i, 1.0, -1.0)  # i to j, or the other way round
        return (direction * sign[:, None]).sum(axis=0)

    for _ in range(n_loops):
        reverse(random_loop())
        edges = outgoing()

    # Reversing loops that lower the net dipole leaves the bonds as random as
    # before, but without a macroscopic polarisation of the cell.
    best = np.linalg.norm(dipole())
    for _ in range(100 * n_oxygens):
        if best < 1e-8:
            break
        loop = random_loop()
        reverse(loop)
        trial = np.linalg.norm(dipole())
        if trial < best - 1e-12:
            best = trial
            edges = outgoing()
        else:
            reverse(loop)
    return donor, acceptor


@as_function_node
def IceIh(
    nx: int = 2,
    ny: int = 2,
    nz: int = 2,
    a: float = 4.52,
    c: float = 7.37,
    oh_distance: float = 1.0,
    n_loops: int = 1000,
    seed: int = 42,
) -> Atoms:
    """Proton-disordered ice Ih as H2O molecules in a periodic orthorhombic cell.

    The oxygens sit on the hexagonal lattice of ice Ih, in an orthorhombic cell
    of 8 molecules with the edges a, sqrt(3) a and c, repeated nx, ny, nz times.
    The hydrogens are placed on the O-O bonds so that every oxygen has two and
    every bond one (the Bernal-Fowler rules), and so that the net dipole of the
    cell is zero as far as the discrete arrangements allow. The arrangement is
    drawn at random, with `n_loops` loop moves, from the seed.

    The hydrogens lie on the O-O lines, so the H-O-H angle is the tetrahedral
    one; relax the structure with the potential before using it.

    Args:
        nx (int): repetitions along a; at least 2, or two oxygens would be bonded
            through two periodic images
        ny (int): repetitions along sqrt(3) a
        nz (int): repetitions along c
        a (float): hexagonal lattice constant in Å (ice Ih near 273 K: 4.52 Å)
        c (float): lattice constant along the hexagonal axis in Å (7.37 Å)
        oh_distance (float): O-H distance of the molecule in Å
        n_loops (int): number of loop moves that randomise the proton arrangement
        seed (int): seed of the random number generator; the same inputs and
            seed always give the same structure
    Returns:
        Atoms: the molecules, each as O, H, H; 8 * nx * ny * nz molecules
    """
    import numpy as np
    from ase.build import cut
    from ase.spacegroup import crystal

    hexagonal = crystal(
        "O",
        basis=[(1 / 3, 2 / 3, 1 / 16)],
        spacegroup=194,
        cellpar=[a, a, c, 90, 90, 120],
    )
    cell = cut(hexagonal, a=(1, 0, 0), b=(1, 2, 0), c=(0, 0, 1))
    oxygens = cell.repeat((nx, ny, nz))
    n_oxygens = len(oxygens)

    rng = np.random.default_rng(seed)
    i, j, vectors = _hydrogen_bonds(oxygens, cutoff=3.2)
    donor, acceptor = _orient_bonds(n_oxygens, i, j, vectors, rng, n_loops)

    positions = []
    hydrogens = {o: [] for o in range(n_oxygens)}
    for b in range(len(i)):
        vector = vectors[b] if donor[b] == i[b] else -vectors[b]
        hydrogens[int(donor[b])].append(vector / np.linalg.norm(vector) * oh_distance)
    symbols = []
    for o in range(n_oxygens):
        positions.append(oxygens.positions[o])
        symbols.append("O")
        for h in hydrogens[o]:
            positions.append(oxygens.positions[o] + h)
            symbols.append("H")
    ice = Atoms(symbols, positions=positions, cell=oxygens.cell, pbc=True)
    ice.wrap()
    return ice
