"""Staging module: mark frozen atoms by LAMMPS atom type (new, 2026-11-25).

For a large crack specimen, `group ring id ...` (LammpsGroupFromStructure)
grows with the ring and is slow to write and to parse. MarkFrozenType
instead gives the FixAtoms atoms their own atom type(s), same element and
same potential parameters, so the group is one line:

    group ring type 2

It edits the bundle after CreateLammpsStructure:
- the data file text: `N atom types`, one extra Masses line per new type,
  and the type column of the frozen atoms' Atoms lines;
- a copy of the DataFrame potential: the element of each new type is
  appended to the `pair_coeff * * ...` line (and `mass` lines are copied).

The potential's Species list stays as it is. lammpsparser builds an
element -> type dict from it, so a repeated element would collapse (every
atom type 2, header `1 atom types`). Its output parser does not use the
types for positions, forces, energies or pressures; only generic["indices"]
shows the new type for the frozen atoms.

The FixAtoms constraint stays on the structure (CrackStepResult checks the
ring with it). Wire `group`/`group_id` as LammpsGroupFromStructure's.
Move into atomistic/engine/ once tested.
"""

from __future__ import annotations

import re

from aiflow.core import as_function_node

from aiflow_nodes.atomistic.engine.lammps import LammpsIOBundle

_TYPES_LINE = re.compile(r"^(\s*)(\d+)(\s+atom types.*)$")


def _single_word(name: str, value) -> str:
    value = str(value).strip()
    if not value or any(c.isspace() for c in value):
        raise ValueError(f"{name} must be a single non-empty word, got {value!r}")
    return value


def _frozen_indices(structure):
    from ase.constraints import FixAtoms

    other = [c for c in structure.constraints if not isinstance(c, FixAtoms)]
    if other:
        raise ValueError(f"only FixAtoms is handled, the structure also has {other}")
    fixed = sorted({int(i) for c in structure.constraints for i in c.get_indices()})
    if not fixed:
        raise ValueError(
            "the structure has no FixAtoms constraint: apply FreezeOuterRing first"
        )
    return fixed


def _section_start(lines, name: str) -> int:
    """Index of the line that is the section keyword `name` (e.g. "Masses")."""
    hits = [i for i, ln in enumerate(lines) if ln.split("#")[0].strip() == name]
    if len(hits) != 1:
        raise ValueError(
            f"expected one '{name}' section in the data file, found {len(hits)}"
        )
    return hits[0]


def _section_rows(lines, start: int):
    """Indices of the non-blank rows of the section whose keyword is at
    `start`: one blank line follows the keyword, the rows run to the next
    blank line."""
    i = start + 1
    while i < len(lines) and not lines[i].strip():
        i += 1
    rows = []
    while i < len(lines) and lines[i].strip():
        rows.append(i)
        i += 1
    return rows


def mark_frozen_types(data: str, frozen, symbols, species):
    """The data file text with the frozen atoms on new types.

    `frozen`: 0-based atom indices; `symbols`: the structure's chemical
    symbols (atom order = data file order); `species`: the potential's
    element list (type k = species[k - 1]). Each element among the frozen
    atoms gets one new type, numbered after the existing ones in `species`
    order. Returns (data, new_types {element: type}). Plain function, for tests.
    """
    lines = data.splitlines(keepends=True)
    n_types = len(species)

    hits = [i for i, ln in enumerate(lines) if _TYPES_LINE.match(ln.rstrip("\n"))]
    if len(hits) != 1:
        raise ValueError(
            f"expected one 'atom types' line in the data file, found {len(hits)}"
        )
    m = _TYPES_LINE.match(lines[hits[0]].rstrip("\n"))
    if int(m.group(2)) != n_types:
        raise ValueError(
            f"the data file has {m.group(2)} atom types, the potential {n_types} "
            f"species {list(species)} (already marked?)"
        )

    frozen_elements = {symbols[i] for i in frozen}
    missing = frozen_elements - set(species)
    if missing:
        raise ValueError(
            f"frozen atoms of {sorted(missing)} are not in the potential's species"
        )
    new_types = {}
    for el in species:
        if el in frozen_elements and el not in new_types:
            new_types[el] = n_types + 1 + len(new_types)
    type_of = {el: species.index(el) + 1 for el in species}

    # Masses: copy the line of each frozen element's type for its new type
    mass_rows = _section_rows(lines, _section_start(lines, "Masses"))
    mass_by_type = {}
    for r in mass_rows:
        tok = lines[r].split()
        mass_by_type[int(tok[0])] = tok[1]
    if sorted(mass_by_type) != list(range(1, n_types + 1)):
        raise ValueError(
            f"Masses lists types {sorted(mass_by_type)}, expected 1..{n_types}"
        )
    extra = [
        f"{t:3d} {mass_by_type[type_of[el]]}  # ({el}) \n"
        for el, t in new_types.items()
    ]

    # Atoms: rewrite the type column of the frozen atoms
    atom_rows = _section_rows(lines, _section_start(lines, "Atoms"))
    if len(atom_rows) != len(symbols):
        raise ValueError(
            f"the data file has {len(atom_rows)} atom lines, the structure {len(symbols)} atoms"
        )
    first = lines[atom_rows[0]].split(maxsplit=2)
    last = lines[atom_rows[-1]].split(maxsplit=2)
    if int(first[0]) != 1 or int(last[0]) != len(symbols):
        raise ValueError("atom ids in the data file are not 1..N in structure order")
    for i in frozen:
        r = atom_rows[i]
        atom_id, atom_type, rest = lines[r].split(maxsplit=2)
        if int(atom_id) != i + 1 or int(atom_type) != type_of[symbols[i]]:
            raise ValueError(
                f"data file line {r + 1} is atom {atom_id} of type {atom_type}, "
                f"expected atom {i + 1} of type {type_of[symbols[i]]}"
            )
        lines[r] = f"{atom_id} {new_types[symbols[i]]} {rest}"

    lines[hits[0]] = f"{m.group(1)}{n_types + len(new_types)}{m.group(3)}\n"
    insert_at = mass_rows[-1] + 1
    lines[insert_at:insert_at] = extra
    return "".join(lines), new_types


def extend_pair_coeff(config, species, new_types):
    """Config lines with the element of each new type appended to the single
    `pair_coeff * * ...` line, whose last tokens must be `species`. `mass <t>`
    lines are copied for the new types. Plain function, for tests."""
    styles = [
        ln.split()[1]
        for ln in config
        if ln.split()[:1] == ["pair_style"] and len(ln.split()) > 1
    ]
    if any(s.startswith("hybrid") for s in styles):
        raise ValueError("pair_style hybrid is not handled")
    coeff = [i for i, ln in enumerate(config) if ln.split()[:1] == ["pair_coeff"]]
    if len(coeff) != 1:
        raise ValueError(f"expected one pair_coeff line, found {len(coeff)}")
    tok = config[coeff[0]].split()
    n = len(species)
    if tok[1:3] != ["*", "*"] or tok[-n:] != list(species):
        raise ValueError(
            f"pair_coeff must be '* * ... {' '.join(species)}' (one element per type), "
            f"got {config[coeff[0]].strip()!r}"
        )
    type_of = {el: species.index(el) + 1 for el in species}
    out = []
    for i, ln in enumerate(config):
        if i == coeff[0]:
            out.append(" ".join(tok + list(new_types)) + "\n")
            continue
        out.append(ln)
        t = ln.split()
        if t[:1] == ["mass"] and len(t) >= 3:
            for el, new in new_types.items():
                if t[1] == str(type_of[el]):
                    out.append(" ".join(["mass", str(new)] + t[2:]) + "\n")
    return out


@as_function_node(["io_bundle", "group", "group_id"])
def MarkFrozenType(io_bundle: LammpsIOBundle, group_id: str = "ring"):
    """Put the FixAtoms atoms of `io_bundle.structure` on their own atom
    type(s) and return `group <group_id> type <t ...>`, a one-line group in
    place of LammpsGroupFromStructure's id list.

    Each element among the frozen atoms gets a new type (for W: type 2), with
    the same mass and the same potential parameters (its element is appended
    to `pair_coeff * * ...`). Use it right after CreateLammpsStructure and
    feed its `io_bundle` to the section nodes, so LammpsPotential writes the
    extended pair_coeff.

    Needs atom_style atomic and a DataFrame potential (an InputPotential or a
    potential table row) with one `pair_coeff * * <files> <elements>` line,
    as for MEAM, eam/alloy, eam/fs or Tersoff. Raises otherwise, or if the
    bundle is already marked.
    """
    import copy

    import pandas as pd

    from aiflow_nodes.PotentialNodes import resolve_potential

    group_id = _single_word("group_id", group_id)
    if group_id == "all":
        raise ValueError("group_id 'all' is LAMMPS's built-in group; pick another name")
    if io_bundle.atom_style != "atomic":
        raise ValueError(
            f"atom_style {io_bundle.atom_style!r} not handled, only 'atomic'"
        )
    if not io_bundle.lammps_structure_string:
        raise ValueError(
            "the bundle has no data file text: use CreateLammpsStructure first"
        )
    potential = resolve_potential(io_bundle.potential)
    if not isinstance(potential, pd.DataFrame):
        raise ValueError(
            "MarkFrozenType needs a DataFrame potential (InputPotential with the "
            f"DataFrame fields), got the potential name {potential!r}"
        )

    io_bundle = copy.deepcopy(io_bundle)
    structure = io_bundle.structure
    species = [str(s) for s in potential.iloc[0]["Species"]]
    if len(set(species)) != len(species):
        raise ValueError(f"the potential's species {species} repeat an element")

    data, new_types = mark_frozen_types(
        io_bundle.lammps_structure_string,
        _frozen_indices(structure),
        structure.get_chemical_symbols(),
        species,
    )
    config = extend_pair_coeff(list(potential.iloc[0]["Config"]), species, new_types)

    potential = potential.copy()
    potential.at[potential.index[0], "Config"] = config
    io_bundle.potential = potential
    io_bundle.lammps_structure_string = data

    types = " ".join(str(t) for t in new_types.values())
    group = f"group {group_id} type {types}\n"
    return io_bundle, group, group_id
