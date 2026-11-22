from typing import Literal

from aiflow.core import group_node


@group_node(
    "transition_temperature",
    "fig",
    "b2_diagnostics",
    "b19prime_diagnostics",
)
def B2B19PrimeTransitionTemperature(
    species_a: str = "Ni",
    species_b: str = "Ti",
    repeat_scalar: int = 4,
    repeat_x: int = 5,
    repeat_y: int = 4,
    repeat_z: int = 3,
    type_filter: Literal["all", "eam", "meam"] = "meam",
    name_filter: str = "Ko-W-S Ni-Ti",
    temperature: float = 240.0,
    temperature_stop: float = 500.0,
    n_equilibration_steps: int = 2000,
    n_switching_steps: int = 5000,
    n_iterations: int = 1,
    n_small_steps: int = 2000,
    thermostat_damping: float = 0.1,
    fit_order: int = 2,
):
    """B2 <-> B19' (austenite/martensite) transition temperature with calphy.

    Builds B2 and B19' cells of an equiatomic AB compound (default NiTi),
    repeats them into supercells, selects a LAMMPS potential, and runs a
    reversible-scaling solid free-energy sweep G(T) for each phase with
    identical settings (``melting_cycle=False`` for both legs, since both are
    solids).  The transition temperature is where the fitted G_B2(T) and
    G_B19'(T) curves cross.

    The window ``temperature``..``temperature_stop`` must bracket the
    transition; a crossing outside it is an extrapolation.  Check the
    returned diagnostics (``rs_max_dissipation`` < ~1e-4 eV/atom) via
    ``CalphyDiagnosticsTable`` / ``PlotCalphyHysteresis``.

    Returns
    -------
    transition_temperature : float
        Crossing temperature of the two G(T) curves in K.
    fig : Figure
        G(T) of both phases with the fitted crossing.
    b2_diagnostics, b19prime_diagnostics : CalphyDiagnostics
        Per-leg quality bundles.
    """
    from aiflow.core import Workflow

    from aiflow_nodes.atomistic.engine.lammps import GetPotential
    from aiflow_nodes.atomistic.property.calphy import (
        MD,
        CalcPhaseTransformationTemp,
        FindMeltingTemperature,
        InputClass,
        SolidFreeEnergyWithTemp,
    )
    from aiflow_nodes.atomistic.structure.build_intermetallic import (
        BinaryB2Bulk,
        BinaryB19PrimeBulk,
    )
    from aiflow_nodes.atomistic.structure.transform import Repeat, RepeatXYZ

    inner = Workflow("B2B19PrimeTransitionTemperature")

    inner.b2_unit_cell = BinaryB2Bulk(species_a=species_a, species_b=species_b)
    inner.b19prime_unit_cell = BinaryB19PrimeBulk(
        species_a=species_a, species_b=species_b
    )
    inner.b2_supercell = Repeat(
        structure=inner.b2_unit_cell, repeat_scalar=repeat_scalar
    )
    inner.b19prime_supercell = RepeatXYZ(
        structure=inner.b19prime_unit_cell,
        repeat_x=repeat_x,
        repeat_y=repeat_y,
        repeat_z=repeat_z,
    )

    inner.niti_potential = GetPotential(
        structure=inner.b2_unit_cell,
        type_filter=type_filter,
        name_filter=name_filter,
    )

    inner.md_settings = MD(
        n_small_steps=n_small_steps, thermostat_damping=thermostat_damping
    )
    inner.calphy_settings = InputClass(
        md=inner.md_settings,
        temperature=temperature,
        temperature_stop=temperature_stop,
        n_equilibration_steps=n_equilibration_steps,
        n_switching_steps=n_switching_steps,
        n_iterations=n_iterations,
        melting_cycle=False,
    )

    inner.b2_free_energy = SolidFreeEnergyWithTemp(
        inp=inner.calphy_settings,
        structure=inner.b2_supercell,
        potential=inner.niti_potential.outputs.potential_name,
        working_directory="calphy_niti_B2",
        store=True,
    )
    inner.b19prime_free_energy = SolidFreeEnergyWithTemp(
        inp=inner.calphy_settings,
        structure=inner.b19prime_supercell,
        potential=inner.niti_potential.outputs.potential_name,
        working_directory="calphy_niti_B19prime",
        store=True,
    )

    inner.crossing = FindMeltingTemperature(
        temp_solid=inner.b2_free_energy.outputs.temperature,
        fe_solid=inner.b2_free_energy.outputs.free_energy,
        temp_liquid=inner.b19prime_free_energy.outputs.temperature,
        fe_liquid=inner.b19prime_free_energy.outputs.free_energy,
        fit_order=fit_order,
    )
    inner.free_energy_plot = CalcPhaseTransformationTemp(
        temp_A=inner.b2_free_energy.outputs.temperature,
        fe_A=inner.b2_free_energy.outputs.free_energy,
        temp_B=inner.b19prime_free_energy.outputs.temperature,
        fe_B=inner.b19prime_free_energy.outputs.free_energy,
        fit_order=fit_order,
    )

    return (
        inner.crossing.outputs.T_melt,
        inner.free_energy_plot.outputs.fig,
        inner.b2_free_energy.outputs.diagnostics,
        inner.b19prime_free_energy.outputs.diagnostics,
    )
