"""Ice-liquid coexistence: order parameter, ice fraction and the melting temperature."""

import numpy as np
import pandas as pd
import pytest
from ase import Atoms

from aiflow_nodes.atomistic.structure.ice import IceIh
from aiflow_nodes.atomistic.thermodynamics import ice_melting
from aiflow_nodes.atomistic.thermodynamics.ice_melting import (
    IceFraction,
    MeltingTemperatureFromRates,
)


@pytest.fixture(scope="module")
def ice():
    return IceIh._original_func(nx=2, ny=3, nz=2)


def _random_water(n_molecules=192, density=0.0334, seed=0):
    """Molecules at random places: no tetrahedral order at all."""
    rng = np.random.default_rng(seed)
    length = (n_molecules / density) ** (1 / 3)
    atoms = Atoms(
        "OH2" * n_molecules,
        cell=[length] * 3,
        pbc=True,
        positions=rng.random((3 * n_molecules, 3)) * length,
    )
    return atoms


def test_a_perfect_tetrahedron_has_order_parameter_one():
    from ase.build import bulk

    diamond = bulk("C", "diamond", a=3.567, cubic=True).repeat((2, 2, 2))
    diamond.set_chemical_symbols(["O"] * len(diamond))
    q, _, _ = ice_melting._tetrahedral_order(diamond)
    np.testing.assert_allclose(q, 1.0, atol=1e-12)


def test_ice_is_ice_like_everywhere(ice):
    assert IceFraction._original_func([ice])[0] == 1.0


def test_molecules_at_random_places_are_not_ice_like():
    assert IceFraction._original_func([_random_water()])[0] < 0.05


def test_a_half_melted_cell_has_a_fraction_near_one_half(ice):
    # replace the molecules of the middle third of y by random ones
    mixed = ice.copy()
    rng = np.random.default_rng(1)
    y = mixed.positions[:, 1]
    length = mixed.cell.lengths()[1]
    inside = (y > length / 3) & (y < 2 * length / 3)
    mixed.positions[inside] += rng.normal(scale=0.9, size=(inside.sum(), 3))
    fraction = IceFraction._original_func([mixed])[0]
    assert 0.3 < fraction < 0.8
    assert fraction < IceFraction._original_func([ice])[0]


def test_the_threshold_moves_the_fraction(ice):
    low = IceFraction._original_func([ice], threshold=0.5)[0]
    high = IceFraction._original_func([ice], threshold=1.001)[0]
    assert low == 1.0
    assert high == 0.0  # no molecule can exceed order parameter 1


def _rates(slope_of_temperature, temperatures=(240.0, 260.0, 280.0, 300.0)):
    rows = []
    for temperature in temperatures:
        time = np.linspace(1.0, 50.0, 12)
        slope = slope_of_temperature(temperature)
        rows.append(
            pd.DataFrame(
                {
                    "temperature": temperature,
                    "time": time,
                    "ice_fraction": 0.5 + slope * time,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_the_melting_temperature_is_found_between_growing_and_melting_runs():
    data = _rates(lambda t: -0.001 * (t - 272.0))
    t_melt, t_error, fig = MeltingTemperatureFromRates._original_func(data)
    assert t_melt == pytest.approx(272.0, abs=1e-6)  # interpolated between 260 and 280
    assert t_error == pytest.approx(10.0)
    assert len(fig.axes) == 2


def test_saturated_runs_below_the_melting_temperature_do_not_bias_the_result():
    # the ice fraction stays at 1 up to 340 K and falls from 360 K on: the slopes
    # are 0, 0, 0, negative, negative -- a line through them would cross zero far below
    temperatures = (300.0, 320.0, 340.0, 360.0, 380.0)
    data = _rates(lambda t: 0.0 if t < 350.0 else -0.01 * (t - 350.0), temperatures)
    t_melt, t_error, _ = MeltingTemperatureFromRates._original_func(data)
    assert t_melt == pytest.approx(350.0)  # the middle of 340 and 360
    assert t_error == pytest.approx(10.0)


def test_it_reports_no_melting_temperature_when_the_bracket_is_missing():
    every_run_melts = _rates(lambda t: -0.001 * (t - 200.0))
    none_melts = _rates(lambda t: 0.001 * (400.0 - t))
    for data in (every_run_melts, none_melts):
        t_melt, t_error, _ = MeltingTemperatureFromRates._original_func(data)
        assert np.isnan(t_melt) and np.isnan(t_error)


def test_noise_in_the_ice_fraction_does_not_turn_a_flat_run_into_melting():
    rng = np.random.default_rng(3)
    data = _rates(lambda t: -0.001 * (t - 272.0))
    data["ice_fraction"] += rng.normal(scale=0.03, size=len(data))
    # at 280 K the slope is -0.008/ps: it still melts; at 240 K it still grows
    t_melt, t_error, _ = MeltingTemperatureFromRates._original_func(data)
    assert 255.0 < t_melt < 285.0
    assert t_error <= 20.0


def test_the_start_of_the_run_is_left_out_of_the_fit():
    data = _rates(lambda t: -0.001 * (t - 272.0))
    # a large jump in the first frame (the interface equilibrating) must not matter
    data.loc[data["time"] == data["time"].min(), "ice_fraction"] += 0.4
    t_melt, _, _ = MeltingTemperatureFromRates._original_func(data, skip=0.2)
    assert t_melt == pytest.approx(272.0, abs=1e-6)


def test_lammps_is_taken_from_the_environment_or_the_path(monkeypatch):
    monkeypatch.setenv("ASE_LAMMPSRUN_COMMAND", "mpiexec -n 2 /opt/lmp")
    assert ice_melting._lammps_command() == ["mpiexec", "-n", "2", "/opt/lmp"]
    monkeypatch.delenv("ASE_LAMMPSRUN_COMMAND")
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/lmp")
    assert ice_melting._lammps_command() == ["/usr/bin/lmp"]
    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(RuntimeError, match="ASE_LAMMPSRUN_COMMAND"):
        ice_melting._lammps_command()


def test_a_missing_potential_file_is_named(tmp_path):
    with pytest.raises(ValueError, match="water.yace"):
        ice_melting._potential_path(str(tmp_path / "water.yace"))
