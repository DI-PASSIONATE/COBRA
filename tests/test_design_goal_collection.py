"""Tests for the design-parameter catalogue and its factory functions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import skrf

from cobra.optimizers.design_goal import DesignGoal, DesignGoalChecker, GoalInputs
from cobra.optimizers.design_goal_collection import (
    MAX_PORTS,
    find_parameter,
    get_available_parameters,
    make_gain_db,
    make_isolation_db,
    make_power_dbm,
)
from cobra.spice_sim.base_simulator import SimulationResult
from cobra.spice_sim.simulation_type import SimulationType
from tests.conftest import make_context


def test_available_parameters_follow_the_port_count():
    names = {p.name for p in get_available_parameters(num_ports=2)}

    assert {"S21_dB", "S21", "K"} <= names
    assert "S31_dB" not in names
    assert get_available_parameters(0) == []
    assert find_parameter(f"S{MAX_PORTS + 1}{MAX_PORTS + 1}_dB") is None


def test_large_signal_parameter_names():
    """``config_runner._build_goal`` and the GUI both parse these exact shapes."""
    assert make_power_dbm("OUT").name == "Power_dBm[OUT]"
    assert make_gain_db("P2", sin_amplitude=0.2, z0=50.0, node="OUT").name == "Gain_dB[P2@OUT]"
    isolation = make_isolation_db("OUT")
    assert isolation.name == "Isolation_dB[OUT]"
    # The goal dialog hides the max value and only offers a single frequency.
    assert isolation.inputs == GoalInputs(
        max_value=False, frequency_required=True, single_frequency=True
    )


# ---------------------------------------------------------------------------
# Isolation
# ---------------------------------------------------------------------------

# Every bin carries I = 1 A, so P_w = 2*V and the isolation between two bins
# reduces to 10*log10(V_target / V_spur). DC is deliberately the strongest line.
_ISO_FREQS = [0.0, 10e9, 35e9, 95e9, 130e9]
_ISO_VOLTS = [100.0, 0.01, 1.0, 0.001, 0.0001]


def _hb_result(freqs=None, volts=None) -> SimulationResult:
    """An HB result with a ``V(OUT)``/``I(VOUT)`` probe pair."""
    freqs = _ISO_FREQS if freqs is None else freqs
    volts = _ISO_VOLTS if volts is None else volts
    frame = pd.DataFrame(
        {
            "FREQ": freqs,
            "Re(V(OUT))": volts,
            "Im(V(OUT))": np.zeros(len(freqs)),
            "Re(I(VOUT))": np.ones(len(freqs)),
            "Im(I(VOUT))": np.zeros(len(freqs)),
        }
    )
    return SimulationResult(dataframes={"run.HB.FD.csv": frame})


def test_isolation_is_the_margin_to_the_strongest_spur_excluding_dc():
    # Target 1.0 V against the strongest spur 0.01 V at 10 GHz -> 20 dB. Including
    # the 100 V DC line would give -20 dB instead.
    assert make_isolation_db("OUT").formula(_hb_result(), "35GHz") == pytest.approx(20.0)


def test_isolation_errors_explain_what_is_missing():
    with pytest.raises(ValueError, match="needs a target frequency"):
        make_isolation_db("OUT").formula(_hb_result(), None)
    with pytest.raises(ValueError, match="no line outside"):
        make_isolation_db("OUT").formula(_hb_result(freqs=[0.0, 35e9], volts=[100.0, 1.0]), "35GHz")


def test_coupling_is_defined_when_one_winding_is_above_its_resonance():
    frequency = skrf.Frequency(10, 10, 1, "GHz")
    z = np.array([[[1 + 100j, 30j], [30j, 1 - 50j]]])
    network = skrf.Network(frequency=frequency, z=z)
    parameter = find_parameter("k")
    assert parameter is not None

    k = parameter.formula(SimulationResult(network=network), None)

    assert np.asarray(k) == pytest.approx(30 / np.sqrt(100 * 50))


# ---------------------------------------------------------------------------
# Lumped-element parameters of the primary (Z11)
# ---------------------------------------------------------------------------

# 1 nH with 1 ohm in series, 100 fF across both: Im(Z11) turns capacitive at
# sqrt(1/(LC) - (R/L)^2) / (2 pi).
_R, _L, _C = 1.0, 1e-9, 100e-15
_SRF_GHZ = np.sqrt(1 / (_L * _C) - (_R / _L) ** 2) / (2 * np.pi) / 1e9


def _inductor_z11(f: np.ndarray) -> np.ndarray:
    omega = 2 * np.pi * f
    return 1 / (1 / (_R + 1j * omega * _L) + 1j * omega * _C)


def _inductor(f: np.ndarray, nports: int, z11: np.ndarray | None = None) -> SimulationResult:
    """The R-L-C inductor model (or *z11*) at port 1, weakly coupled to the model at port 2."""
    z = np.zeros((f.size, nports, nports), dtype=complex)
    z[:, 0, 0] = _inductor_z11(f) if z11 is None else z11
    if nports == 2:
        z[:, 1, 1] = _inductor_z11(f)
        z[:, 0, 1] = z[:, 1, 0] = 0.1j
    frequency = skrf.Frequency.from_f(f, unit="Hz")
    return SimulationResult(network=skrf.Network(frequency=frequency, z=z))


@pytest.mark.parametrize("nports", [1, 2])
def test_primary_parameters_read_z11(nports):
    f = np.linspace(1e9, 10e9, 10)
    result = _inductor(f, nports)
    z11 = _inductor_z11(f)

    def value(name: str) -> np.ndarray:
        parameter = find_parameter(name)
        assert parameter is not None
        return np.asarray(parameter.formula(result, None))

    assert value("Lp") == pytest.approx(np.imag(z11) / (2 * np.pi * f) * 1e9)
    assert value("Rp") == pytest.approx(np.real(z11))
    assert value("Qp") == pytest.approx(np.imag(z11) / np.real(z11))


@pytest.mark.parametrize("nports", [1, 2])
def test_srf_is_the_first_inductive_to_capacitive_crossing_from_dc(nports):
    parameter = find_parameter("SRF")
    assert parameter is not None

    srf = parameter.formula(_inductor(np.linspace(0.0, 30e9, 301), nports), None)

    assert srf == pytest.approx(_SRF_GHZ, abs=0.05)


@pytest.mark.parametrize("nports", [1, 2])
def test_srf_is_interpolated_between_sweep_points(nports):
    parameter = find_parameter("SRF")
    assert parameter is not None

    srf = parameter.formula(_inductor(np.linspace(1e9, 30e9, 30), nports), None)

    assert 15.0 < srf < 16.0


@pytest.mark.parametrize("nports", [1, 2])
def test_srf_ignores_reactance_noise_near_dc(nports):
    f = np.linspace(0.1e9, 30e9, 300)
    z11 = _inductor_z11(f)
    z11[:3] = np.real(z11[:3]) + 1j * np.array([1e-3, -1e-3, 1e-3])
    parameter = find_parameter("SRF")
    assert parameter is not None

    srf = parameter.formula(_inductor(f, nports, z11), None)

    assert srf == pytest.approx(_SRF_GHZ, abs=0.05)


def test_srf_is_nan_while_the_primary_stays_inductive():
    parameter = find_parameter("SRF")
    assert parameter is not None

    assert np.isnan(parameter.formula(_inductor(np.linspace(1e9, 10e9, 10), 1), None))


def test_one_port_goals_are_offered_and_checked():
    names = {p.name for p in get_available_parameters(num_ports=1)}
    assert {"Lp", "Rp", "Qp", "SRF"} <= names
    assert not {"Ls", "Rs", "Qs", "k"} & names

    def goal(name: str, **bounds) -> DesignGoal:
        parameter = find_parameter(name)
        assert parameter is not None
        return DesignGoal(parameter, **bounds)

    goals = [
        goal("Lp", frequency_range="1-5GHz", min_value=0.9),
        goal("Rp", frequency_range="1GHz", max_value=2.0),
        goal("Qp", frequency_range="5GHz", min_value=10.0),
        goal("SRF", min_value=15.0),
    ]
    results = {SimulationType.AC: _inductor(np.linspace(1e9, 30e9, 30), 1)}

    context = DesignGoalChecker(goals).check_goals(make_context(simulation_results=results))

    assert context.goal_achieved
    assert all(g.current_value is not None for g in goals)
