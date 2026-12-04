"""Tests for the passivity enforcement of the Xyce backend's scikit-rf vector fit."""

from __future__ import annotations

import importlib
import warnings
from typing import TYPE_CHECKING

import skrf as rf
from skrf.vectorFitting import VectorFitting

from tests.conftest import skrf_medium

if TYPE_CHECKING:
    import pytest

# The package re-exports the function vector_fit under the module's name.
vector_fit_module = importlib.import_module("cobra.spice_sim.vector_fit")


def _fitted_orders(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record the model order of every fit scikit-rf's ``vector_fit`` makes from now on."""
    orders: list[int] = []
    fit = VectorFitting.vector_fit

    def spy(self: VectorFitting, *args, **kwargs) -> None:
        fit(self, *args, **kwargs)
        orders.append(vector_fit_module._model_order(self))

    monkeypatch.setattr(VectorFitting, "vector_fit", spy)
    return orders


def test_each_refit_lowers_the_model_order_by_two(monkeypatch):
    """A complex pole counts twice in the model order; each refit has 2 states fewer."""
    network = rf.data.ring_slot
    vf = VectorFitting(network)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vf.vector_fit(n_poles_real=4, n_poles_cmplx=3)
    orders = _fitted_orders(monkeypatch)
    monkeypatch.setattr(vector_fit_module, "_try_enforce", lambda *_, **__: None)
    monkeypatch.setattr(VectorFitting, "is_passive", lambda *_, **__: False)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vector_fit_module._enforce_passivity(vf, network)

    assert vector_fit_module._model_order(vf) == 10
    assert orders == [8, 6, 4, 2]


def test_a_refit_reaches_a_passive_model_of_lower_order(monkeypatch):
    """ring_slot's auto-fit stays non-passive after enforcement, a refit of lower order does not."""
    monkeypatch.setattr(vector_fit_module, "_MAX_MATRIX_OPS", 100_000)
    network = rf.data.ring_slot
    vf = VectorFitting(network)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vf.auto_fit()
        order = vector_fit_module._model_order(vf)
        fitted = vector_fit_module._enforce_passivity(vf, network)

    assert fitted is not vf
    assert fitted.is_passive()
    assert vector_fit_module._model_order(fitted) == order - 2


def test_without_a_passive_refit_the_auto_fit_is_used_as_it_was(monkeypatch, caplog):
    """Enforcement changes the fit in place; when it fails, that damaged fit is not the result."""
    monkeypatch.setattr(vector_fit_module, "_MAX_MATRIX_OPS", 100_000)
    frequency = rf.Frequency(1, 20, 41, "GHz")
    media = skrf_medium(frequency)
    network = media.line(30, "deg") ** media.shunt_capacitor(0.2e-12)
    vf = VectorFitting(network)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vf.auto_fit()
        rms = vf.get_rms_error()
        with caplog.at_level("WARNING"):
            fitted = vector_fit_module._enforce_passivity(vf, network)

    assert "could not achieve passivity" in caplog.text
    assert fitted.get_rms_error() == rms
