import os
from typing import TYPE_CHECKING

import numpy as np
import skrf as rf
from onnxruntime import InferenceSession

from cobra.configuration.configuration import ConfigurationError
from cobra.stages.base_stage import COBRABaseStage
from cobra.stages.surrogate_metadata import (
    FeasibilityConstraints,
    SurrogateMetadata,
    surrogate_port_count,
)

if TYPE_CHECKING:
    from cobra.optimization_context import OptimizationContext

#: Spacing of the inference grid, in Hz.
FREQUENCY_STEP = 1e9
#: Extra points below the first step (Hz), the sub-GHz points ORCA's presets simulate. A fit
#: that drops the 0 Hz point, as snp2le does, otherwise extrapolates the DC resistance from
#: the first step (median error 16% instead of 10% on ORCA inductors).
LOW_FREQUENCIES = (10e6, 20e6, 100e6, 200e6, 300e6, 500e6, 700e6)


def clean_dc_point(ntwk: rf.Network, windings: list[list[int]]) -> rf.Network:
    """A copy of *ntwk* whose 0 Hz point is that of ideal windings: resistive, with no path to
    ground and no connection between windings.

    At DC a winding is a resistance between its terminals, *windings* (ports, 1-based), and
    a port in no winding is open. The prediction's own 0 Hz point is not: windings are near
    shorts there, so a small S error is a large admittance error, which leaks to ground
    (enough to shift a bias current) or couples windings by up to 1 S. The clean point keeps
    the predicted conductances inside each winding, every row summing to zero. *ntwk* comes
    back unchanged without a 0 Hz point or with a port shorted at DC.
    """
    if not len(ntwk.f) or ntwk.f[0] != 0:
        return ntwk
    s0 = np.real(ntwk.s[0])
    s0 = (s0 + s0.T) / 2
    if np.linalg.cond(np.eye(ntwk.nports) + s0) > 1e12:
        return ntwk
    z0 = ntwk.z0[:1]
    y0 = np.real(rf.network.s2y(s0[np.newaxis], z0)[0])
    clean = np.zeros_like(y0)
    for winding in windings:
        ports = np.array(winding) - 1
        clean[np.ix_(ports, ports)] = y0[np.ix_(ports, ports)]
    np.fill_diagonal(clean, 0.0)
    np.fill_diagonal(clean, -clean.sum(axis=1))
    out = ntwk.copy()
    out.s[0] = rf.network.y2s(clean[np.newaxis], z0)[0]
    return out


def inference_frequencies(frequency_range: tuple[float, float]) -> np.ndarray:
    """The frequencies (Hz) the surrogate is evaluated at: *frequency_range* in ``FREQUENCY_STEP`` steps,
    plus the ``LOW_FREQUENCIES`` that fall between its lower end and the first step.
    """
    low, high = frequency_range
    steps = np.arange(low, high + FREQUENCY_STEP / 2, FREQUENCY_STEP)
    extra = [f for f in LOW_FREQUENCIES if low < f < low + FREQUENCY_STEP and f <= high]
    return np.sort(np.concatenate((steps, extra)))


class EMSurrogateStage(COBRABaseStage):
    """
    EM Surrogate Stage - This stage performs the EM simulation using a surrogate model.
    It takes the current design state, runs the surrogate model, and updates the design state with the new EM results.
    """

    def __init__(self, em_surrogate_model: list[str], component_names: list[str] | None = None):
        self.em_surrogate_model = em_surrogate_model

        # Touchstone components store their file path; ONNX components an InferenceSession.
        self.session: list[str | InferenceSession] = []
        self.is_touchstone: list[bool] = []
        # Band each ONNX model is evaluated over; None for Touchstone components.
        self.frequency_ranges: list[tuple[float, float] | None] = []
        # Geometries each ONNX model was trained on; None for Touchstone components.
        self.constraints: list[FeasibilityConstraints | None] = []
        # Ports of each winding an ONNX model declares, to clean its 0 Hz point; empty if none.
        self.windings: list[list[list[int]]] = []
        # Palace result each ONNX model was trained on, for EM fine-tuning; None if undeclared.
        self.touchstone_types: list[str | None] = []
        for model_path in em_surrogate_model:
            if str(model_path).lower().endswith((*tuple(f".s{i}p" for i in range(1, 10)), ".snp")):
                self.session.append(model_path)
                self.is_touchstone.append(True)
                self.frequency_ranges.append(None)
                self.constraints.append(None)
                self.windings.append([])
                self.touchstone_types.append(None)
            else:
                session = InferenceSession(model_path)
                geometry_inputs = [node.name for node in session.get_inputs() if node.name != "frequency"]
                try:
                    metadata = SurrogateMetadata.from_session(session)
                    constraints = FeasibilityConstraints(metadata.constraints, geometry_inputs)
                except ConfigurationError as exc:
                    raise ConfigurationError(f"{model_path}: {exc}") from exc
                frequency_range = metadata.frequency_range
                if frequency_range is None:
                    raise ConfigurationError(
                        f"{model_path} declares no usable frequency range in its metadata; COBRA needs "
                        "input_parameter_ranges.frequency (0 <= min < max, in Hz, as written by ORCA) "
                        "to know the band the surrogate is valid over."
                    )
                if metadata.windings:
                    n_ports = surrogate_port_count(node.name for node in session.get_outputs()) or 0
                    if any(port > n_ports for winding in metadata.windings for port in winding):
                        raise ConfigurationError(
                            f"{model_path} declares windings {metadata.windings} beyond its {n_ports} ports."
                        )
                self.session.append(session)
                self.is_touchstone.append(False)
                self.frequency_ranges.append(frequency_range)
                self.constraints.append(constraints)
                self.windings.append(metadata.windings)
                self.touchstone_types.append(metadata.touchstone_type)

        self.component_names = component_names or []

    def infeasible_components(self, model_parameters: dict) -> dict[str, list[str]]:
        """The violated ``input_constraints`` of every ONNX component, by component name.

        Empty when every component's geometry lies in the region its model was
        trained on.
        """
        infeasible = {}
        for constraints, comp_name in zip(self.constraints, self.component_names, strict=True):
            if constraints is None:
                continue
            violated = constraints.violated(self._component_parameters(model_parameters, comp_name))
            if violated:
                infeasible[comp_name] = violated
        return infeasible

    def touchstone_networks(self) -> dict[str, rf.Network]:
        """The fixed network of every Touchstone component, by component name."""
        return {
            comp_name: rf.Network(str(session), name=comp_name)
            for session, is_ts, comp_name in zip(
                self.session, self.is_touchstone, self.component_names, strict=True
            )
            if is_ts
        }

    @staticmethod
    def _component_parameters(params: dict, comp_name: str) -> dict:
        """The model inputs of *comp_name*: its ``comp:name`` entries and the unscoped ones."""
        comp_params = {}
        for k, v in params.items():
            if ":" in k:
                comp, p_name = k.split(":", 1)
                if comp == comp_name:
                    comp_params[p_name] = v
            else:
                comp_params[k] = v
        return comp_params

    def run(self, context: "OptimizationContext") -> "OptimizationContext":
        params = context.model_parameters
        results_dir = context.results_dir
        context.predicted_networks = []
        for session, is_ts, frequency_range, windings, comp_name in zip(
            self.session, self.is_touchstone, self.frequency_ranges, self.windings, self.component_names, strict=True
        ):
            if is_ts or frequency_range is None:  # both mean a Touchstone component
                ntwk = rf.Network(str(session))
            else:
                comp_params = self._component_parameters(params, comp_name)
                ntwk = self.inference_snp(session, comp_params, frequency_range)
                if windings:
                    ntwk = clean_dc_point(ntwk, windings)

            ntwk.name = comp_name
            context.predicted_networks.append(ntwk)

        for ntwk in context.predicted_networks:
            # e.g., predictions could be named X1.s2p, X2.s4p, etc. depending on components and ports
            num_ports = ntwk.number_of_ports
            ntwk.write_touchstone(os.path.join(results_dir, f"{ntwk.name}_predicted.s{num_ports}p"))
        return context


    def inference_snp(
        self,
        session,
        input_params: dict,
        frequency_range: tuple[float, float],
    ) -> rf.Network:
        """
        Runs inference on the model for the given geometry parameters over *frequency_range* and returns the predicted S-parameters as a network.
        """
        # Check compatability of input parameters with model input
        for param_name in input_params:
            if param_name not in [node.name for node in session.get_inputs()]:
                raise ValueError(f"Input parameter '{param_name}' is not compatible with the model input.")

        input_names = list(input_params)
        input_values = np.array([input_params[name] for name in input_names], dtype=np.float32)

        frequency_points = inference_frequencies(frequency_range)

        # Create batched input by repeating the input parameters for each frequency point and adding the frequency as an additional feature
        batched_input = np.repeat(input_values[np.newaxis, :], len(frequency_points), axis=0)

        # Build feed_dict
        feed_dict = {}

        # Process geometry parameters
        for i, param_name in enumerate(input_names):
            feed_dict[param_name] = batched_input[:, i].reshape(-1, 1).astype(np.float32)

        # Process frequency
        feed_dict["frequency"] = (frequency_points).reshape(-1, 1).astype(np.float32)

        # Run inference
        output_names = [node.name for node in session.get_outputs()]

        # Actual inference
        outputs = session.run(output_names, feed_dict)
        output_dict = dict(zip(output_names, outputs, strict=True))

        _, ntwk, _ = self.s_param_dict_to_network(output_dict, frequency_points)

        return ntwk

    def s_param_dict_to_network(
        self,
        s_param_dict: dict, frequencies: np.ndarray
    ) -> tuple[int, rf.Network, dict]:
        """
        Build a network from the model's ``S<i><j>_real``/``_imag`` outputs.

        Accepts the full N x N matrix and the upper triangle only (ORCA's
        ``UpperTriangleReImCodec``), whose missing lower triangle is filled from its
        transpose. See :func:`surrogate_port_count` for how the port count is found.
        """
        N = surrogate_port_count(s_param_dict)  # number of ports
        if N is None:
            raise ValueError(
                f"Model outputs {', '.join(s_param_dict)} are not the S<i><j>_real/_imag entries "
                "of a full or upper-triangle S-matrix."
            )

        num_freq = len(frequencies)

        # Check frequency length
        if num_freq < 1:
            raise ValueError("Frequency array must have at least one element.")

        # Initialize S-matrix of shape (nb_f, N, N)
        S = np.zeros((num_freq, N, N), dtype=np.complex64)

        # Fill S-matrix
        for i in range(N):
            for j in range(N):
                name = f"S{i + 1}{j + 1}" if f"S{i + 1}{j + 1}_real" in s_param_dict else f"S{j + 1}{i + 1}"
                real = np.asarray(s_param_dict[f"{name}_real"]).reshape(-1)
                imag = np.asarray(s_param_dict[f"{name}_imag"]).reshape(-1)

                if real.shape[0] != num_freq or imag.shape[0] != num_freq:
                    raise ValueError(
                        f"S{i + 1}{j + 1} length mismatch with frequency array."
                    )
                S[:, i, j] = real + 1j * imag  # note: frequency as first dimension

        frequencies = frequencies / 1e9  # convert to GHz for skrf compatibility

        # Create skrf Network object
        ntwk = rf.Network(frequency=frequencies, s=S, f_unit="GHz")

        merged_output = {}
        for i in range(N):
            for j in range(N):
                merged_output[f"S{i + 1}{j + 1}"] = S[:, i, j]


        return N, ntwk, merged_output
