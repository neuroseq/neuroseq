import json
import zipfile
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np

from neuroseq.core.inputs import values_hash
from neuroseq.data import CurveData
from neuroseq.data import Experiment
from neuroseq.data import InputData
from neuroseq.data import InputSegment
from neuroseq.data import SpikeData
from neuroseq.data import SynapseData
from neuroseq.data import TraceData
from neuroseq.segmentation import AOIRole
from neuroseq.segmentation import AreasOfInterestConfig
from neuroseq.segmentation import CircleAOI
from neuroseq.segmentation import Segmentation
from neuroseq.segmentation import SquareAOI
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim_timing import ensure_2d_stim_values

# Cellpose images and masks were stored upside down before issue #601, to suit
# a display quirk. Results saved since are marked with their orientation.
SEGMENTATION_ORIENTATION = "top_down"


def _from_flipped_storage(result: Segmentation) -> Segmentation:
    """Return a Cellpose result saved before #601 in its raw orientation."""

    def unflip(array: np.ndarray | None) -> np.ndarray | None:
        return None if array is None else np.ascontiguousarray(np.flipud(array))

    result.label_image = unflip(result.label_image)  # type: ignore[assignment]
    result.overlay_image = unflip(result.overlay_image)  # type: ignore[assignment]
    result.background_image = unflip(result.background_image)
    return result


#: Extra JSON codecs registered by substrate packages (simulator: "!Quantity"),
#: so this module needs no substrate imports. Encoders run before the generic
#: cases, since e.g. a simulator Quantity is also an ndarray.
ArraySaver = Callable[[str, np.ndarray], str]
ArrayLoader = Callable[[str], np.ndarray]
_EXTRA_ENCODERS: list[tuple[str, type, Callable[[Any, ArraySaver], dict]]] = []
_EXTRA_DECODERS: dict[str, Callable[[dict, ArrayLoader], Any]] = {}


def register_json_codec(
    tag: str,
    type_: type,
    encode: Callable[[Any, ArraySaver], dict],
    decode: Callable[[dict, ArrayLoader], Any],
) -> None:
    """Teach the project archive's JSON codec a new object type.

    ``encode(obj, save_array)`` returns a JSON dict (``save_array(name,
    array)`` stores an array and returns the path to put in the dict);
    the tag is added to it. ``decode(dct, load_array)`` rebuilds the object.
    A tagged dict whose codec is not registered stays a plain dict.
    """
    if tag in _EXTRA_DECODERS:
        return
    _EXTRA_ENCODERS.append((tag, type_, encode))
    _EXTRA_DECODERS[tag] = decode


def _to_seconds(value: float | int) -> float:
    return float(value)


def _save_array(zf: zipfile.ZipFile, name: str, array: np.ndarray) -> str:
    npy_buffer = BytesIO()
    np.save(npy_buffer, array)
    npy_buffer.seek(0)
    # check if name already exists in the zipfile and if so add a suffix until it is unique
    original_name = name
    suffix_counter = 1
    while name in zf.namelist():
        name = f"{original_name}_{suffix_counter}"
        suffix_counter += 1
    zf.writestr(name, npy_buffer.getvalue())
    return name


def _save_shared_array(zf: zipfile.ZipFile, array: np.ndarray) -> str:
    """Save ``array`` under its content hash (``inputs/<sha256>.npy``); an
    equal array already in the archive is reused, so a block delivered many
    times is stored once."""
    name = f"inputs/{values_hash(array)}.npy"
    if name not in zf.namelist():
        npy_buffer = BytesIO()
        np.save(npy_buffer, np.ascontiguousarray(array))
        zf.writestr(name, npy_buffer.getvalue())
    return name


def _aoi_to_json(config: AreasOfInterestConfig | None) -> dict | None:
    if config is None:
        return None
    return {
        "square": {
            "enabled": bool(config.square.enabled),
            "role": config.square.role.value,
            "x": float(config.square.x),
            "y": float(config.square.y),
            "side": float(config.square.side),
        },
        "circle": {
            "enabled": bool(config.circle.enabled),
            "role": config.circle.role.value,
            "cx": float(config.circle.cx),
            "cy": float(config.circle.cy),
            "diameter": float(config.circle.diameter),
        },
        "show_shapes": bool(config.show_shapes),
        "coordinate_mode": str(config.coordinate_mode),
    }


def _aoi_from_json(config: dict | None) -> AreasOfInterestConfig | None:
    if config is None:
        return None
    square = config["square"]
    circle = config["circle"]
    return AreasOfInterestConfig(
        square=SquareAOI(
            enabled=bool(square["enabled"]),
            role=AOIRole(square["role"]),
            x=float(square["x"]),
            y=float(square["y"]),
            side=float(square["side"]),
        ),
        circle=CircleAOI(
            enabled=bool(circle["enabled"]),
            role=AOIRole(circle["role"]),
            cx=float(circle["cx"]),
            cy=float(circle["cy"]),
            diameter=float(circle["diameter"]),
        ),
        show_shapes=bool(config.get("show_shapes", True)),
        coordinate_mode=str(config.get("coordinate_mode", "pixels")),
    )


def _json_encoder_factory(zf: zipfile.ZipFile):
    """
    Factory function that creates a JSON encoder class that can handle neuroseq and simulator objects.

    The encoder saves any numpy it encounters as .npy files in the provided zipfile.
    """

    class NeuroseqJSONEncoder(json.JSONEncoder):
        def default(self, obj):
            for tag, type_, encode in _EXTRA_ENCODERS:
                if isinstance(obj, type_):
                    return {
                        tag: True,
                        **encode(obj, lambda n, a: _save_array(zf, n, a)),
                    }
            match obj:
                case Experiment():
                    return {
                        "!Experiment": True,
                        "name": obj.name,
                        "duration": obj.duration,
                        "timepoints": obj.timepoints,
                        "data": obj.data,
                        "description": obj.description,
                        "network_id": obj.network_id,
                        "runs": obj.runs,
                        "kinds": obj.kinds,
                    }
                case InputData():
                    return {
                        "!InputData": True,
                        "name": obj.name,
                        "units": obj.units,
                        "dt": obj.dt,
                        "channel_neurons": list(obj.channel_neurons),
                        "stim_type": int(obj.stim_type),
                        "segments": [
                            {
                                "t0_s": float(seg.t0_s),
                                "values": _save_shared_array(zf, seg.values),
                                "run_id": seg.run_id,
                                "protocol": seg.protocol,
                                "protocol_hash": seg.protocol_hash,
                                "gain": float(seg.gain),
                            }
                            for seg in obj.segments
                        ],
                    }
                case CurveData():
                    return {
                        "!CurveData": True,
                        "name": obj.name,
                        "x": _save_array(zf, f"_{obj.name}_curve_x", obj.x),
                        "y": _save_array(zf, f"_{obj.name}_curve_y", obj.y),
                        "x_label": obj.x_label,
                        "x_units": obj.x_units,
                        "y_label": obj.y_label,
                        "y_units": obj.y_units,
                    }
                case SynapseData():
                    return {
                        "!SynapseData": True,
                        "name": obj.name,
                        "values": _save_array(zf, f"_{obj.name}_values", obj.values),
                        "timestamps": _save_array(
                            zf, f"_{obj.name}_timestamps", obj.timestamps
                        ),
                    }
                case TraceData():
                    raw_roi_ids_path = (
                        None
                        if obj.raw_roi_ids is None
                        else _save_array(
                            zf, f"_{obj.name}_raw_cellpose_ids", obj.raw_roi_ids
                        )
                    )
                    return {
                        "!TraceData": True,
                        "name": obj.name,
                        "traces": _save_array(zf, f"_{obj.name}_traces", obj.traces),
                        "indices": _save_array(zf, f"_{obj.name}_indices", obj.indices),
                        "units": obj.units,
                        "dt": obj.dt,
                        "raw_cellpose_ids": raw_roi_ids_path,
                    }
                case SpikeData():
                    raw_roi_ids_path = (
                        None
                        if obj.raw_roi_ids is None
                        else _save_array(
                            zf,
                            f"_{obj.name}_spike_raw_cellpose_ids",
                            obj.raw_roi_ids,
                        )
                    )
                    return {
                        "!SpikeData": True,
                        "name": obj.name,
                        "spike_indices": _save_array(
                            zf, f"_{obj.name}_spike_indices", obj.spike_indices
                        ),
                        "spike_times": _save_array(
                            zf, f"_{obj.name}_spike_times", obj.spike_times
                        ),
                        "raw_cellpose_ids": raw_roi_ids_path,
                    }
                case StimArray():
                    return {
                        "!StimArray": True,
                        "name": obj.name,
                        "stim_type": obj.stim_type,
                        "values": _save_array(zf, obj.name, obj.values),
                        "units": obj.units,
                        "dt": obj.dt,
                    }
                case Segmentation():
                    segmentation_path = _save_array(
                        zf, "cellpose_segmentation", obj.label_image
                    )
                    overlay_path = _save_array(
                        zf, "cellpose_overlay", obj.overlay_image
                    )
                    original_ids_path = None
                    if obj.roi_ids is not None:
                        original_ids_path = _save_array(
                            zf, "cellpose_original_ids", obj.roi_ids
                        )
                    background_image_path = None
                    if obj.background_image is not None:
                        background_image_path = _save_array(
                            zf, "cellpose_background", obj.background_image
                        )
                    return {
                        "!CellposeImportResult": True,
                        "orientation": SEGMENTATION_ORIENTATION,
                        "image_path": str(obj.image_path),
                        "segmentation_array": segmentation_path,
                        "overlay_image": overlay_path,
                        "trace_data": obj.trace_data,
                        "spike_data": obj.spike_data,
                        "original_cellpose_ids": original_ids_path,
                        "stimulus_to_cellpose_mapping": obj.stimulus_to_roi,
                        "mapping_strategy": obj.mapping_strategy,
                        "linear_offset": obj.linear_offset,
                        "aoi_config": _aoi_to_json(obj.aoi_config),
                        "segmentation_path": (
                            None
                            if obj.segmentation_path is None
                            else str(obj.segmentation_path)
                        ),
                        "background_image": background_image_path,
                        "display_range": (
                            None
                            if obj.display_range is None
                            else [int(v) for v in obj.display_range]
                        ),
                    }
                case np.ndarray():
                    return {"!Ndarray": True, "value": _save_array(zf, "ndarray", obj)}
                case _:
                    return super().default(obj)

    return NeuroseqJSONEncoder


def _object_hook_factory(zf: zipfile.ZipFile):
    """
    Factory function that creates an object_hook that can reconstruct neuroseq and simulator objects.

    Any numpy arrays are loaded from the corresponding .npy file in the provided zipfile.
    """

    def load_array(path: str, _zf=zf) -> np.ndarray:
        with _zf.open(path) as fp:
            return np.load(fp)

    # Content-addressed blobs (delivered input) load once and are shared.
    shared: dict[str, np.ndarray] = {}

    def load_shared(path: str) -> np.ndarray:
        if path not in shared:
            shared[path] = load_array(path)
        return shared[path]

    def neuroseq_object_hook(dct: dict, _zf=zf):
        for tag, decode in _EXTRA_DECODERS.items():
            if dct.get(tag) is True:
                return decode(dct, load_array)
        match dct:
            case {"!Ndarray": True, "value": value}:
                with _zf.open(value) as fp:
                    return np.load(fp)
            case {
                "!StimArray": True,
                "name": name,
                "stim_type": stim_type,
                "values": values,
                "units": units,
                "dt": dt,
            }:
                with _zf.open(values) as fp:
                    loaded_values = ensure_2d_stim_values(np.load(fp))
                return StimArray(
                    name,
                    stim_type,
                    loaded_values,
                    units,
                    _to_seconds(dt),
                )
            case {
                "!SpikeData": True,
                "name": name,
                "spike_indices": spike_indices,
                "spike_times": spike_times,
                **rest,
            }:
                with _zf.open(spike_indices) as fp:
                    loaded_spike_indices = np.load(fp)
                with _zf.open(spike_times) as fp:
                    loaded_spike_times = np.load(fp)
                raw_roi_ids_path = rest.get("raw_cellpose_ids")
                loaded_raw_roi_ids = None
                if raw_roi_ids_path is not None:
                    with _zf.open(raw_roi_ids_path) as fp:
                        loaded_raw_roi_ids = np.load(fp)
                return SpikeData(
                    name,
                    loaded_spike_indices,
                    loaded_spike_times,
                    loaded_raw_roi_ids,
                )
            case {
                "!TraceData": True,
                "name": name,
                "traces": traces,
                "indices": indices,
                "units": units,
                "dt": dt,
                **rest,
            }:
                with _zf.open(traces) as fp:
                    loaded_traces = np.load(fp)
                with _zf.open(indices) as fp:
                    loaded_indices = np.load(fp)
                raw_roi_ids_path = rest.get("raw_cellpose_ids")
                loaded_raw_roi_ids = None
                if raw_roi_ids_path is not None:
                    with _zf.open(raw_roi_ids_path) as fp:
                        loaded_raw_roi_ids = np.load(fp)
                return TraceData(
                    name,
                    loaded_traces,
                    loaded_indices,
                    units,
                    _to_seconds(dt),
                    loaded_raw_roi_ids,
                )
            case {"!InputData": True, "name": name, "segments": segments, **rest}:
                return InputData(
                    name,
                    str(rest.get("units", "")),
                    _to_seconds(rest.get("dt", 1.0)),
                    tuple(
                        None if n is None else int(n)
                        for n in rest.get("channel_neurons", ())
                    ),
                    [
                        InputSegment(
                            float(seg["t0_s"]),
                            load_shared(seg["values"]),
                            str(seg.get("run_id", "")),
                            str(seg.get("protocol", "")),
                            str(seg.get("protocol_hash", "")),
                            float(seg.get("gain", 1.0)),
                        )
                        for seg in segments
                    ],
                    int(rest.get("stim_type", 1)),
                )
            case {"!CurveData": True, "name": name, "x": x, "y": y, **rest}:
                with _zf.open(x) as fp:
                    loaded_x = np.load(fp)
                with _zf.open(y) as fp:
                    loaded_y = np.load(fp)
                return CurveData(
                    name,
                    loaded_x,
                    loaded_y,
                    str(rest.get("x_label", "x")),
                    str(rest.get("x_units", "")),
                    str(rest.get("y_label", "y")),
                    str(rest.get("y_units", "")),
                )
            case {
                "!SynapseData": True,
                "name": name,
                "values": values,
                "timestamps": timestamps,
            }:
                with _zf.open(values) as fp:
                    loaded_values = np.load(fp)
                with _zf.open(timestamps) as fp:
                    loaded_timestamps = np.load(fp)
                return SynapseData(name, loaded_values, loaded_timestamps)
            case {
                "!CellposeImportResult": True,
                "image_path": image_path,
                "segmentation_array": label_image,
                "overlay_image": overlay_image,
                "trace_data": trace_data,
                "spike_data": spike_data,
                "original_cellpose_ids": roi_ids,
                "stimulus_to_cellpose_mapping": stimulus_to_roi,
                "mapping_strategy": mapping_strategy,
                "linear_offset": linear_offset,
                "aoi_config": aoi_config,
                **rest,
            }:
                with _zf.open(label_image) as fp:
                    loaded_segmentation = np.load(fp)
                with _zf.open(overlay_image) as fp:
                    loaded_overlay = np.load(fp)
                loaded_original_ids = None
                if roi_ids is not None:
                    with _zf.open(roi_ids) as fp:
                        loaded_original_ids = np.load(fp)
                segmentation_path = rest.get("segmentation_path")
                background_image_path = rest.get("background_image")
                loaded_background_image = None
                if background_image_path is not None:
                    with _zf.open(background_image_path) as fp:
                        loaded_background_image = np.load(fp)

                result = Segmentation(
                    image_path=Path(image_path),
                    label_image=loaded_segmentation,
                    overlay_image=loaded_overlay,
                    trace_data=trace_data,
                    spike_data=spike_data,
                    roi_ids=loaded_original_ids,
                    stimulus_to_roi=(
                        None
                        if stimulus_to_roi is None
                        else {int(k): int(v) for k, v in stimulus_to_roi.items()}
                    ),
                    mapping_strategy=mapping_strategy,
                    linear_offset=(
                        None if linear_offset is None else int(linear_offset)
                    ),
                    aoi_config=_aoi_from_json(aoi_config),
                    segmentation_path=(
                        None if segmentation_path is None else Path(segmentation_path)
                    ),
                    background_image=loaded_background_image,
                    display_range=(
                        None
                        if rest.get("display_range") is None
                        else (
                            int(rest["display_range"][0]),
                            int(rest["display_range"][1]),
                        )
                    ),
                )
                if rest.get("orientation") != SEGMENTATION_ORIENTATION:
                    result = _from_flipped_storage(result)
                return result
            case {
                "!CellposeImportResult": True,
                "image_path": image_path,
                "segmentation_array": label_image,
                "overlay_image": overlay_image,
                "trace_data": trace_data,
                "spike_data": spike_data,
                "original_cellpose_ids": roi_ids,
                "stimulus_to_cellpose_mapping": stimulus_to_roi,
                "mapping_strategy": mapping_strategy,
                "linear_offset": linear_offset,
            }:
                with _zf.open(label_image) as fp:
                    loaded_segmentation = np.load(fp)
                with _zf.open(overlay_image) as fp:
                    loaded_overlay = np.load(fp)
                loaded_original_ids = None
                if roi_ids is not None:
                    with _zf.open(roi_ids) as fp:
                        loaded_original_ids = np.load(fp)

                # Formats this old predate #601's orientation marker.
                return _from_flipped_storage(
                    Segmentation(
                        image_path=Path(image_path),
                        label_image=loaded_segmentation,
                        overlay_image=loaded_overlay,
                        trace_data=trace_data,
                        spike_data=spike_data,
                        roi_ids=loaded_original_ids,
                        stimulus_to_roi=(
                            None
                            if stimulus_to_roi is None
                            else {int(k): int(v) for k, v in stimulus_to_roi.items()}
                        ),
                        mapping_strategy=mapping_strategy,
                        linear_offset=(
                            None if linear_offset is None else int(linear_offset)
                        ),
                    )
                )
            case {
                "!CellposeImportResult": True,
                "image_path": image_path,
                "segmentation_array": label_image,
                "overlay_image": overlay_image,
                "trace_data": trace_data,
                "spike_data": spike_data,
                "original_cellpose_ids": roi_ids,
                "stimulus_to_cellpose_mapping": stimulus_to_roi,
            }:
                with _zf.open(label_image) as fp:
                    loaded_segmentation = np.load(fp)
                with _zf.open(overlay_image) as fp:
                    loaded_overlay = np.load(fp)
                loaded_original_ids = None
                if roi_ids is not None:
                    with _zf.open(roi_ids) as fp:
                        loaded_original_ids = np.load(fp)

                return _from_flipped_storage(
                    Segmentation(
                        image_path=Path(image_path),
                        label_image=loaded_segmentation,
                        overlay_image=loaded_overlay,
                        trace_data=trace_data,
                        spike_data=spike_data,
                        roi_ids=loaded_original_ids,
                        stimulus_to_roi=(
                            None
                            if stimulus_to_roi is None
                            else {int(k): int(v) for k, v in stimulus_to_roi.items()}
                        ),
                    )
                )
            case {
                "!Experiment": True,
                "name": name,
                "duration": duration,
                "timepoints": timepoints,
                "data": data,
            }:
                return Experiment(
                    name,
                    _to_seconds(duration),
                    [_to_seconds(t) for t in timepoints],
                    data,
                    str(dct.get("description", "")),
                    network_id=dct.get("network_id"),
                    runs=list(dct.get("runs") or []),
                    kinds={str(k): str(v) for k, v in (dct.get("kinds") or {}).items()},
                )
            case _:
                return dct

    return neuroseq_object_hook


def append_to_zip(dct: dict, name: str, zf: zipfile.ZipFile) -> None:
    """
    Serialize a dictionary to a JSON file and write this to a zipfile using the NeuroseqJSONEncoder.

    Args:
        dct: The dictionary to serialize.
        name: The name of the dictionary (used for naming the JSON file).
        zf: The zipfile to save the dictionary to.
    """
    json_str = json.dumps(
        dct,
        cls=_json_encoder_factory(zf),
        separators=(",", ":"),
    )
    zf.writestr(f"{name}.json", json_str)


def load_from_zip(name: str, zf: zipfile.ZipFile) -> dict:
    """
    Load and deserialize a dictionary from a JSON file in a zipfile using the neuroseq_object_hook.

    Args:
        name: The name of the dictionary (used for naming the JSON file).
        zf: The zipfile to load the dictionary from.
    Returns:
        The deserialized dictionary or an empty dict if the JSON file does not exist in the zipfile.
    """
    json_filename = f"{name}.json"
    if json_filename not in zf.namelist():
        return {}
    with zf.open(f"{name}.json") as fp:
        return json.load(fp, object_hook=_object_hook_factory(zf))
