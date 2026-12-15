"""Packed and compiled osu!standard structural difficulty calculation."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

from parsecore.Beatmap.section.enums import GameMode as BeatmapGameMode
from parsecore.Beatmap.section.enums import SplineType
from parsecore.Beatmap.section.hit_objects.hit_objects import convert_path_str
from parsecore.Beatmap.section.hit_objects.slider import (
    Curve,
    SliderEventType,
    generate_slider_events,
)
from parsecore.Beatmap.utils import Pos

from ...data.attributes import AdjustedBeatmapAttributes, as_override
from ...data.hit_objects import HoldNote, Slider, Spinner
from ...data.mode import GameMode
from ...data.mods import PerformanceMods, Reflection
from ...utils import _interpolate_curve_position, get_precision_adjusted_beat_length
from .difficulty import OsuDifficultyAttributes

np: Any = None
njit: Any = None
try:
    import numpy as _numpy
    from numba import njit as _njit

    np = _numpy
    njit = _njit
except ImportError:
    pass

_Function = TypeVar("_Function", bound=Callable[..., Any])

if TYPE_CHECKING:
    def _compile(*args: Any, **kwargs: Any) -> Callable[[_Function], _Function]:
        ...
else:
    _compile = njit

if TYPE_CHECKING:
    from ...data.beatmap import PerformanceBeatmap

MAX_OBJECTS: int | None = None
_MIN_DELTA = 25.0
_NORMALISED_RADIUS = 50.0
_NORMALISED_DIAMETER = 100.0
_STACK_DISTANCE = 3.0
_MAX_COORDINATE = 10_000_000.0
_MAX_TIME = 1_000_000_000.0
_MAX_SLIDER_DISTANCE = 100_000.0
_MAX_REPEATS = 4096
_MAX_SEGMENT_CONTROLS = 32
_MAX_PATH_POINTS = 2048
_MAX_BEZIER_STACK = 128
_PATH_CATMULL = 0
_PATH_BEZIER = 1
_PATH_LINEAR = 2
_PATH_PERFECT = 3


@dataclass(slots=True)
class PackedOsuMap:
    """Dense numeric representation of the prefix used by the fast calculator."""

    time: Any
    end_time: Any
    x: Any
    y: Any
    end_x: Any
    end_y: Any
    lazy_end_x: Any
    lazy_end_y: Any
    last_nested_x: Any
    last_nested_y: Any
    kind: Any
    repeats: Any
    slider_dist: Any
    slider_duration: Any
    stack_height: Any
    n_circles: int
    n_sliders: int
    n_spinners: int
    max_combo: int
    n_large_ticks: int
    truncated: bool


@dataclass(slots=True)
class FastBeatmap:
    """Minimal map metadata and packed objects produced by the direct parser."""

    packed: PackedOsuMap
    mode: int
    base_ar: float
    base_cs: float
    base_hp: float
    base_od: float
    slider_multiplier: float
    slider_tick_rate: float


def _slider_summary(
        curve: Curve,
        *,
        start_time: float,
        repeat_count: int,
        velocity: float,
        tick_distance: float,
        radius: float,
) -> tuple[float, float, float, float, float, float, float, float, float, int]:
    distance = curve.dist()
    span_count = repeat_count + 1
    if distance <= 0.0 or velocity <= 0.0:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)

    span_duration = distance / velocity
    duration = span_count * span_duration
    events = list(generate_slider_events(
        start_time=start_time,
        span_duration=span_duration,
        velocity=velocity,
        tick_dist=tick_distance,
        total_dist=distance,
        span_count=span_count,
    ))
    nested = [
        (event, _interpolate_curve_position(curve, event.path_progress))
        for event in events
        if event.kind in {
            SliderEventType.Tick,
            SliderEventType.Repeat,
            SliderEventType.Tail,
        }
    ]
    tail = nested[-1][1] if nested else Pos(0.0, 0.0)
    penultimate = nested[-2][1] if len(nested) >= 2 else Pos(0.0, 0.0)

    tracking_end_time = max(
        start_time + duration - 36.0,
        start_time + duration / 2.0,
    )
    last_tick_index = -1
    for index, (event, _) in enumerate(nested):
        if event.kind == SliderEventType.Tick:
            last_tick_index = index
    lazy_nested = nested
    if last_tick_index >= 0 and nested[last_tick_index][0].time > tracking_end_time:
        tracking_end_time = nested[last_tick_index][0].time
        lazy_nested = (
            nested[:last_tick_index]
            + nested[last_tick_index + 1:]
            + [nested[last_tick_index]]
        )

    lazy_travel_time = tracking_end_time - start_time
    progress = lazy_travel_time / span_duration if span_duration > 0.0 else 0.0
    progress = 1.0 - progress % 1.0 if progress % 2.0 >= 1.0 else progress % 1.0
    lazy_target = _interpolate_curve_position(curve, progress)
    cursor = Pos(0.0, 0.0)
    factor = 50.0 / radius if radius > 0.0 else 0.0
    lazy_travel_distance = 0.0
    for index, (event, position) in enumerate(lazy_nested):
        movement = position - cursor
        movement_length = factor * movement.length()
        required_movement = (
            50.0 if event.kind == SliderEventType.Repeat else 90.0
        )
        if index == len(lazy_nested) - 1:
            lazy_movement = lazy_target - cursor
            if lazy_movement.length() < movement.length():
                movement = lazy_movement
                movement_length = factor * movement.length()
        if movement_length > required_movement:
            fraction = (movement_length - required_movement) / movement_length
            cursor += movement * fraction
            lazy_travel_distance += movement_length * fraction

    nested_count = sum(
        event.kind in {SliderEventType.Tick, SliderEventType.Repeat}
        for event, _ in nested
    )
    return (
        tail.x,
        tail.y,
        cursor.x,
        cursor.y,
        penultimate.x,
        penultimate.y,
        lazy_travel_distance,
        lazy_travel_time,
        duration,
        nested_count,
    )


def _validate_slider_summaries(summaries: Any, kind: Any) -> None:
    values = summaries[kind == 1, :9]
    if not np.isfinite(values).all() or (np.abs(values) > _MAX_TIME).any():
        raise ValueError("slider summary exceeds supported limits")


def _path_kind(marker: bytes) -> int:
    first = marker[:1].upper()
    if first == b"B":
        return _PATH_BEZIER
    if first == b"L":
        return _PATH_LINEAR
    if first == b"P":
        return _PATH_PERFECT
    return _PATH_CATMULL


def _path_point(token: bytes, offset_x: float, offset_y: float) -> tuple[float, float]:
    raw_x, separator, raw_y = token.partition(b":")
    if not separator:
        raise ValueError("invalid slider control point")
    point_x = float(int(raw_x)) - offset_x
    point_y = float(int(raw_y)) - offset_y
    if abs(point_x) > _MAX_COORDINATE or abs(point_y) > _MAX_COORDINATE:
        raise ValueError("slider control point exceeds supported limit")
    return point_x, point_y


def _append_path_segment(
        tokens: list[bytes],
        start: int,
        end: int,
        endpoint: bytes | None,
        first: bool,
        offset_x: float,
        offset_y: float,
        control_x: list[float],
        control_y: list[float],
        control_type: list[int],
) -> None:
    segment_x = [0.0] if first else []
    segment_y = [0.0] if first else []
    for token in tokens[start + 1:end]:
        point_x, point_y = _path_point(token, offset_x, offset_y)
        segment_x.append(point_x)
        segment_y.append(point_y)
    if endpoint is not None:
        point_x, point_y = _path_point(endpoint, offset_x, offset_y)
        segment_x.append(point_x)
        segment_y.append(point_y)
    if not segment_x:
        raise ValueError("invalid slider path segment")

    path_kind = _path_kind(tokens[start])
    if path_kind == _PATH_PERFECT:
        if len(segment_x) != 3:
            path_kind = _PATH_BEZIER
        else:
            cross = (
                (segment_y[1] - segment_y[0]) * (segment_x[2] - segment_x[0])
                - (segment_x[1] - segment_x[0]) * (segment_y[2] - segment_y[0])
            )
            if abs(cross) < 1e-7:
                path_kind = _PATH_LINEAR

    segment_type = [-1] * len(segment_x)
    segment_type[0] = path_kind
    endpoint_len = 1 if endpoint is not None else 0
    start_index = 0
    end_index = 0
    while True:
        end_index += 1
        if end_index >= len(segment_x) - endpoint_len:
            break
        if (
                segment_x[end_index] != segment_x[end_index - 1]
                or segment_y[end_index] != segment_y[end_index - 1]
        ):
            continue
        if path_kind == _PATH_CATMULL and end_index > 1:
            continue
        if end_index == len(segment_x) - endpoint_len - 1:
            continue
        segment_type[end_index - 1] = path_kind
        control_x.extend(segment_x[start_index:end_index])
        control_y.extend(segment_y[start_index:end_index])
        control_type.extend(segment_type[start_index:end_index])
        start_index = end_index + 1
    if end_index > start_index:
        control_x.extend(segment_x[start_index:end_index])
        control_y.extend(segment_y[start_index:end_index])
        control_type.extend(segment_type[start_index:end_index])


def _append_raw_slider_path(
        path: bytes,
        offset_x: float,
        offset_y: float,
        control_x: list[float],
        control_y: list[float],
        control_type: list[int],
) -> None:
    tokens = path.split(b"|")
    start = 0
    end = 0
    first = True
    while end < len(tokens):
        end += 1
        if end < len(tokens) and tokens[end][:1].isalpha():
            endpoint = tokens[end + 1] if end + 1 < len(tokens) else None
            _append_path_segment(
                tokens, start, end, endpoint, first, offset_x, offset_y,
                control_x, control_y, control_type,
            )
            start = end
            first = False
    if end > start:
        _append_path_segment(
            tokens, start, end, None, first, offset_x, offset_y,
            control_x, control_y, control_type,
        )


def _flat_slider_summaries(
        time: Any,
        kind: Any,
        repeats: Any,
        expected_dist: Any,
        velocity: Any,
        tick_distance: Any,
        offsets: Any,
        control_x: Any,
        control_y: Any,
        control_type: Any,
        radius: float,
) -> tuple[Any, Any]:
    return _slider_summary_kernel(
        time,
        kind,
        repeats,
        expected_dist,
        velocity,
        tick_distance,
        offsets,
        control_x,
        control_y,
        control_type,
        radius,
    )


def _compiled_slider_summaries(
        controls: list[list[Any]],
        time: Any,
        kind: Any,
        repeats: Any,
        expected_dist: Any,
        velocity: Any,
        tick_distance: Any,
        radius: float,
        *,
        _internal: bool = False,
) -> Any:
    array = _require_numpy()
    offsets = array.empty(len(controls) + 1, dtype=array.int32)
    offsets[0] = 0
    xs: list[float] = []
    ys: list[float] = []
    types: list[int] = []
    for index, points in enumerate(controls):
        for point in points:
            xs.append(float(point.pos.x))
            ys.append(float(point.pos.y))
            types.append(
                -1 if point.path_type is None else int(point.path_type.kind.value)
            )
        offsets[index + 1] = len(xs)

    summaries, slow = _flat_slider_summaries(
        time,
        kind,
        repeats,
        expected_dist,
        velocity,
        tick_distance,
        offsets,
        array.asarray(xs, dtype=array.float64),
        array.asarray(ys, dtype=array.float64),
        array.asarray(types, dtype=array.int8),
        radius,
    )
    labels = {
        -1: "degenerate path",
        1: "Catmull",
        2: "control workspace overflow",
        3: "path workspace overflow",
        4: "Bezier stack overflow",
    }
    for index in range(len(controls)):
        status = int(slow[index])
        if status == 0:
            continue
        try:
            curve = Curve(
                BeatmapGameMode.Osu,
                controls[index],
                float(expected_dist[index]) if expected_dist[index] > 0.0 else None,
            )
            summaries[index, :10] = _slider_summary(
                curve,
                start_time=float(time[index]),
                repeat_count=int(repeats[index]),
                velocity=float(velocity[index]),
                tick_distance=float(tick_distance[index]),
                radius=radius,
            )
            geometric_end = _interpolate_curve_position(curve, 1.0)
            summaries[index, 10] = geometric_end.x
            summaries[index, 11] = geometric_end.y
        except Exception as error:
            reason = labels.get(status, f"slow status {status}")
            raise ValueError(
                f"slider fallback failed at object {index} ({reason})"
            ) from error
    return summaries if _internal else summaries[:, :10]


@dataclass(frozen=True, slots=True)
class StructuralFactors:
    """Independent structural difficulty factors for one map."""

    stars: float
    aim: float
    speed: float
    slider: float
    snap: float
    agility: float
    flow: float
    tap: float
    rhythm: float
    object_count: int
    objects_pruned: bool


@dataclass(frozen=True, slots=True)
class ObjectStrains:
    """Per-object structural strain curves and summary factors for one osu!standard map."""

    time: Any
    x: Any
    y: Any
    aim: Any
    aim_no_slider: Any
    snap: Any
    agility: Any
    flow: Any
    tap: Any
    speed: Any
    rhythm: Any
    reading: Any
    factors: StructuralFactors


def _slider_rates_py(
        time_array: Any, kind_array: Any, timing_times: Any, timing_beats: Any,
        difficulty_times: Any, difficulty_velocity: Any, slider_multiplier: float,
        slider_tick_rate: float, version: float, velocity_array: Any, tick_distance_array: Any,
) -> tuple[int, int, int, int]:
    """Fill slider velocities/tick distances; return circle/slider/spinner counts and combo."""
    timing_index = 0
    difficulty_index = 0
    n_circles = 0
    n_sliders = 0
    n_spinners = 0
    max_combo = 0
    for index in range(len(time_array)):
        max_combo += 1
        if kind_array[index] == 1:
            n_sliders += 1
            while (
                    timing_index + 1 < len(timing_times)
                    and timing_times[timing_index + 1] <= time_array[index]
            ):
                timing_index += 1
            while (
                    difficulty_index + 1 < len(difficulty_times)
                    and difficulty_times[difficulty_index + 1] <= time_array[index]
            ):
                difficulty_index += 1
            beat_length = (
                timing_beats[timing_index]
                if len(timing_times) > 0 and timing_times[timing_index] <= time_array[index]
                else 1000.0
            )
            slider_velocity = (
                difficulty_velocity[difficulty_index]
                if len(difficulty_times) > 0
                and difficulty_times[difficulty_index] <= time_array[index]
                else 1.0
            )
            slider_velocity_as_beat_len = -100.0 / slider_velocity
            if slider_velocity_as_beat_len < 0.0:
                bpm_multiplier = np.float64(np.float32(-slider_velocity_as_beat_len))
                if bpm_multiplier <= 10.0:
                    bpm_multiplier = 10.0
                elif bpm_multiplier >= 10000.0:
                    bpm_multiplier = 10000.0
                bpm_multiplier /= 100.0
            else:
                bpm_multiplier = 1.0
            adjusted_beat_length = beat_length * bpm_multiplier
            velocity = (
                100.0 * slider_multiplier / adjusted_beat_length
                if adjusted_beat_length > 0.0
                else 0.0
            )
            tick_distance = (
                velocity * beat_length / slider_tick_rate
                * (1.0 / slider_velocity if version < 8.0 else 1.0)
                if slider_velocity > 0.0 and slider_tick_rate > 0.0
                else 0.0
            )
            velocity_array[index] = velocity
            tick_distance_array[index] = tick_distance
        elif kind_array[index] == 2:
            n_spinners += 1
        else:
            n_circles += 1
    return n_circles, n_sliders, n_spinners, max_combo


_slider_rates = njit(cache=True)(_slider_rates_py) if njit is not None else _slider_rates_py


def _compiled_osu_curve(path: bytes, x: float, y: float, expected: float) -> Curve | None:
    """``Curve(Osu, convert_path_str(path, Pos(x, y)), expected or None)`` via the
    compiled port, or ``None`` where that port cannot vouch for identical output."""
    if njit is None:
        return None
    from .fast_catch_kernels import catch_curve
    from .fast_scan import convert_path

    ok, control_x, control_y, control_type = convert_path(
        np.frombuffer(path, dtype=np.uint8), float(np.float32(x)), float(np.float32(y)),
    )
    if not ok:
        return None
    ok, path_x, path_y, lengths = catch_curve(
        control_x, control_y, control_type, expected, expected > 0.0, True,
    )
    if not ok:
        return None
    curve = Curve.__new__(Curve)
    points = []
    for point_x, point_y in zip(path_x.tolist(), path_y.tolist(), strict=True):
        point = Pos.__new__(Pos)  # coordinates are already float32-rounded
        point.x = point_x
        point.y = point_y
        points.append(point)
    curve.path = points
    curve.lengths = lengths.tolist()
    return curve


class _PathSlices:
    """Lazy ``slider_paths`` view: raw path bytes for the few slow-path sliders."""

    __slots__ = ("_data", "_bounds", "_kinds")

    def __init__(self, data: bytes, bounds: Any, kinds: Any) -> None:
        self._data = data
        self._bounds = bounds
        self._kinds = kinds

    def __getitem__(self, index: int) -> bytes | None:
        if self._kinds[index] != 1:
            return None
        return self._data[self._bounds[index, 0]:self._bounds[index, 1]]


def _scan_fast_bytes(data: bytes, max_objects: int | None) -> tuple[Any, ...] | None:
    """Compiled equivalent of the line loop in ``_parse_fast_bytes``.

    Returns ``None`` whenever the Python loop might behave differently (unusual
    number syntax, duplicate sections, anything it raises on), in which case
    the caller runs that loop instead.
    """
    if np is None or njit is None or (max_objects is not None and max_objects < 1):
        return None
    from .fast_scan import (
        SECTION_DIFFICULTY,
        SECTION_GENERAL,
        decimal_table,
        scan_lines,
        scan_osu,
        section_names,
    )

    buf = np.frombuffer(data, dtype=np.uint8)
    lines, sections, count = scan_lines(buf, *section_names())
    if count < 0:
        return None
    (
        ok, version_a, version_b, truncated, times, xs, ys, kinds, repeats, distances,
        deferred, objects, offsets, cx, cy, ctype, paths, tp_time, tp_beat, dp_time, dp_sv,
    ) = scan_osu(
        buf, lines, sections, count, -1 if max_objects is None else max_objects,
        *decimal_table(data, buf, lines, sections, count),
    )
    if not ok:
        return None
    for index, a, b in deferred.tolist():
        try:
            distance = max(0.0, float(data[a:b]))
        except ValueError:
            distance = 0.0
        if not math.isfinite(distance) or distance > _MAX_SLIDER_DISTANCE:
            return None
        distances[index] = distance

    version = 14.0
    if version_a >= 0:
        try:
            version = float(data[version_a:version_b])
        except ValueError:
            pass
    mode = 0
    stack_leniency = 0.7
    difficulty = {
        b"ApproachRate": 5.0, b"CircleSize": 5.0, b"HPDrainRate": 5.0, b"OverallDifficulty": 5.0,
        b"SliderMultiplier": 1.4, b"SliderTickRate": 1.0,
    }
    has_ar = False
    try:
        for index in np.flatnonzero((sections[:count] == SECTION_GENERAL) | (sections[:count] == SECTION_DIFFICULTY)):
            key, separator, raw_value = data[lines[index, 0]:lines[index, 1]].partition(b":")
            if not separator:
                continue
            if sections[index] == SECTION_GENERAL:
                if key == b"Mode":
                    mode = int(raw_value.strip())
                elif key == b"StackLeniency":
                    stack_leniency = float(raw_value.strip())
                continue
            numeric_value = float(raw_value)
            if not math.isfinite(numeric_value) or abs(numeric_value) > _MAX_COORDINATE:
                return None
            if key in difficulty:
                difficulty[key] = numeric_value
                if key == b"ApproachRate":
                    has_ar = True
                elif key == b"OverallDifficulty" and not has_ar:
                    difficulty[b"ApproachRate"] = numeric_value
    except ValueError:
        return None

    kinds = kinds[:objects]
    return (
        version, bool(truncated), times[:objects], xs[:objects], ys[:objects], kinds,
        repeats[:objects], distances[:objects], _PathSlices(data, paths, kinds),
        offsets[:objects + 1], cx[:offsets[objects]], cy[:offsets[objects]], ctype[:offsets[objects]],
        tp_time.tolist(), tp_beat.tolist(), dp_time.tolist(), dp_sv.tolist(),
        mode, stack_leniency, difficulty[b"ApproachRate"], difficulty[b"CircleSize"],
        difficulty[b"HPDrainRate"], difficulty[b"OverallDifficulty"],
        difficulty[b"SliderMultiplier"], difficulty[b"SliderTickRate"],
    )


def _parse_fast_bytes(
        data: bytes,
        max_objects: int | None,
        cs_override: float | tuple[float, bool] | None = None,
        ar_override: float | tuple[float, bool] | None = None,
) -> FastBeatmap:
    array = _require_numpy()
    if max_objects is not None and max_objects < 1:
        raise ValueError("max_objects must be positive")

    mode = 0
    base_ar = 5.0
    base_cs = 5.0
    base_hp = 5.0
    base_od = 5.0
    has_ar = False
    slider_multiplier = 1.4
    slider_tick_rate = 1.0
    stack_leniency = 0.7
    version = 14.0
    truncated = False

    timing_times: list[float] = []
    timing_beats: list[float] = []
    difficulty_times: list[float] = []
    difficulty_velocity: list[float] = []

    times: list[float] = []
    x_values: list[float] = []
    y_values: list[float] = []
    end_x_values: list[float] = []
    end_y_values: list[float] = []
    kinds: list[int] = []
    repeat_values: list[int] = []
    distances: list[float] = []
    slider_paths: list[bytes | None] = []
    control_offsets = [0]
    flat_control_x: list[float] = []
    flat_control_y: list[float] = []
    flat_control_type: list[int] = []

    scanned = _scan_fast_bytes(data, max_objects)
    section = b""
    for raw_line in data.splitlines() if scanned is None else ():
        line = raw_line.strip()
        if not line or line.startswith(b"//"):
            continue
        if line.startswith(b"osu file format v"):
            try:
                version = float(line.rsplit(b"v", 1)[1])
            except ValueError:
                pass
            continue
        if line.startswith(b"[") and line.endswith(b"]"):
            section = line
            continue

        if section == b"[General]":
            key, separator, raw_value = line.partition(b":")
            if not separator:
                continue
            value = raw_value.strip()
            if key == b"Mode":
                mode = int(value)
            elif key == b"StackLeniency":
                stack_leniency = float(value)
        elif section == b"[Difficulty]":
            key, separator, raw_value = line.partition(b":")
            if not separator:
                continue
            numeric_value = float(raw_value)
            if not math.isfinite(numeric_value) or abs(numeric_value) > _MAX_COORDINATE:
                raise ValueError("difficulty value exceeds supported limit")
            if key == b"ApproachRate":
                base_ar = numeric_value
                has_ar = True
            elif key == b"CircleSize":
                base_cs = numeric_value
            elif key == b"HPDrainRate":
                base_hp = numeric_value
            elif key == b"OverallDifficulty":
                base_od = numeric_value
                if not has_ar:
                    base_ar = numeric_value
            elif key == b"SliderMultiplier":
                slider_multiplier = numeric_value
            elif key == b"SliderTickRate":
                slider_tick_rate = numeric_value
        elif section == b"[TimingPoints]":
            parts = line.split(b",")
            if len(parts) < 2:
                continue
            point_time = float(parts[0])
            beat_length = float(parts[1])
            if (
                    not math.isfinite(point_time)
                    or abs(point_time) > _MAX_TIME
                    or not math.isfinite(beat_length)
            ):
                continue
            timing_change = len(parts) <= 6 or parts[6].strip().startswith(b"1")
            if beat_length > 0.0 and timing_change:
                timing_times.append(point_time)
                timing_beats.append(max(6.0, min(60000.0, beat_length)))
            if beat_length < 0.0:
                slider_velocity = max(0.1, min(10.0, 100.0 / -beat_length))
            else:
                slider_velocity = 1.0
            difficulty_times.append(point_time)
            difficulty_velocity.append(slider_velocity)
        elif section == b"[HitObjects]":
            if max_objects is not None and len(times) >= max_objects:
                truncated = True
                continue
            parts = line.split(b",")
            if len(parts) < 5:
                continue
            start = float(parts[2])
            type_flags = int(parts[3])
            start_x = float(parts[0])
            start_y = float(parts[1])
            if (
                    not math.isfinite(start)
                    or abs(start) > _MAX_TIME
                    or not math.isfinite(start_x)
                    or abs(start_x) > _MAX_COORDINATE
                    or not math.isfinite(start_y)
                    or abs(start_y) > _MAX_COORDINATE
            ):
                raise ValueError("hit object exceeds supported limits")
            times.append(start)
            x_values.append(start_x)
            y_values.append(start_y)
            end_x_values.append(start_x)
            end_y_values.append(start_y)
            repeat = 0
            distance = 0.0
            if type_flags & 2 and len(parts) >= 7:
                kinds.append(1)
                slider_paths.append(parts[5])
                _append_raw_slider_path(
                    parts[5],
                    start_x,
                    start_y,
                    flat_control_x,
                    flat_control_y,
                    flat_control_type,
                )
                repeat = max(0, int(parts[6]) - 1)
                if repeat > _MAX_REPEATS:
                    raise ValueError("slider repeat count exceeds supported limit")
                repeat_values.append(repeat)
                if len(parts) > 7:
                    try:
                        distance = max(0.0, float(parts[7]))
                    except ValueError:
                        distance = 0.0
                if not math.isfinite(distance) or distance > _MAX_SLIDER_DISTANCE:
                    raise ValueError("slider distance exceeds supported limit")

            elif type_flags & 8 and len(parts) >= 6:
                kinds.append(2)
                slider_paths.append(None)
                repeat_values.append(0)
                end_time = float(parts[5])
                if not math.isfinite(end_time) or abs(end_time) > _MAX_TIME:
                    raise ValueError("spinner end time exceeds supported limit")
                distance = max(0.0, end_time - start)
            else:
                kinds.append(0)
                slider_paths.append(None)
                repeat_values.append(0)
            distances.append(distance)
            control_offsets.append(len(flat_control_x))

    if scanned is not None:
        (
            version, truncated, times, x_values, y_values, kinds, repeat_values, distances,
            slider_paths, control_offsets, flat_control_x, flat_control_y, flat_control_type,
            timing_times, timing_beats, difficulty_times, difficulty_velocity,
            mode, stack_leniency, base_ar, base_cs, base_hp, base_od,
            slider_multiplier, slider_tick_rate,
        ) = scanned
        end_x_values = x_values
        end_y_values = y_values
    count = len(times)
    time_array = array.asarray(times, dtype=array.float32)
    end_time_array = time_array.copy()
    x_array = array.asarray(x_values, dtype=array.float32)
    y_array = array.asarray(y_values, dtype=array.float32)
    end_x_array = array.asarray(end_x_values, dtype=array.float32)
    end_y_array = array.asarray(end_y_values, dtype=array.float32)
    lazy_end_x_array = x_array.copy()
    lazy_end_y_array = y_array.copy()
    last_nested_x_array = x_array.copy()
    last_nested_y_array = y_array.copy()
    kind_array = array.asarray(kinds, dtype=array.uint8)
    repeat_array = array.asarray(repeat_values, dtype=array.int16)
    distance_array = array.asarray(distances, dtype=array.float32)
    expected_distance_array = array.asarray(distances, dtype=array.float64)
    duration_array = array.zeros(count, dtype=array.float32)
    velocity_array = array.zeros(count, dtype=array.float64)
    tick_distance_array = array.zeros(count, dtype=array.float64)
    control_offset_array = array.asarray(control_offsets, dtype=array.int32)
    control_x_array = array.asarray(flat_control_x, dtype=array.float64)
    control_y_array = array.asarray(flat_control_y, dtype=array.float64)
    control_type_array = array.asarray(flat_control_type, dtype=array.int8)

    effective_cs = (
        float(cs_override[0])
        if isinstance(cs_override, tuple) and cs_override[1]
        else base_cs
    )
    scale = (1.0 - 0.7 * (effective_cs - 5.0) / 5.0) / 2.0 * 1.00041
    radius = 64.0 * scale

    n_large_ticks = 0
    n_circles, n_sliders, n_spinners, max_combo = _slider_rates(
        time_array, kind_array,
        array.asarray(timing_times, dtype=array.float64),
        array.asarray(timing_beats, dtype=array.float64),
        array.asarray(difficulty_times, dtype=array.float64),
        array.asarray(difficulty_velocity, dtype=array.float64),
        slider_multiplier, slider_tick_rate, version,
        velocity_array, tick_distance_array,
    )

    summaries, slow = _flat_slider_summaries(
        time_array,
        kind_array,
        repeat_array,
        expected_distance_array,
        velocity_array,
        tick_distance_array,
        control_offset_array,
        control_x_array,
        control_y_array,
        control_type_array,
        radius,
    )
    labels = {
        -1: "degenerate path",
        1: "Catmull",
        2: "control workspace overflow",
        3: "path workspace overflow",
        4: "Bezier stack overflow",
    }
    for index in range(count):
        status = int(slow[index])
        if status == 0:
            continue
        try:
            curve = _compiled_osu_curve(
                slider_paths[index] or b"", float(x_array[index]), float(y_array[index]),
                float(expected_distance_array[index]),
            )
            if curve is None:
                points = convert_path_str(
                    (slider_paths[index] or b"").decode("ascii"),
                    Pos(float(x_array[index]), float(y_array[index])),
                )
                curve = Curve(
                    BeatmapGameMode.Osu,
                    points,
                    float(expected_distance_array[index])
                    if expected_distance_array[index] > 0.0 else None,
                )
            summaries[index, :10] = _slider_summary(
                curve,
                start_time=float(time_array[index]),
                repeat_count=int(repeat_array[index]),
                velocity=float(velocity_array[index]),
                tick_distance=float(tick_distance_array[index]),
                radius=radius,
            )
            geometric_end = _interpolate_curve_position(curve, 1.0)
            summaries[index, 10] = geometric_end.x
            summaries[index, 11] = geometric_end.y
        except Exception as error:
            reason = labels.get(status, f"slow status {status}")
            raise ValueError(
                f"slider fallback failed at object {index} ({reason})"
            ) from error
    _validate_slider_summaries(summaries, kind_array)
    stack_end_x_array = x_array.copy()
    stack_end_y_array = y_array.copy()
    slider_indices = array.flatnonzero(kind_array == 1)
    end_x_array[slider_indices] += summaries[slider_indices, 0]
    end_y_array[slider_indices] += summaries[slider_indices, 1]
    lazy_end_x_array[slider_indices] += summaries[slider_indices, 2]
    lazy_end_y_array[slider_indices] += summaries[slider_indices, 3]
    last_nested_x_array[slider_indices] += summaries[slider_indices, 4]
    last_nested_y_array[slider_indices] += summaries[slider_indices, 5]
    distance_array[slider_indices] = summaries[slider_indices, 6]
    duration_array[slider_indices] = summaries[slider_indices, 7]
    end_time_array[slider_indices] = (
        time_array[slider_indices] + summaries[slider_indices, 8]
    )
    nested_count = int(summaries[slider_indices, 9].sum())
    max_combo += nested_count
    n_large_ticks += nested_count
    stack_end_x_array[slider_indices] += summaries[slider_indices, 10]
    stack_end_y_array[slider_indices] += summaries[slider_indices, 11]

    effective_ar = (
        float(ar_override[0])
        if isinstance(ar_override, tuple)
        else float(ar_override) if ar_override is not None else base_ar
    )
    effective_ar = max(0.0, min(10.0, effective_ar))
    if effective_ar > 5.0:
        stack_preempt = 1200.0 + (450.0 - 1200.0) * (effective_ar - 5.0) / 5.0
    elif effective_ar < 5.0:
        stack_preempt = 1200.0 - (1200.0 - 1800.0) * (5.0 - effective_ar) / 5.0
    else:
        stack_preempt = 1200.0
    stack_height = _stack_heights(
        time_array,
        end_time_array,
        x_array,
        y_array,
        end_x_array if version >= 6.0 else stack_end_x_array,
        end_y_array if version >= 6.0 else stack_end_y_array,
        kind_array,
        float(int(stack_preempt)) * stack_leniency,
        version,
    )
    packed = PackedOsuMap(
        time=time_array,
        end_time=end_time_array,
        x=x_array,
        y=y_array,
        end_x=end_x_array,
        end_y=end_y_array,
        lazy_end_x=lazy_end_x_array,
        lazy_end_y=lazy_end_y_array,
        last_nested_x=last_nested_x_array,
        last_nested_y=last_nested_y_array,
        kind=kind_array,
        repeats=repeat_array,
        slider_dist=distance_array,
        slider_duration=duration_array,
        stack_height=stack_height,
        n_circles=n_circles,
        n_sliders=n_sliders,
        n_spinners=n_spinners,
        max_combo=max_combo,
        n_large_ticks=n_large_ticks,
        truncated=truncated,
    )
    return FastBeatmap(
        packed=packed,
        mode=mode,
        base_ar=base_ar,
        base_cs=base_cs,
        base_hp=base_hp,
        base_od=base_od,
        slider_multiplier=slider_multiplier,
        slider_tick_rate=slider_tick_rate,
    )


def _require_numpy() -> Any:
    if np is None or njit is None:
        raise ImportError(
            "the fast osu calculator requires numpy and numba; "
            "install parsecore[fast]"
        )
    return np


def _pack_map(
        beatmap: PerformanceBeatmap,
        *,
        max_objects: int | None,
        radius: float,
        stack_threshold: float,
) -> PackedOsuMap:
    array = _require_numpy()
    if max_objects is not None and max_objects < 1:
        raise ValueError("max_objects must be positive")

    source = beatmap.hit_objects
    count = len(source) if max_objects is None else min(len(source), max_objects)
    time = array.empty(count, dtype=array.float32)
    end_time = array.empty(count, dtype=array.float32)
    x = array.empty(count, dtype=array.float32)
    y = array.empty(count, dtype=array.float32)
    end_x = array.empty(count, dtype=array.float32)
    end_y = array.empty(count, dtype=array.float32)
    lazy_end_x = array.empty(count, dtype=array.float32)
    lazy_end_y = array.empty(count, dtype=array.float32)
    last_nested_x = array.empty(count, dtype=array.float32)
    last_nested_y = array.empty(count, dtype=array.float32)
    kind = array.zeros(count, dtype=array.uint8)
    repeats = array.zeros(count, dtype=array.int16)
    slider_dist = array.zeros(count, dtype=array.float32)
    expected_distance = array.zeros(count, dtype=array.float64)
    slider_duration = array.zeros(count, dtype=array.float32)
    velocity_array = array.zeros(count, dtype=array.float64)
    tick_distance_array = array.zeros(count, dtype=array.float64)
    slider_controls: list[list[Any]] = [[] for _ in range(count)]

    timing_points = beatmap.timing_points
    difficulty_points = beatmap.difficulty_points
    timing_index = 0
    difficulty_index = 0
    n_circles = 0
    n_sliders = 0
    n_spinners = 0
    max_combo = 0
    n_large_ticks = 0

    for index, hit_object in enumerate(source[:count]):
        start = float(hit_object.start_time)
        source_x = float(hit_object.pos.x)
        source_y = float(hit_object.pos.y)
        source_end_time = float(hit_object.end_time)
        if (
                not math.isfinite(start)
                or abs(start) > _MAX_TIME
                or not math.isfinite(source_end_time)
                or abs(source_end_time) > _MAX_TIME
                or not math.isfinite(source_x)
                or abs(source_x) > _MAX_COORDINATE
                or not math.isfinite(source_y)
                or abs(source_y) > _MAX_COORDINATE
        ):
            raise ValueError("hit object exceeds supported limits")
        time[index] = start
        end_time[index] = source_end_time
        x[index] = source_x
        y[index] = source_y
        end_x[index] = x[index]
        end_y[index] = y[index]
        lazy_end_x[index] = x[index]
        lazy_end_y[index] = y[index]
        last_nested_x[index] = x[index]
        last_nested_y[index] = y[index]
        max_combo += 1

        inner = hit_object.kind
        if isinstance(inner, Slider):
            if inner.repeats > _MAX_REPEATS:
                raise ValueError("slider repeat count exceeds supported limit")
            if (
                    inner.expected_dist is not None
                    and (
                        not math.isfinite(float(inner.expected_dist))
                        or float(inner.expected_dist) > _MAX_SLIDER_DISTANCE
                    )
            ):
                raise ValueError("slider distance exceeds supported limit")
            kind[index] = 1
            n_sliders += 1
            repeats[index] = inner.repeats

            while (
                    timing_index + 1 < len(timing_points)
                    and timing_points[timing_index + 1].time <= start
            ):
                timing_index += 1
            while (
                    difficulty_index + 1 < len(difficulty_points)
                    and difficulty_points[difficulty_index + 1].time <= start
            ):
                difficulty_index += 1

            beat_length = (
                timing_points[timing_index].beat_len
                if timing_points and timing_points[timing_index].time <= start
                else 1000.0
            )
            slider_velocity = (
                difficulty_points[difficulty_index].slider_velocity
                if difficulty_points
                and difficulty_points[difficulty_index].time <= start
                else 1.0
            )
            adjusted_beat_length = get_precision_adjusted_beat_length(
                slider_velocity, beat_length
            )
            velocity = (
                100.0 * beatmap.slider_multiplier / adjusted_beat_length
                if adjusted_beat_length > 0.0
                else 0.0
            )
            tick_distance = (
                velocity * beat_length / beatmap.slider_tick_rate
                if slider_velocity > 0.0
                and beat_length > 0.0
                and beatmap.slider_tick_rate > 0.0
                else 0.0
            )
            for point in inner.control_points:
                point_x = float(point.pos.x)
                point_y = float(point.pos.y)
                if (
                        not math.isfinite(point_x)
                        or abs(point_x) > _MAX_COORDINATE
                        or not math.isfinite(point_y)
                        or abs(point_y) > _MAX_COORDINATE
                ):
                    raise ValueError("slider control point exceeds supported limit")
            expected_distance[index] = (
                float(inner.expected_dist)
                if inner.expected_dist is not None and inner.expected_dist > 0.0
                else 0.0
            )
            slider_controls[index] = inner.control_points
            velocity_array[index] = velocity
            tick_distance_array[index] = tick_distance
        elif isinstance(inner, (Spinner, HoldNote)):
            kind[index] = 2
            n_spinners += 1
        else:
            n_circles += 1

    summaries = _compiled_slider_summaries(
        slider_controls,
        time,
        kind,
        repeats,
        expected_distance,
        velocity_array,
        tick_distance_array,
        radius,
        _internal=True,
    )
    _validate_slider_summaries(summaries, kind)
    stack_end_x = x.copy()
    stack_end_y = y.copy()
    slider_indices = array.flatnonzero(kind == 1)
    end_x[slider_indices] += summaries[slider_indices, 0]
    end_y[slider_indices] += summaries[slider_indices, 1]
    lazy_end_x[slider_indices] += summaries[slider_indices, 2]
    lazy_end_y[slider_indices] += summaries[slider_indices, 3]
    last_nested_x[slider_indices] += summaries[slider_indices, 4]
    last_nested_y[slider_indices] += summaries[slider_indices, 5]
    slider_dist[slider_indices] = summaries[slider_indices, 6]
    slider_duration[slider_indices] = summaries[slider_indices, 7]
    end_time[slider_indices] = time[slider_indices] + summaries[slider_indices, 8]
    nested_count = int(summaries[slider_indices, 9].sum())
    max_combo += nested_count
    n_large_ticks += nested_count
    stack_end_x[slider_indices] += summaries[slider_indices, 10]
    stack_end_y[slider_indices] += summaries[slider_indices, 11]

    stack_height = _stack_heights(
        time,
        end_time,
        x,
        y,
        end_x if float(getattr(beatmap, "version", 14)) >= 6.0 else stack_end_x,
        end_y if float(getattr(beatmap, "version", 14)) >= 6.0 else stack_end_y,
        kind,
        stack_threshold,
        float(getattr(beatmap, "version", 14)),
    )

    return PackedOsuMap(
        time=time,
        end_time=end_time,
        x=x,
        y=y,
        end_x=end_x,
        end_y=end_y,
        lazy_end_x=lazy_end_x,
        lazy_end_y=lazy_end_y,
        last_nested_x=last_nested_x,
        last_nested_y=last_nested_y,
        kind=kind,
        repeats=repeats,
        slider_dist=slider_dist,
        slider_duration=slider_duration,
        stack_height=stack_height,
        n_circles=n_circles,
        n_sliders=n_sliders,
        n_spinners=n_spinners,
        max_combo=max_combo,
        n_large_ticks=n_large_ticks,
        truncated=len(source) > count,
    )


_stack_heights: Any = None
_slider_summary_kernel: Any = None
_preprocess: Any = None
_calculate_kernel: Any = None

if njit is not None:

    @_compile(cache=True)
    def _path_position(
            path_x: Any,
            path_y: Any,
            lengths: Any,
            path_count: int,
            progress: float,
            distance: float,
    ) -> tuple[float, float]:
        if progress <= 0.0:
            return path_x[0], path_y[0]
        if progress >= 1.0:
            return path_x[path_count - 1], path_y[path_count - 1]
        target = progress * distance
        lower = 1
        upper = path_count
        while lower < upper:
            middle = (lower + upper) >> 1
            if lengths[middle] < target:
                lower = middle + 1
            else:
                upper = middle
        index = lower
        if index >= path_count:
            return path_x[path_count - 1], path_y[path_count - 1]
        previous = index - 1
        span = lengths[index] - lengths[previous]
        if span <= 0.0:
            return path_x[index], path_y[index]
        fraction = (target - lengths[previous]) / span
        return (
            path_x[previous] + (path_x[index] - path_x[previous]) * fraction,
            path_y[previous] + (path_y[index] - path_y[previous]) * fraction,
        )

    @_compile(cache=True)
    def _lazy_step(
            cursor_x: float,
            cursor_y: float,
            travel: float,
            position_x: float,
            position_y: float,
            required: float,
            final: bool,
            target_x: float,
            target_y: float,
            factor: float,
    ) -> tuple[float, float, float]:
        movement_x = position_x - cursor_x
        movement_y = position_y - cursor_y
        if final:
            target_dx = target_x - cursor_x
            target_dy = target_y - cursor_y
            if (
                    target_dx * target_dx + target_dy * target_dy
                    < movement_x * movement_x + movement_y * movement_y
            ):
                movement_x = target_dx
                movement_y = target_dy
        movement_length = factor * math.sqrt(
            movement_x * movement_x + movement_y * movement_y
        )
        if movement_length > required:
            fraction = (movement_length - required) / movement_length
            cursor_x += movement_x * fraction
            cursor_y += movement_y * fraction
            travel += movement_length * fraction
        return cursor_x, cursor_y, travel

    @_compile(cache=True)
    def _slider_summary_kernel(
            time: Any,
            kind: Any,
            repeats: Any,
            expected_dist: Any,
            velocity: Any,
            tick_distance: Any,
            offsets: Any,
            control_x: Any,
            control_y: Any,
            control_type: Any,
            radius: float,
    ) -> tuple[Any, Any]:
        count = time.shape[0]
        summaries = np.zeros((count, 12), dtype=np.float64)
        slow = np.zeros(count, dtype=np.int8)
        path_x = np.empty(_MAX_PATH_POINTS, dtype=np.float64)
        path_y = np.empty(_MAX_PATH_POINTS, dtype=np.float64)
        lengths = np.empty(_MAX_PATH_POINTS, dtype=np.float64)
        stack_x = np.empty(
            (_MAX_BEZIER_STACK, _MAX_SEGMENT_CONTROLS), dtype=np.float64
        )
        stack_y = np.empty(
            (_MAX_BEZIER_STACK, _MAX_SEGMENT_CONTROLS), dtype=np.float64
        )
        stack_count = np.empty(_MAX_BEZIER_STACK, dtype=np.int16)
        left_x = np.empty(_MAX_SEGMENT_CONTROLS, dtype=np.float64)
        left_y = np.empty(_MAX_SEGMENT_CONTROLS, dtype=np.float64)
        right_x = np.empty(_MAX_SEGMENT_CONTROLS, dtype=np.float64)
        right_y = np.empty(_MAX_SEGMENT_CONTROLS, dtype=np.float64)
        mid_x = np.empty(_MAX_SEGMENT_CONTROLS, dtype=np.float64)
        mid_y = np.empty(_MAX_SEGMENT_CONTROLS, dtype=np.float64)
        lr_x = np.empty(_MAX_SEGMENT_CONTROLS * 2 - 1, dtype=np.float64)
        lr_y = np.empty(_MAX_SEGMENT_CONTROLS * 2 - 1, dtype=np.float64)

        for obj in range(count):
            if kind[obj] != 1:
                continue
            first = offsets[obj]
            last = offsets[obj + 1]
            if last - first < 2:
                slow[obj] = -1
                continue
            path_count = 0
            segment_start = first
            failed = 0
            for point_index in range(first, last):
                if control_type[point_index] < 0 and point_index < last - 1:
                    continue
                segment_count = point_index - segment_start + 1
                segment_type = control_type[segment_start]
                if segment_type < 0:
                    segment_type = SplineType.Linear.value
                if segment_type == SplineType.Catmull.value:
                    failed = 1
                    break
                if segment_count > _MAX_SEGMENT_CONTROLS:
                    failed = 2
                    break
                old_count = path_count
                if segment_type == SplineType.Linear.value:
                    if path_count + segment_count > _MAX_PATH_POINTS:
                        failed = 3
                        break
                    for control in range(segment_count):
                        path_x[path_count] = control_x[segment_start + control]
                        path_y[path_count] = control_y[segment_start + control]
                        path_count += 1
                elif (
                        segment_type == SplineType.PerfectCurve.value
                        and segment_count == 3
                ):
                    ax = control_x[segment_start]
                    ay = control_y[segment_start]
                    bx = control_x[segment_start + 1]
                    by = control_y[segment_start + 1]
                    cx = control_x[segment_start + 2]
                    cy = control_y[segment_start + 2]
                    cross = (by - ay) * (cx - ax) - (bx - ax) * (cy - ay)
                    arc_valid = abs(cross) > np.finfo(np.float32).eps
                    if arc_valid:
                        d = 2.0 * (
                            ax * (by - cy) + bx * (cy - ay) + cx * (ay - by)
                        )
                        a_sq = ax * ax + ay * ay
                        b_sq = bx * bx + by * by
                        c_sq = cx * cx + cy * cy
                        centre_x = (
                            a_sq * (by - cy)
                            + b_sq * (cy - ay)
                            + c_sq * (ay - by)
                        ) / d
                        centre_y = (
                            a_sq * (cx - bx)
                            + b_sq * (ax - cx)
                            + c_sq * (bx - ax)
                        ) / d
                        da_x = ax - centre_x
                        da_y = ay - centre_y
                        radius_arc = math.sqrt(da_x * da_x + da_y * da_y)
                        theta_start = math.atan2(da_y, da_x)
                        theta_end = math.atan2(cy - centre_y, cx - centre_x)
                        while theta_end < theta_start:
                            theta_end += 2.0 * math.pi
                        direction = 1.0
                        theta_range = theta_end - theta_start
                        if ((cy - ay) * (bx - ax) - (cx - ax) * (by - ay)) < 0.0:
                            direction = -1.0
                            theta_range = 2.0 * math.pi - theta_range
                        if 2.0 * radius_arc <= 0.1:
                            sub_points = 2
                        else:
                            divisor = 2.0 * math.acos(1.0 - 0.1 / radius_arc)
                            sub_points = (
                                2 if abs(divisor) <= np.finfo(np.float32).eps
                                else max(2, math.ceil(theta_range / divisor))
                            )
                        if sub_points >= 1000:
                            arc_valid = False
                        elif path_count + sub_points > _MAX_PATH_POINTS:
                            failed = 3
                            break
                        else:
                            for sample in range(sub_points):
                                fraction = sample / float(sub_points - 1)
                                theta = theta_start + fraction * direction * theta_range
                                path_x[path_count] = centre_x + math.cos(theta) * radius_arc
                                path_y[path_count] = centre_y + math.sin(theta) * radius_arc
                                path_count += 1
                    if arc_valid:
                        pass
                    else:
                        segment_type = SplineType.BSpline.value
                if segment_type == SplineType.BSpline.value:
                    stack_size = 1
                    stack_count[0] = segment_count
                    for control in range(segment_count):
                        stack_x[0, control] = control_x[segment_start + control]
                        stack_y[0, control] = control_y[segment_start + control]
                    while stack_size > 0 and failed == 0:
                        stack_size -= 1
                        controls_count = int(stack_count[stack_size])
                        flat = True
                        for control in range(controls_count - 2):
                            ddx = (
                                stack_x[stack_size, control]
                                - 2.0 * stack_x[stack_size, control + 1]
                                + stack_x[stack_size, control + 2]
                            )
                            ddy = (
                                stack_y[stack_size, control]
                                - 2.0 * stack_y[stack_size, control + 1]
                                + stack_y[stack_size, control + 2]
                            )
                            if ddx * ddx + ddy * ddy > 0.25:
                                flat = False
                                break
                        for control in range(controls_count):
                            mid_x[control] = stack_x[stack_size, control]
                            mid_y[control] = stack_y[stack_size, control]
                        for level in range(controls_count - 1, 0, -1):
                            target = controls_count - level - 1
                            left_x[target] = mid_x[0]
                            left_y[target] = mid_y[0]
                            right_x[level] = mid_x[level]
                            right_y[level] = mid_y[level]
                            for control in range(level):
                                mid_x[control] = (mid_x[control] + mid_x[control + 1]) * 0.5
                                mid_y[control] = (mid_y[control] + mid_y[control + 1]) * 0.5
                        left_x[controls_count - 1] = mid_x[0]
                        left_y[controls_count - 1] = mid_y[0]
                        right_x[0] = mid_x[0]
                        right_y[0] = mid_y[0]
                        if flat:
                            needed = 1 + max(0, controls_count - 2)
                            if path_count + needed > _MAX_PATH_POINTS:
                                failed = 3
                                break
                            path_x[path_count] = stack_x[stack_size, 0]
                            path_y[path_count] = stack_y[stack_size, 0]
                            path_count += 1
                            lr_count = controls_count * 2 - 1
                            for control in range(controls_count):
                                lr_x[control] = left_x[control]
                                lr_y[control] = left_y[control]
                            for control in range(1, controls_count):
                                lr_x[controls_count - 1 + control] = right_x[control]
                                lr_y[controls_count - 1 + control] = right_y[control]
                            control = 1
                            while control < lr_count - 2:
                                path_x[path_count] = (
                                    lr_x[control]
                                    + 2.0 * lr_x[control + 1]
                                    + lr_x[control + 2]
                                ) * 0.25
                                path_y[path_count] = (
                                    lr_y[control]
                                    + 2.0 * lr_y[control + 1]
                                    + lr_y[control + 2]
                                ) * 0.25
                                path_count += 1
                                control += 2
                        else:
                            if stack_size + 2 > _MAX_BEZIER_STACK:
                                failed = 4
                                break
                            stack_count[stack_size] = controls_count
                            for control in range(controls_count):
                                stack_x[stack_size, control] = right_x[control]
                                stack_y[stack_size, control] = right_y[control]
                            stack_size += 1
                            stack_count[stack_size] = controls_count
                            for control in range(controls_count):
                                stack_x[stack_size, control] = left_x[control]
                                stack_y[stack_size, control] = left_y[control]
                            stack_size += 1
                    if failed != 0:
                        break
                    if path_count >= _MAX_PATH_POINTS:
                        failed = 3
                        break
                    path_x[path_count] = control_x[point_index]
                    path_y[path_count] = control_y[point_index]
                    path_count += 1
                if (
                        old_count > 0
                        and old_count < path_count
                        and path_x[old_count - 1] == path_x[old_count]
                        and path_y[old_count - 1] == path_y[old_count]
                ):
                    for path_index in range(old_count, path_count - 1):
                        path_x[path_index] = path_x[path_index + 1]
                        path_y[path_index] = path_y[path_index + 1]
                    path_count -= 1
                segment_start = point_index
            if failed != 0:
                slow[obj] = failed
                continue
            if path_count < 2:
                slow[obj] = -1
                continue

            lengths[0] = 0.0
            calculated = 0.0
            for path_index in range(1, path_count):
                dx = path_x[path_index] - path_x[path_index - 1]
                dy = path_y[path_index] - path_y[path_index - 1]
                calculated += math.sqrt(dx * dx + dy * dy)
                lengths[path_index] = calculated
            distance = expected_dist[obj] if expected_dist[obj] > 0.0 else calculated
            if abs(calculated - distance) >= 2.220446049250313e-16:
                path_index = 1
                while path_index < path_count and lengths[path_index] < distance:
                    path_index += 1
                if path_index >= path_count:
                    path_index = path_count - 1
                previous = path_index - 1
                dx = path_x[path_index] - path_x[previous]
                dy = path_y[path_index] - path_y[previous]
                segment_length = math.sqrt(dx * dx + dy * dy)
                if segment_length <= 0.0:
                    slow[obj] = -1
                    continue
                scale = (distance - lengths[previous]) / segment_length
                path_x[path_index] = path_x[previous] + dx * scale
                path_y[path_index] = path_y[previous] + dy * scale
                lengths[path_index] = distance
                path_count = path_index + 1

            geometric_x, geometric_y = _path_position(
                path_x, path_y, lengths, path_count, 1.0, distance
            )
            summaries[obj, 10] = geometric_x
            summaries[obj, 11] = geometric_y

            speed = velocity[obj]
            if distance <= 0.0 or speed <= 0.0:
                continue
            span_count = int(repeats[obj]) + 1
            span_duration = distance / speed
            duration = span_count * span_duration
            tick_dist = max(0.0, min(tick_distance[obj], distance))
            min_end = speed * 10.0
            tick_count = 0
            d_tick = tick_dist
            if d_tick > 0.0:
                while d_tick <= distance and d_tick < distance - min_end:
                    tick_count += 1
                    d_tick += tick_dist
            nested_count = tick_count * span_count + span_count - 1

            previous_x = 0.0
            previous_y = 0.0
            nested_seen = 0
            late_d = 0.0
            late_time = -1.0
            for span in range(span_count):
                reversed_span = span % 2 == 1
                for tick_index in range(tick_count):
                    d_tick = (
                        (tick_count - tick_index) * tick_dist
                        if reversed_span else (tick_index + 1) * tick_dist
                    )
                    position_x, position_y = _path_position(
                        path_x, path_y, lengths, path_count, d_tick / distance, distance
                    )
                    previous_x = position_x
                    previous_y = position_y
                    nested_seen += 1
                    if span == span_count - 1:
                        time_progress = (
                            1.0 - d_tick / distance
                            if reversed_span else d_tick / distance
                        )
                        late_d = d_tick
                        late_time = time[obj] + span * span_duration + time_progress * span_duration
                if span < span_count - 1:
                    previous_x, previous_y = _path_position(
                        path_x,
                        path_y,
                        lengths,
                        path_count,
                        float((span + 1) % 2),
                        distance,
                    )
                    nested_seen += 1
            tail_x, tail_y = _path_position(
                path_x, path_y, lengths, path_count, float(span_count % 2), distance
            )
            penultimate_x = previous_x if nested_seen > 0 else 0.0
            penultimate_y = previous_y if nested_seen > 0 else 0.0

            tracking = max(duration - 36.0, duration / 2.0)
            late = late_time > time[obj] + tracking
            if late:
                tracking = late_time - time[obj]
            progress = tracking / span_duration
            progress_mod = progress % 1.0
            lazy_progress = 1.0 - progress_mod if progress % 2.0 >= 1.0 else progress_mod
            target_x, target_y = _path_position(
                path_x, path_y, lengths, path_count, lazy_progress, distance
            )
            cursor_x = 0.0
            cursor_y = 0.0
            travel = 0.0
            factor = 50.0 / radius if radius > 0.0 else 0.0
            for span in range(span_count):
                reversed_span = span % 2 == 1
                for tick_index in range(tick_count):
                    d_tick = (
                        (tick_count - tick_index) * tick_dist
                        if reversed_span else (tick_index + 1) * tick_dist
                    )
                    if late and span == span_count - 1 and d_tick == late_d:
                        continue
                    position_x, position_y = _path_position(
                        path_x, path_y, lengths, path_count, d_tick / distance, distance
                    )
                    cursor_x, cursor_y, travel = _lazy_step(
                        cursor_x, cursor_y, travel, position_x, position_y, 90.0,
                        False, target_x, target_y, factor,
                    )
                if span < span_count - 1:
                    position_x, position_y = _path_position(
                        path_x, path_y, lengths, path_count,
                        float((span + 1) % 2), distance,
                    )
                    cursor_x, cursor_y, travel = _lazy_step(
                        cursor_x, cursor_y, travel, position_x, position_y, 50.0,
                        False, target_x, target_y, factor,
                    )
            cursor_x, cursor_y, travel = _lazy_step(
                cursor_x, cursor_y, travel, tail_x, tail_y, 90.0,
                not late, target_x, target_y, factor,
            )
            if late:
                position_x, position_y = _path_position(
                    path_x, path_y, lengths, path_count, late_d / distance, distance
                )
                cursor_x, cursor_y, travel = _lazy_step(
                    cursor_x, cursor_y, travel, position_x, position_y, 90.0,
                    True, target_x, target_y, factor,
                )
            summaries[obj, 0] = tail_x
            summaries[obj, 1] = tail_y
            summaries[obj, 2] = cursor_x
            summaries[obj, 3] = cursor_y
            summaries[obj, 4] = penultimate_x
            summaries[obj, 5] = penultimate_y
            summaries[obj, 6] = travel
            summaries[obj, 7] = tracking
            summaries[obj, 8] = duration
            summaries[obj, 9] = nested_count
        return summaries, slow

    @_compile(cache=True)
    def _stack_heights(
            time: Any,
            end_time: Any,
            x: Any,
            y: Any,
            end_x: Any,
            end_y: Any,
            kind: Any,
            threshold: float,
            version: float,
    ) -> Any:
        count = time.shape[0]
        result = np.zeros(count, dtype=np.int16)
        if count == 0:
            return result

        threshold = max(0.0, threshold)
        stack_distance_sq = _STACK_DISTANCE * _STACK_DISTANCE
        if version >= 6.0:
            previous_non_spinner = np.empty(count, dtype=np.int32)
            previous = -1
            for i in range(count):
                previous_non_spinner[i] = previous
                if kind[i] != 2:
                    previous = i
            for i in range(count - 1, 0, -1):
                n = previous_non_spinner[i]
                active = i
                if result[active] != 0 or kind[active] == 2:
                    continue

                if kind[active] == 0:
                    while n >= 0:
                        if time[active] - end_time[n] > threshold:
                            break

                        dx = end_x[n] - x[active]
                        dy = end_y[n] - y[active]
                        if kind[n] == 1 and dx * dx + dy * dy < stack_distance_sq:
                            offset = result[active] - result[n] + 1
                            for j in range(n + 1, i + 1):
                                dx = end_x[n] - x[j]
                                dy = end_y[n] - y[j]
                                if dx * dx + dy * dy < stack_distance_sq:
                                    result[j] -= offset
                            break

                        dx = x[n] - x[active]
                        dy = y[n] - y[active]
                        if dx * dx + dy * dy < stack_distance_sq:
                            result[n] = result[active] + 1
                            active = n
                        n = previous_non_spinner[n]
                elif kind[active] == 1:
                    while n >= 0:
                        if time[active] - time[n] > threshold:
                            break

                        dx = end_x[n] - x[active]
                        dy = end_y[n] - y[active]
                        if dx * dx + dy * dy < stack_distance_sq:
                            result[n] = result[active] + 1
                            active = n
                        n = previous_non_spinner[n]
        else:
            for i in range(count):
                if result[i] != 0 and kind[i] != 1:
                    continue
                start_time = end_time[i]
                slider_stack = 0
                for j in range(i + 1, count):
                    if time[j] - threshold > start_time:
                        break
                    dx = x[j] - x[i]
                    dy = y[j] - y[i]
                    if dx * dx + dy * dy < stack_distance_sq:
                        result[i] += 1
                        start_time = time[j]
                    else:
                        dx = x[j] - end_x[i]
                        dy = y[j] - end_y[i]
                        if dx * dx + dy * dy < stack_distance_sq:
                            slider_stack += 1
                            result[j] -= slider_stack
                            start_time = time[j]
        return result


    @_compile(cache=True, inline="always", fastmath=True)
    def _clamp(value: float, lower: float, upper: float) -> float:
        return min(max(value, lower), upper)


    @_compile(cache=True, inline="always", fastmath=True)
    def _smoothstep(value: float, start: float, end: float) -> float:
        value = _clamp((value - start) / (end - start), 0.0, 1.0)
        return value * value * (3.0 - 2.0 * value)


    @_compile(cache=True, inline="always", fastmath=True)
    def _smootherstep(value: float, start: float, end: float) -> float:
        value = _clamp((value - start) / (end - start), 0.0, 1.0)
        return value * value * value * (value * (6.0 * value - 15.0) + 10.0)


    @_compile(cache=True, inline="always", fastmath=True)
    def _norm2(a: float, b: float) -> float:
        return math.sqrt(a * a + b * b)


    @_compile(cache=True, inline="always", fastmath=True)
    def _decay(base: float, milliseconds: float) -> float:
        return float(base ** (milliseconds / 1000.0))


    @_compile(cache=True, inline="always", fastmath=True)
    def _high_bpm_bonus(milliseconds: float, base: float) -> float:
        return float(1.0 / (1.0 - base ** (milliseconds / 1000.0)))


    @_compile(cache=True, inline="always", fastmath=True)
    def _weighted_count(values: Any, max_value: float) -> float:
        if max_value <= 0.0:
            return 0.0
        total = 0.0
        for value in values:
            total += 1.0 / (1.0 + math.exp(-(value / max_value * 12.0 - 6.0)))
        return total


    @_compile(cache=True, fastmath=True)
    def _harmonic(values: Any, scale: float) -> float:
        ordered = np.sort(values)[::-1]
        result = 0.0
        for index in range(ordered.shape[0]):
            value = ordered[index]
            if value <= 0.0:
                break
            index_float = float(index)
            weight = (1.0 + scale / (1.0 + index_float)) / (
                index_float ** 0.9 + 1.0 + scale / (1.0 + index_float)
            )
            result += value * weight
        return result


    @_compile(cache=True, inline="always", fastmath=True)
    def _reading_opacity(
            object_time: float,
            current_time: float,
            raw_preempt: float,
    ) -> float:
        fade_duration = 400.0 * min(1.0, raw_preempt / 450.0)
        if fade_duration <= 0.0:
            return 0.0
        return _clamp(
            (current_time - (object_time - raw_preempt)) / fade_duration,
            0.0,
            1.0,
        )


    @_compile(cache=True, fastmath=True)
    def _reading_constant_angle_nerf(
            index: int,
            time: Any,
            adjusted_delta: Any,
            lazy_jump: Any,
            angle: Any,
            has_angle: Any,
            clock_rate: float,
    ) -> float:
        constant_angle_count = 0.0
        current_time_gap = 0.0
        loop_prev0 = index
        loop_prev1 = -1
        loop_prev2 = -1
        loop_index = index - 1

        while loop_index >= 1 and current_time_gap < 2000.0:
            long_interval_factor = 1.0 - _clamp(
                (adjusted_delta[loop_index] - 200.0) / 1800.0,
                0.0,
                1.0,
            )
            if has_angle[loop_index] and has_angle[index]:
                angle_difference = abs(angle[index] - angle[loop_index])
                alternating = math.pi
                if (
                        has_angle[loop_prev0]
                        and loop_prev1 >= 0
                        and has_angle[loop_prev1]
                        and loop_prev2 >= 0
                        and has_angle[loop_prev2]
                ):
                    alternating = abs(angle[loop_prev1] - angle[loop_index])
                    alternating += abs(angle[loop_prev2] - angle[loop_prev0])
                    weight = _clamp(
                        (min(angle[loop_index], angle[loop_prev0])
                         * 180.0 / math.pi - 20.0) / -15.0,
                        0.0,
                        1.0,
                    )
                    weight *= _clamp(
                        (max(angle[loop_index], angle[loop_prev0])
                         * 180.0 / math.pi - 60.0) / 60.0,
                        0.0,
                        1.0,
                    )
                    alternating = math.pi + (
                        0.1 * alternating - math.pi
                    ) * weight

                stack_factor = _smootherstep(
                    lazy_jump[loop_index], 0.0, 50.0
                )
                constant_angle_count += math.cos(
                    3.0 * min(
                        math.radians(30.0),
                        min(angle_difference, alternating) * stack_factor,
                    )
                ) * long_interval_factor

            current_time_gap = (
                time[index] - time[loop_index]
            ) / clock_rate
            loop_prev2 = loop_prev1
            loop_prev1 = loop_prev0
            loop_prev0 = loop_index
            loop_index -= 1

        if constant_angle_count == 0.0:
            return 1.0
        return _clamp(2.0 / constant_angle_count, 0.2, 1.0)


    @_compile(cache=True, fastmath=True)
    def _reading_value(
            index: int,
            time: Any,
            kind: Any,
            adjusted_delta: Any,
            lazy_jump: Any,
            angle: Any,
            has_angle: Any,
            clock_rate: float,
            raw_preempt: float,
    ) -> float:
        if index <= 1 or kind[index] == 2:
            return 0.0

        past_influence = 0.0
        previous = index - 1
        while previous >= 1:
            raw_gap = time[index] - time[previous]
            if raw_gap > 3000.0 * clock_rate or raw_gap > raw_preempt:
                break
            opacity = _reading_opacity(
                time[index], time[previous], raw_preempt
            )
            opacity *= _smootherstep(lazy_jump[previous], 15.0, 150.0)
            opacity *= _clamp(
                2.0 - raw_gap / clock_rate / 1500.0,
                0.0,
                1.0,
            )
            past_influence += opacity
            previous -= 1

        visible_density = 0.0
        following = index + 1
        while following < time.shape[0]:
            raw_gap = time[following] - time[index]
            if raw_gap > 3000.0 * clock_rate or raw_gap > raw_preempt:
                break
            opacity = _reading_opacity(
                time[following], time[index], raw_preempt
            )
            opacity *= _clamp(
                2.0 - raw_gap / clock_rate / 1500.0,
                0.0,
                1.0,
            )
            visible_density += opacity
            following += 1

        velocity = max(1.0, lazy_jump[index] / adjusted_delta[index])
        angle_nerf = _reading_constant_angle_nerf(
            index,
            time,
            adjusted_delta,
            lazy_jump,
            angle,
            has_angle,
            clock_rate,
        )
        future = math.sqrt(visible_density)
        if index + 1 < time.shape[0]:
            future *= _smootherstep(lazy_jump[index + 1], 15.0, 150.0)
        density = max(
            (past_influence + future) ** 1.7
            * 0.4 * angle_nerf * velocity - 2.5,
            0.0,
        ) ** 0.45 * 2.4

        preempt = raw_preempt / clock_rate
        short_preempt = max(500.0 - preempt, 0.0)
        preempt_difficulty = (
            short_preempt ** 2.5 / 140000.0 * angle_nerf * velocity
        )
        reading = (
            preempt_difficulty ** 1.5 + density ** 1.5
        ) ** (1.0 / 1.5)
        reading *= 1.0 / (
            1.0 - 0.8 ** (adjusted_delta[index] / 1000.0)
        )
        return reading


    @_compile(cache=True, fastmath=True)
    def _reading_difficulty(values: Any, time: Any, clock_rate: float) -> float:
        count = values.shape[0]
        if count <= 1:
            return 0.0
        reduced_count = 0
        reduced_end = time[1] / clock_rate + 60000.0
        for index in range(1, count):
            if time[index] / clock_rate > reduced_end:
                break
            reduced_count += 1

        transformed = np.zeros(count, dtype=np.float64)
        positive_count = 0
        for index in range(count):
            if values[index] <= 0.0:
                continue
            value = values[index]
            if positive_count < reduced_count and reduced_count > 0:
                scale = math.log10(
                    1.0 + 9.0 * _clamp(
                        positive_count / reduced_count, 0.0, 1.0
                    )
                )
                value *= scale
            transformed[positive_count] = value
            positive_count += 1
        return _harmonic(transformed[:positive_count], 1.0)


    @_compile(cache=True, fastmath=True)
    def _peak_value(values: Any, time: Any) -> float:
        count = values.shape[0]
        peaks = np.zeros(count, dtype=np.float64)
        peak_count = 0
        current_peak = 0.0
        current_end = math.ceil(time[0] / 400.0) * 400.0 if count else 0.0

        for index in range(count):
            while time[index] > current_end:
                if peak_count < count:
                    peaks[peak_count] = current_peak
                    peak_count += 1
                current_peak = 0.0
                skipped = int((time[index] - current_end) / 400.0) + 1
                current_end += skipped * 400.0
            current = values[index]
            if current > current_peak:
                current_peak = current

        if count:
            if peak_count >= count:
                raise ValueError("strain peak capacity exceeded")
            peaks[peak_count] = current_peak
            peak_count += 1

        ordered = np.sort(peaks[:peak_count])[::-1]
        result = 0.0
        weight = 1.0
        for index in range(ordered.shape[0]):
            value = ordered[index]
            if value <= 0.0:
                break
            if index < 10:
                scale = math.log10(1.0 + 9.0 * min(index / 10.0, 1.0))
                value *= 0.727 + (1.0 - 0.727) * scale
            result += value * weight
            weight *= 0.9
        return result


    @_compile(cache=True, fastmath=True)
    def _variable_peak_value(values: Any, time: Any, clock_rate: float) -> float:
        count = values.shape[0]
        if count == 0:
            return 0.0

        capacity = count + 512
        peak_values = np.zeros(capacity, dtype=np.float64)
        peak_lengths = np.zeros(capacity, dtype=np.float64)
        peak_count = 0
        total_length = 0.0
        queued_values = np.zeros(count, dtype=np.float64)
        queued_times = np.zeros(count, dtype=np.float64)
        queue_start = 0
        queue_end = 0

        section_begin = time[0] / clock_rate
        section_end = section_begin + 400.0
        current_peak = values[0]

        for index in range(1, count):
            current_time = time[index] / clock_rate
            previous_time = time[index - 1] / clock_rate
            while current_time > section_end:
                if peak_count >= capacity:
                    raise ValueError("strain peak capacity exceeded")
                section_length = round(section_end - section_begin)
                insert = peak_count
                while insert > 0 and peak_values[insert - 1] < current_peak:
                    peak_values[insert] = peak_values[insert - 1]
                    peak_lengths[insert] = peak_lengths[insert - 1]
                    insert -= 1
                peak_values[insert] = current_peak
                peak_lengths[insert] = section_length
                peak_count += 1
                total_length += section_length
                while total_length > 44_000.0 and peak_count > 0:
                    peak_count -= 1
                    total_length -= peak_lengths[peak_count]

                section_begin = section_end
                current_peak = values[index - 1] * _decay(
                    0.2, section_begin - previous_time
                )
                if queue_start < queue_end:
                    queued_strain = queued_values[queue_start]
                    section_end = queued_times[queue_start] + 400.0
                    queue_start += 1
                    current_peak = max(current_peak, queued_strain)
                else:
                    section_end = section_begin + 400.0

            current_strain = values[index]
            if current_strain > current_peak:
                queue_start = 0
                queue_end = 0
                if peak_count >= capacity:
                    raise ValueError("strain peak capacity exceeded")
                section_length = round(current_time - section_begin)
                insert = peak_count
                while insert > 0 and peak_values[insert - 1] < current_peak:
                    peak_values[insert] = peak_values[insert - 1]
                    peak_lengths[insert] = peak_lengths[insert - 1]
                    insert -= 1
                peak_values[insert] = current_peak
                peak_lengths[insert] = section_length
                peak_count += 1
                total_length += section_length
                while total_length > 44_000.0 and peak_count > 0:
                    peak_count -= 1
                    total_length -= peak_lengths[peak_count]
                section_begin = current_time
                section_end = section_begin + 400.0
                current_peak = current_strain
            else:
                while (
                        queue_end > queue_start
                        and queued_values[queue_end - 1] < current_strain
                ):
                    queue_end -= 1
                if queue_end >= count:
                    raise ValueError("strain queue capacity exceeded")
                queued_values[queue_end] = current_strain
                queued_times[queue_end] = current_time
                queue_end += 1

        if peak_count >= capacity:
            raise ValueError("strain peak capacity exceeded")
        section_length = round(section_end - section_begin)
        insert = peak_count
        while insert > 0 and peak_values[insert - 1] < current_peak:
            peak_values[insert] = peak_values[insert - 1]
            peak_lengths[insert] = peak_lengths[insert - 1]
            insert -= 1
        peak_values[insert] = current_peak
        peak_lengths[insert] = section_length
        peak_count += 1
        total_length += section_length
        while total_length > 44_000.0 and peak_count > 0:
            peak_count -= 1
            total_length -= peak_lengths[peak_count]

        reduced_values = np.zeros(capacity, dtype=np.float64)
        reduced_lengths = np.zeros(capacity, dtype=np.float64)
        reduced_count = 0
        reduced_time = 0.0
        skipped = 0
        while skipped < peak_count and reduced_time < 4000.0:
            value = peak_values[skipped]
            length = peak_lengths[skipped]
            added = 0.0
            chunks = math.ceil(length / 20.0)
            if reduced_count + chunks > capacity:
                raise ValueError("reduced strain capacity exceeded")
            while added < length:
                scale = math.log10(
                    1.0
                    + 9.0
                    * _clamp((reduced_time + added) / 4000.0, 0.0, 1.0)
                )
                chunk = min(20.0, length - added)
                reduced_values[reduced_count] = value * (
                    0.727 + (1.0 - 0.727) * scale
                )
                reduced_lengths[reduced_count] = round(chunk)
                reduced_count += 1
                added += 20.0
            reduced_time += length
            skipped += 1

        if reduced_count + peak_count - skipped > capacity:
            raise ValueError("reduced strain capacity exceeded")
        for index in range(skipped, peak_count):
            reduced_values[reduced_count] = peak_values[index]
            reduced_lengths[reduced_count] = peak_lengths[index]
            reduced_count += 1

        for index in range(1, reduced_count):
            value = reduced_values[index]
            length = reduced_lengths[index]
            insert = index
            while insert > 0 and reduced_values[insert - 1] < value:
                reduced_values[insert] = reduced_values[insert - 1]
                reduced_lengths[insert] = reduced_lengths[insert - 1]
                insert -= 1
            reduced_values[insert] = value
            reduced_lengths[insert] = length

        difficulty = 0.0
        weighted_time = 0.0
        for index in range(reduced_count):
            end = weighted_time + reduced_lengths[index] / 400.0
            weight = 0.9 ** weighted_time - 0.9 ** end
            difficulty += reduced_values[index] * weight
            weighted_time = end
        return difficulty / 0.1


    @_compile(cache=True, fastmath=True)
    def _preprocess(
            time: Any,
            end_time: Any,
            x: Any,
            y: Any,
            lazy_end_x: Any,
            lazy_end_y: Any,
            last_nested_x: Any,
            last_nested_y: Any,
            kind: Any,
            repeats: Any,
            slider_dist: Any,
            slider_duration: Any,
            stack_height: Any,
            clock_rate: float,
            radius: float,
            scale: float,
    ) -> Any:
        count = time.shape[0]
        delta = np.zeros(count, dtype=np.float64)
        adjusted_delta = np.zeros(count, dtype=np.float64)
        jump = np.zeros(count, dtype=np.float64)
        lazy_jump = np.zeros(count, dtype=np.float64)
        min_jump_time = np.zeros(count, dtype=np.float64)
        travel_dist = np.zeros(count, dtype=np.float64)
        travel_time = np.zeros(count, dtype=np.float64)
        lazy_travel_dist = np.zeros(count, dtype=np.float64)
        last_object_end_delta_time = np.zeros(count, dtype=np.float64)
        angle = np.zeros(count, dtype=np.float64)
        has_angle = np.zeros(count, dtype=np.uint8)
        normalised_vector_angle = np.zeros(count, dtype=np.float64)
        small_bonus = max(1.0, 1.0 + (30.0 - radius) / 70.0)

        offset_scale = scale * -6.4
        sx = x + stack_height * offset_scale
        sy = y + stack_height * offset_scale
        lex = lazy_end_x + stack_height * offset_scale
        ley = lazy_end_y + stack_height * offset_scale
        lnx = last_nested_x + stack_height * offset_scale
        lny = last_nested_y + stack_height * offset_scale

        for index in range(count):
            if kind[index] == 1:
                lazy = slider_dist[index]
                lazy_travel_dist[index] = lazy
                travel_dist[index] = lazy * max(1.0, float(repeats[index]) ** 0.3)
                travel_time[index] = max(
                    slider_duration[index] / clock_rate,
                    _MIN_DELTA,
                )

            if index == 0:
                delta[index] = 0.0
                adjusted_delta[index] = _MIN_DELTA
                min_jump_time[index] = _MIN_DELTA
                last_object_end_delta_time[index] = _MIN_DELTA
                continue

            delta[index] = (time[index] - time[index - 1]) / clock_rate
            adjusted_delta[index] = max(delta[index], _MIN_DELTA)
            min_jump_time[index] = adjusted_delta[index]
            if index == 1:
                last_object_end_delta_time[index] = adjusted_delta[index]
            else:
                last_object_end_delta_time[index] = max(
                    (time[index] - end_time[index - 1]) / clock_rate,
                    _MIN_DELTA,
                )

            if kind[index] == 2 or kind[index - 1] == 2:
                continue

            last_x = (
                lex[index - 1]
                if index > 1 and kind[index - 1] == 1
                else sx[index - 1]
            )
            last_y = (
                ley[index - 1]
                if index > 1 and kind[index - 1] == 1
                else sy[index - 1]
            )
            dx = sx[index] - sx[index - 1]
            dy = sy[index] - sy[index - 1]
            jump[index] = _norm2(dx, dy) * 50.0 / radius
            dx = sx[index] - last_x
            dy = sy[index] - last_y
            lazy_jump[index] = _norm2(dx, dy) * 50.0 / radius

            if index > 1 and kind[index - 1] == 1:
                previous_travel_time = max(travel_time[index - 1], _MIN_DELTA)
                min_jump_time[index] = max(
                    adjusted_delta[index] - previous_travel_time, _MIN_DELTA
                )

            if index >= 3 and kind[index - 2] != 2:
                previous_slider_travel = (
                    kind[index - 1] == 1 and travel_dist[index - 1] > 0.0
                )
                last_cursor_x = sx[index - 1] if previous_slider_travel else last_x
                last_cursor_y = sy[index - 1] if previous_slider_travel else last_y
                previous_x = lex[index - 2] if kind[index - 2] == 1 else sx[index - 2]
                previous_y = ley[index - 2] if kind[index - 2] == 1 else sy[index - 2]
                first_x = previous_x - last_cursor_x
                first_y = previous_y - last_cursor_y
                second_x = sx[index] - last_cursor_x
                second_y = sy[index] - last_cursor_y
                dot = first_x * second_x + first_y * second_y
                cross = abs(first_x * second_y - first_y * second_x)
                normalised_vector_angle[index] = math.atan2(
                    abs(second_y), abs(second_x)
                )
                direct_angle = math.atan2(cross, dot)
                slider_angle = direct_angle
                if previous_slider_travel:
                    slider_first_x = lnx[index - 1] - lex[index - 1]
                    slider_first_y = lny[index - 1] - ley[index - 1]
                    slider_second_x = sx[index] - lex[index - 1]
                    slider_second_y = sy[index] - ley[index - 1]
                    slider_angle = math.atan2(
                        abs(
                            slider_first_x * slider_second_y
                            - slider_first_y * slider_second_x
                        ),
                        slider_first_x * slider_second_x
                        + slider_first_y * slider_second_y,
                    )
                angle[index] = min(direct_angle, slider_angle)
                has_angle[index] = 1

        return (
            delta,
            adjusted_delta,
            jump,
            lazy_jump,
            min_jump_time,
            travel_dist,
            travel_time,
            lazy_travel_dist,
            last_object_end_delta_time,
            angle,
            has_angle,
            normalised_vector_angle,
            sx,
            sy,
            small_bonus,
        )


    @_compile(cache=True, inline="always", fastmath=True)
    def _flow_overlap(
            first_x: float,
            first_y: float,
            second_x: float,
            second_y: float,
            radius: float,
    ) -> float:
        distance = _norm2(first_x - second_x, first_y - second_y)
        base = max(distance - radius, 0.0) / radius
        return float(_clamp(1.0 - base * base, 0.0, 1.0))


    @_compile(cache=True, inline="always", fastmath=True)
    def _double_tap_feasibility(
            index: int,
            next_index: int,
            delta: Any,
            lazy_jump: Any,
            hit_window_great: float,
    ) -> float:
        if next_index < 0:
            return 0.0
        current_delta = max(delta[index], 1.0)
        next_delta = max(delta[next_index], 1.0)
        delta_difference = abs(next_delta - current_delta)
        speed_ratio = current_delta / max(current_delta, delta_difference)
        window_ratio = min(current_delta / hit_window_great, 1.0)
        window_ratio = window_ratio ** 5
        distance_ratio = _clamp((100.0 - lazy_jump[index]) / 50.0, 0.0, 1.0)
        distance_factor = distance_ratio * distance_ratio
        return float(1.0 - speed_ratio ** (distance_factor * (1.0 - window_ratio)))


    @_compile(cache=True, inline="always", fastmath=True)
    def _speed_value(
            index: int,
            kind: Any,
            delta: Any,
            adjusted_delta: Any,
            lazy_jump: Any,
            hit_window_great: float,
            bpm_bonus: float,
    ) -> float:
        if index == 0 or kind[index] == 2:
            return 0.0
        strain_time = adjusted_delta[index]
        next_index = index + 1
        double_tap = 1.0 - _double_tap_feasibility(
            index,
            next_index,
            delta,
            lazy_jump,
            hit_window_great,
        ) if next_index < adjusted_delta.shape[0] else 1.0
        strain_time /= _clamp(
            (strain_time / hit_window_great) / 0.93,
            0.92,
            1.0,
        )
        speed_bonus = 0.0
        if 60000.0 / (strain_time * 4.0) > 200.0:
            base = (75.0 - strain_time) / 40.0
            speed_bonus = 0.75 * base * base
        speed = (1.0 + speed_bonus) * 1000.0 / strain_time
        speed *= bpm_bonus
        return float(speed * double_tap)


    @_compile(cache=True, inline="always", fastmath=True)
    def _rhythm_effective(ratio: float) -> float:
        fraction = ratio - math.trunc(ratio)
        distance = 0.5 - abs(fraction - 0.5)
        smooth = _smoothstep(distance, 0.0, 0.5)
        return 1.0 + 26.0 * min(0.5, smooth)


    @_compile(cache=True, fastmath=True)
    def _rhythm_value(
            index: int,
            time: Any,
            delta: Any,
            kind: Any,
            min_jump_time: Any,
            last_object_end_delta_time: Any,
            lazy_jump: Any,
            hit_window_great: float,
            clock_rate: float,
            island_deltas: Any,
            island_counts: Any,
            island_occurrences: Any,
    ) -> float:
        if index <= 0 or kind[index] == 2:
            return 0.0

        history_time_max = 5000.0
        history_objects_max = 32
        epsilon = hit_window_great * 0.3
        historical_note_count = min(max(index - 1, 0), history_objects_max)
        rhythm_start = 0
        while (
                rhythm_start < historical_note_count - 2
                and (time[index] - time[index - rhythm_start - 1]) / clock_rate
                < history_time_max
        ):
            rhythm_start += 1

        prev_index = index - rhythm_start - 1
        prev_prev_index = prev_index - 1
        if prev_index < 0:
            return 0.0

        max_int = 2147483647
        island_delta = max_int
        island_count = 1
        previous_island_delta = max_int
        previous_island_count = 1
        island_total = 0
        start_difficulty = 0.0
        first_delta_switch = False
        complexity = 0.0

        for history_index in range(rhythm_start, 0, -1):
            current_index = index - history_index
            if kind[current_index] == 2:
                continue

            time_decay = (
                history_time_max - (time[index] - time[current_index]) / clock_rate
            ) / history_time_max
            note_decay = (historical_note_count - history_index) / historical_note_count
            historical_decay = min(note_decay, time_decay)
            current_delta = max(delta[current_index], 1e-7)
            previous_delta = max(delta[prev_index], 1e-7)
            difference = abs(previous_delta - current_delta)

            if island_delta == max_int:
                island_delta = max(int(current_delta), 25)
            ratio = max(previous_delta, current_delta) / min(
                previous_delta, current_delta
            )
            difference_multiplier = _clamp(2.0 - ratio / 8.0, 0.0, 1.0)
            window_penalty = _clamp(
                (difference - epsilon) / epsilon,
                0.0,
                1.0,
            )
            effective = _rhythm_effective(ratio) * window_penalty * difference_multiplier

            if kind[prev_index] == 1:
                lazy_ratio = max(min_jump_time[current_index], current_delta) / min(
                    min_jump_time[current_index], current_delta
                )
                real_ratio = max(last_object_end_delta_time[current_index], current_delta) / min(
                    last_object_end_delta_time[current_index], current_delta
                )
                effective = min(
                    effective,
                    _rhythm_effective(lazy_ratio),
                    _rhythm_effective(real_ratio),
                )

            if difference < epsilon:
                island_count += 1

            if first_delta_switch:
                if difference > epsilon:
                    if kind[current_index] == 1:
                        effective *= 0.5
                    if (
                            island_count > 1
                            and previous_island_count > 1
                            and abs(island_delta - previous_island_delta) < epsilon
                            and island_count % 2 == previous_island_count % 2
                    ):
                        effective *= 0.5
                    if (
                            prev_prev_index >= 0
                            and max(delta[prev_prev_index], 1e-7)
                            > previous_delta + epsilon
                            and previous_delta > current_delta + epsilon
                    ):
                        effective *= 0.125
                    if previous_island_count == island_count:
                        effective *= 0.5
                    if previous_delta > current_delta + epsilon:
                        effective *= 0.65

                    found = False
                    for island_index in range(island_total):
                        if (
                                abs(island_deltas[island_index] - island_delta) < epsilon
                                and island_counts[island_index] == island_count
                        ):
                            if (
                                    abs(previous_island_delta - island_delta) < epsilon
                                    and previous_island_count == island_count
                            ):
                                island_occurrences[island_index] += 1
                            occurrence = island_occurrences[island_index]
                            power = 2.75 / (
                                1.0 + math.exp(0.24 * (58.33 - island_delta))
                            )
                            effective *= min(
                                3.0 / occurrence,
                                (1.0 / occurrence) ** power,
                            )
                            found = True
                            break
                    if not found and island_total < history_objects_max:
                        island_deltas[island_total] = island_delta
                        island_counts[island_total] = island_count
                        island_occurrences[island_total] = 1
                        island_total += 1

                    previous_feasibility = _double_tap_feasibility(
                        prev_index,
                        current_index,
                        delta,
                        lazy_jump,
                        hit_window_great,
                    )
                    effective *= 1.0 - previous_feasibility * 0.75
                    if island_count > 1:
                        complexity += math.sqrt(max(effective * start_difficulty, 0.0)) * historical_decay
                    else:
                        complexity += 0.7 * historical_decay
                    start_difficulty = effective
                    if previous_delta + epsilon < current_delta:
                        first_delta_switch = False
                    previous_island_delta = island_delta
                    previous_island_count = island_count
                    island_delta = max(int(current_delta), 25)
                    island_count = 1
            elif previous_delta > current_delta + epsilon:
                first_delta_switch = True
                if kind[current_index] == 1:
                    effective *= 0.6
                if kind[prev_index] == 1:
                    effective *= 0.6
                start_difficulty = effective
                island_delta = max(int(current_delta), 25)
                island_count = 1

            prev_prev_index = prev_index
            prev_index = current_index

        section_factor = _clamp((island_count - 22.0) / (3.0 - 22.0), 0.0, 1.0)
        return math.sqrt(4.0 + complexity * 0.95 * section_factor) / 2.0


    @_compile(cache=True, inline="always", fastmath=True)
    def _aim_value(
            index: int,
            kind: Any,
            adjusted_delta: Any,
            jump: Any,
            lazy_jump: Any,
            travel_dist: Any,
            travel_time: Any,
            lazy_travel_dist: Any,
            angle: Any,
            has_angle: Any,
            normalised_vector_angle: Any,
            stacked_x: Any,
            stacked_y: Any,
            object_radius: float,
            small_bonus: float,
            sqrt_small_bonus: float,
            agility: float,
            with_slider: bool,
    ) -> Any:
        if index == 0 or kind[index] == 2:
            return 0.0, 0.0, 0.0, 0.0

        if index <= 2 or kind[index - 1] == 2:
            return 0.0, agility, 0.0, 0.0

        current_distance = lazy_jump[index] if with_slider else jump[index]
        current_velocity = current_distance / adjusted_delta[index]
        previous_distance = lazy_jump[index - 1] if with_slider else jump[index - 1]
        previous_velocity = previous_distance / adjusted_delta[index - 1]

        if with_slider and kind[index - 1] == 1:
            current_velocity = max(
                current_velocity,
                (lazy_travel_dist[index - 1] + lazy_jump[index])
                / adjusted_delta[index],
            )
        flow_velocity = current_velocity

        snap = current_velocity

        if has_angle[index] and has_angle[index - 1]:
            constant_angle_count = 0.0
            lower = max(1, index - 6)
            for previous in range(index - 1, lower - 1, -1):
                if max(adjusted_delta[index], adjusted_delta[previous]) > 1.1 * min(
                    adjusted_delta[index], adjusted_delta[previous]
                ):
                    break
                angle_difference = abs(
                    normalised_vector_angle[index]
                    - normalised_vector_angle[previous]
                )
                constant_angle_count += math.cos(
                    8.0 * min(math.radians(11.25), angle_difference)
                )
            ratio = (
                1.0
                if constant_angle_count == 0.0
                else min(0.5 / constant_angle_count, 1.0)
            )
            vector_repetition = ratio * ratio
            stack_factor = _smootherstep(lazy_jump[index], 0.0, 100.0)
            angle_difference_adjusted = math.cos(
                2.0
                * min(
                    math.radians(45.0),
                    abs(angle[index] - angle[index - 1]) * stack_factor,
                )
            )
            base_nerf = 1.0 - 0.15 * _smoothstep(
                angle[index - 1], math.radians(140.0), math.radians(40.0)
            ) * angle_difference_adjusted
            snap *= (
                base_nerf
                + (1.0 - base_nerf) * vector_repetition * 0.5 * stack_factor
            ) ** 2

            current_angle = angle[index]
            previous_angle = angle[index - 1]
            velocity_influence = min(current_velocity, previous_velocity)
            current_angle = angle[index]
            acute = 0.0
            if max(adjusted_delta[index], adjusted_delta[index - 1]) < 1.25 * min(
                    adjusted_delta[index], adjusted_delta[index - 1]
            ):
                acute = _smoothstep(
                    current_angle, math.radians(140.0), math.radians(40.0)
                )
                previous_acute = _smoothstep(
                    previous_angle, math.radians(140.0), math.radians(40.0)
                )
                acute *= 0.08 + 0.92 * (1.0 - min(acute, previous_acute ** 3))
                acute *= velocity_influence * _smootherstep(
                    60000.0 / (adjusted_delta[index] * 2.0), 300.0, 400.0
                ) * _smootherstep(current_distance, 0.0, 200.0)
            wide = _smoothstep(
                current_angle, math.radians(40.0), math.radians(140.0)
            )
            previous_wide = _smoothstep(
                previous_angle, math.radians(40.0), math.radians(140.0)
            )
            wide *= 0.25 + 0.75 * (1.0 - min(wide, previous_wide ** 3))
            wide *= min(
                max(
                    current_distance,
                    lazy_travel_dist[index - 1] + lazy_jump[index]
                    if with_slider and kind[index - 1] == 1
                    else current_distance,
                ) / adjusted_delta[index] ** 1.45,
                previous_distance / adjusted_delta[index - 1] ** 1.45,
            )
            if index >= 4:
                distance = _norm2(
                    stacked_x[index - 3] - stacked_x[index - 1],
                    stacked_y[index - 3] - stacked_y[index - 1],
                )
                if distance < 1.0:
                    wide *= 1.0 - 0.55 * (1.0 - distance)
            snap += max(acute * 2.41, wide * 9.67)

            wiggle = (
                velocity_influence
                * _smootherstep(current_distance, 50.0, 100.0)
                * _clamp((current_distance - 300.0) / (100.0 - 300.0), 0.0, 1.0) ** 1.8
                * _smootherstep(current_angle, math.radians(110.0), math.radians(60.0))
                * _smootherstep(previous_distance, 50.0, 100.0)
                * _clamp((previous_distance - 300.0) / (100.0 - 300.0), 0.0, 1.0) ** 1.8
                * _smootherstep(previous_angle, math.radians(110.0), math.radians(60.0))
            )
            snap += wiggle * 1.02

        if max(previous_velocity, current_velocity) > 0.0:
            if with_slider:
                current_velocity = current_distance / adjusted_delta[index]
            velocity_max = max(previous_velocity, current_velocity)
            ratio = (
                abs(previous_velocity - current_velocity) / velocity_max
                if velocity_max > 0.0
                else 0.0
            )
            overlap = min(
                125.0 / min(adjusted_delta[index], adjusted_delta[index - 1]),
                abs(previous_velocity - current_velocity),
            )
            base = min(adjusted_delta[index], adjusted_delta[index - 1]) / max(
                adjusted_delta[index], adjusted_delta[index - 1]
            )
            snap += overlap * _smoothstep(ratio, 0.0, 1.0) * base * base * 0.9

        if with_slider and kind[index] == 1:
            slider_bonus = travel_dist[index] / max(travel_time[index], _MIN_DELTA)
            snap += (
                slider_bonus if slider_bonus < 1.0 else slider_bonus ** 0.75
            ) * 1.5

        snap *= small_bonus
        snap *= 1.0 / (
            1.0 - 0.03 ** (adjusted_delta[index] / 1000.0) ** 0.65
        )

        current_velocity = flow_velocity
        flow = current_velocity * sqrt_small_bonus
        delta_difference = (
            max(adjusted_delta[index], adjusted_delta[index - 1])
            - min(adjusted_delta[index], adjusted_delta[index - 1])
        ) / 50.0
        flow *= 1.0 + min(0.25, delta_difference ** 4)
        if has_angle[index] and has_angle[index - 1]:
            angular_velocity = (
                math.sin(abs(angle[index] - angle[index - 1]) / 2.0) * 180.0
                / (adjusted_delta[index] * 0.1)
            )
            flow *= 0.8 + math.sqrt(max(angular_velocity / 270.0, 0.0))
        overlap_weight = 1.0
        if index > 3:
            o1 = _flow_overlap(
                stacked_x[index],
                stacked_y[index],
                stacked_x[index - 1],
                stacked_y[index - 1],
                object_radius,
            )
            o2 = _flow_overlap(
                stacked_x[index],
                stacked_y[index],
                stacked_x[index - 2],
                stacked_y[index - 2],
                object_radius,
            )
            o3 = _flow_overlap(
                stacked_x[index - 1],
                stacked_y[index - 1],
                stacked_x[index - 2],
                stacked_y[index - 2],
                object_radius,
            )
            overlap_weight = 1.0 - o1 * o2 * o3
        if has_angle[index]:
            flow += current_velocity * _smoothstep(
                angle[index], math.radians(140.0), math.radians(40.0)
            ) * overlap_weight
        if max(previous_velocity, current_velocity) != 0.0:
            if with_slider:
                current_velocity = current_distance / adjusted_delta[index]
            velocity_max = max(previous_velocity, current_velocity)
            ratio = (
                abs(previous_velocity - current_velocity) / velocity_max
                if velocity_max > 0.0
                else 0.0
            )
            overlap = min(
                125.0 / min(adjusted_delta[index], adjusted_delta[index - 1]),
                abs(previous_velocity - current_velocity),
            )
            flow += overlap * _smoothstep(ratio, 0.0, 1.0) * overlap_weight * 0.52
        if with_slider and kind[index] == 1:
            flow += travel_dist[index] / max(travel_time[index], _MIN_DELTA)
        flow = flow ** 1.45 * _smootherstep(current_distance, 0.0, 50.0)

        scaled_snap = snap * 70.9
        scaled_agility = agility * 2.35
        scaled_flow = flow * 242.0
        combined = (scaled_snap ** 1.2 + scaled_agility ** 1.2) ** (1.0 / 1.2)
        ratio = scaled_flow / combined if combined > 0.0 else 0.0
        if ratio <= 0.0:
            snap_probability = 0.0
        else:
            snap_probability = ratio ** 7.27 / (1.0 + ratio ** 7.27)
        combined = (
            combined * snap_probability
            + scaled_flow * (1.0 - snap_probability)
        ) * 1.12
        return snap, agility, flow, combined


    @_compile(cache=True, fastmath=True)
    def _evaluate_strains_kernel(
            time: Any,
            kind: Any,
            delta: Any,
            adjusted_delta: Any,
            jump: Any,
            lazy_jump: Any,
            min_jump_time: Any,
            travel_dist: Any,
            travel_time: Any,
            lazy_travel_dist: Any,
            last_object_end_delta_time: Any,
            angle: Any,
            has_angle: Any,
            normalised_vector_angle: Any,
            stacked_x: Any,
            stacked_y: Any,
            object_radius: float,
            clock_rate: float,
            small_bonus: float,
            overall_difficulty: float,
            hit_window_great: float,
            raw_preempt: float,
            include_factors: bool,
    ) -> Any:
        count = time.shape[0]
        factor_count = count if include_factors else 0
        aim_values = np.zeros(count, dtype=np.float64)
        aim_no_slider_values = np.zeros(factor_count, dtype=np.float64)
        snap_values = np.zeros(factor_count, dtype=np.float64)
        agility_values = np.zeros(factor_count, dtype=np.float64)
        flow_values = np.zeros(factor_count, dtype=np.float64)
        tap_values = np.zeros(factor_count, dtype=np.float64)
        rhythm_values = np.zeros(factor_count, dtype=np.float64)
        speed_values = np.zeros(count, dtype=np.float64)
        reading_values = np.zeros(count, dtype=np.float64)

        aim_current = 0.0
        aim_no_slider_current = 0.0
        snap_current = 0.0
        agility_current = 0.0
        flow_current = 0.0

        speed_current = 0.0
        od_multiplier = 0.985 + max(overall_difficulty, 0.0) ** 2 / 4000.0
        sqrt_small_bonus = math.sqrt(small_bonus)
        small_bonus_1p5 = small_bonus ** 1.5
        island_deltas = np.empty(32, dtype=np.int64)
        island_counts = np.empty(32, dtype=np.int64)
        island_occurrences = np.empty(32, dtype=np.int64)

        for index in range(count):
            dt = adjusted_delta[index]
            aim_decay = 0.2 ** (dt / 1000.0)
            aim_gain = 1.0 - aim_decay
            speed_decay = 0.3 ** (dt / 1000.0)
            speed_gain = 1.0 - speed_decay
            agility_raw = 0.0
            if index > 0 and kind[index] != 2:
                travel_distance = (
                    lazy_travel_dist[index - 1] if index > 1 else 0.0
                )
                agility_raw = min(
                    travel_distance + lazy_jump[index], 120.0
                ) / 120.0
                agility_raw *= 1000.0 / dt
                agility_raw *= small_bonus_1p5
                agility_raw *= 1.0 / aim_gain
            snap_raw, _, flow_raw, aim_raw = _aim_value(
                index,
                kind,
                adjusted_delta,
                jump,
                lazy_jump,
                travel_dist,
                travel_time,
                lazy_travel_dist,
                angle,
                has_angle,
                normalised_vector_angle,
                stacked_x,
                stacked_y,
                object_radius,
                small_bonus,
                sqrt_small_bonus,
                agility_raw,
                True,
            )
            aim_no_slider_raw = aim_raw
            if include_factors:
                slider_sensitive = (
                    kind[index] == 1
                    or (index > 0 and kind[index - 1] == 1)
                    or (index > 1 and kind[index - 2] == 1)
                )
                if slider_sensitive:
                    snap_raw, _, flow_raw, aim_no_slider_raw = _aim_value(
                        index,
                        kind,
                        adjusted_delta,
                        jump,
                        lazy_jump,
                        travel_dist,
                        travel_time,
                        lazy_travel_dist,
                        angle,
                        has_angle,
                        normalised_vector_angle,
                        stacked_x,
                        stacked_y,
                        object_radius,
                        small_bonus,
                        sqrt_small_bonus,
                        agility_raw,
                        False,
                    )
            aim_raw *= od_multiplier
            aim_current = aim_current * aim_decay + aim_raw * aim_gain
            aim_values[index] = aim_current
            if include_factors:
                aim_no_slider_raw *= od_multiplier
                aim_no_slider_current = (
                    aim_no_slider_current * aim_decay
                    + aim_no_slider_raw * aim_gain
                )
                snap_current = snap_current * aim_decay + snap_raw * aim_gain
                agility_current = (
                    agility_current * aim_decay + agility_raw * aim_gain
                )
                flow_current = flow_current * aim_decay + flow_raw * aim_gain
                aim_no_slider_values[index] = aim_no_slider_current
                snap_values[index] = snap_current
                agility_values[index] = agility_current
                flow_values[index] = flow_current

            speed_raw = _speed_value(
                index,
                kind,
                delta,
                adjusted_delta,
                lazy_jump,
                hit_window_great,
                1.0 / speed_gain,
            )
            speed_current = (
                speed_current * speed_decay + speed_raw * speed_gain * 1.16
            )
            rhythm = _rhythm_value(
                index,
                time,
                delta,
                kind,
                min_jump_time,
                last_object_end_delta_time,
                lazy_jump,
                hit_window_great,
                clock_rate,
                island_deltas,
                island_counts,
                island_occurrences,
            )
            if include_factors:
                tap_values[index] = speed_current
                rhythm_values[index] = rhythm
            speed_values[index] = speed_current * rhythm

            reading_raw = _reading_value(
                index,
                time,
                kind,
                adjusted_delta,
                lazy_jump,
                angle,
                has_angle,
                clock_rate,
                raw_preempt,
            )
            reading_raw *= (
                0.825 + max(overall_difficulty, 0.0) ** 2.2 / 1125.0
            )
            reading_decay = 0.8 ** (delta[index] / 1000.0)
            if index > 0:
                reading_values[index] = (
                    reading_values[index - 1] * reading_decay
                    + reading_raw * (1.0 - reading_decay) * 2.5
                )

        return (
            aim_values,
            aim_no_slider_values,
            snap_values,
            agility_values,
            flow_values,
            tap_values,
            speed_values,
            rhythm_values,
            reading_values,
        )

    @_compile(cache=True, fastmath=True)
    def _aggregate_strains_kernel(
            time: Any,
            clock_rate: float,
            aim_values: Any,
            aim_no_slider_values: Any,
            snap_values: Any,
            agility_values: Any,
            flow_values: Any,
            tap_values: Any,
            speed_values: Any,
            reading_values: Any,
            include_factors: bool,
    ) -> Any:
        aim_difficulty = _variable_peak_value(
            aim_values[1:], time[1:], clock_rate
        )
        aim_no_slider_difficulty = (
            _variable_peak_value(aim_no_slider_values[1:], time[1:], clock_rate)
            if include_factors else 0.0
        )
        snap_difficulty = _peak_value(snap_values, time) if include_factors else 0.0
        agility_difficulty = (
            _peak_value(agility_values, time) if include_factors else 0.0
        )
        flow_difficulty = _peak_value(flow_values, time) if include_factors else 0.0
        tap_difficulty = _harmonic(tap_values, 20.0) if include_factors else 0.0
        speed_difficulty = _harmonic(speed_values, 20.0)
        rhythm_gain = (
            speed_difficulty / tap_difficulty
            if tap_difficulty > 0.0
            else 1.0
        )
        reading_difficulty = _reading_difficulty(
            reading_values, time, clock_rate
        )
        return (
            aim_difficulty,
            aim_no_slider_difficulty,
            speed_difficulty,
            snap_difficulty,
            agility_difficulty,
            flow_difficulty,
            tap_difficulty,
            rhythm_gain,
            reading_difficulty,
        )

    @_compile(cache=True, fastmath=True)
    def _calculate_kernel(
            time: Any,
            kind: Any,
            delta: Any,
            adjusted_delta: Any,
            jump: Any,
            lazy_jump: Any,
            min_jump_time: Any,
            travel_dist: Any,
            travel_time: Any,
            lazy_travel_dist: Any,
            last_object_end_delta_time: Any,
            angle: Any,
            has_angle: Any,
            normalised_vector_angle: Any,
            stacked_x: Any,
            stacked_y: Any,
            object_radius: float,
            clock_rate: float,
            small_bonus: float,
            overall_difficulty: float,
            hit_window_great: float,
            raw_preempt: float,
            include_factors: bool,
    ) -> Any:
        (
            aim_values,
            aim_no_slider_values,
            snap_values,
            agility_values,
            flow_values,
            tap_values,
            speed_values,
            _,
            reading_values,
        ) = _evaluate_strains_kernel(
            time,
            kind,
            delta,
            adjusted_delta,
            jump,
            lazy_jump,
            min_jump_time,
            travel_dist,
            travel_time,
            lazy_travel_dist,
            last_object_end_delta_time,
            angle,
            has_angle,
            normalised_vector_angle,
            stacked_x,
            stacked_y,
            object_radius,
            clock_rate,
            small_bonus,
            overall_difficulty,
            hit_window_great,
            raw_preempt,
            include_factors,
        )
        return _aggregate_strains_kernel(
            time,
            clock_rate,
            aim_values,
            aim_no_slider_values,
            snap_values,
            agility_values,
            flow_values,
            tap_values,
            speed_values,
            reading_values,
            include_factors,
        )

def _calculate_from_packed(
        packed: PackedOsuMap,
        *,
        adjusted: AdjustedBeatmapAttributes,
        stack_leniency: float,
        cs: float,
        include_factors: bool = False,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    _require_numpy()
    scale = (1.0 - 0.7 * (cs - 5.0) / 5.0) / 2.0 * 1.00041
    radius = 64.0 * scale
    great_half = float(adjusted.hit_windows.od_great or 20.0)
    hit_window_great = 2.0 * great_half
    preprocessed = _preprocess(
        packed.time,
        packed.end_time,
        packed.x,
        packed.y,
        packed.lazy_end_x,
        packed.lazy_end_y,
        packed.last_nested_x,
        packed.last_nested_y,
        packed.kind,
        packed.repeats,
        packed.slider_dist,
        packed.slider_duration,
        packed.stack_height,
        adjusted.clock_rate,
        radius,
        scale,
    )
    result = _calculate_kernel(
        packed.time,
        packed.kind,
        preprocessed[0],
        preprocessed[1],
        preprocessed[2],
        preprocessed[3],
        preprocessed[4],
        preprocessed[5],
        preprocessed[6],
        preprocessed[7],
        preprocessed[8],
        preprocessed[9],
        preprocessed[10],
        preprocessed[11],
        preprocessed[12],
        preprocessed[13],
        radius,
        adjusted.clock_rate,
        preprocessed[14],
        (79.5 - hit_window_great / 2.0) / 6.0,
        hit_window_great,
        float(int((adjusted.hit_windows.ar or 0.0) * adjusted.clock_rate)),
        include_factors,
    )
    return (
        float(result[0]),
        float(result[1]),
        float(result[2]),
        float(result[3]),
        float(result[4]),
        float(result[5]),
        float(result[6]),
        float(result[7]),
        float(result[8]),
    )


def _factors_from_result(
        result: tuple[float, float, float, float, float, float, float, float, float],
        packed: PackedOsuMap,
) -> StructuralFactors:
    aim_rating = 0.02275 * max(result[0], 0.0) ** 0.63
    base_aim_rating = 0.02275 * max(result[1], 0.0) ** 0.63
    speed_rating = math.sqrt(max(result[2], 0.0)) * 0.0675
    performance = (
        (4.0 * aim_rating ** 3) ** 1.1
        + (4.0 * speed_rating ** 3) ** 1.1
    ) ** (1.0 / 1.1)
    return StructuralFactors(
        stars=(performance * 1.12) ** (1.0 / 3.0),
        aim=aim_rating,
        speed=speed_rating,
        slider=max(aim_rating - base_aim_rating, 0.0),
        snap=result[3],
        agility=result[4],
        flow=result[5],
        tap=result[6],
        rhythm=result[7],
        object_count=int(packed.time.shape[0]),
        objects_pruned=packed.truncated,
    )


def _factors_from_packed(packed: PackedOsuMap, adjusted: AdjustedBeatmapAttributes) -> StructuralFactors:
    result = _calculate_from_packed(
        packed,
        adjusted=adjusted,
        stack_leniency=0.7,
        cs=adjusted.cs,
        include_factors=True,
    )
    return _factors_from_result(result, packed)


def _object_strains_from_packed(
        packed: PackedOsuMap,
        adjusted: AdjustedBeatmapAttributes,
) -> ObjectStrains:
    _require_numpy()
    scale = (1.0 - 0.7 * (adjusted.cs - 5.0) / 5.0) / 2.0 * 1.00041
    radius = 64.0 * scale
    great_half = float(adjusted.hit_windows.od_great or 20.0)
    hit_window_great = 2.0 * great_half
    preprocessed = _preprocess(
        packed.time,
        packed.end_time,
        packed.x,
        packed.y,
        packed.lazy_end_x,
        packed.lazy_end_y,
        packed.last_nested_x,
        packed.last_nested_y,
        packed.kind,
        packed.repeats,
        packed.slider_dist,
        packed.slider_duration,
        packed.stack_height,
        adjusted.clock_rate,
        radius,
        scale,
    )
    (
        aim_values,
        aim_no_slider_values,
        snap_values,
        agility_values,
        flow_values,
        tap_values,
        speed_values,
        rhythm_values,
        reading_values,
    ) = _evaluate_strains_kernel(
        packed.time,
        packed.kind,
        preprocessed[0],
        preprocessed[1],
        preprocessed[2],
        preprocessed[3],
        preprocessed[4],
        preprocessed[5],
        preprocessed[6],
        preprocessed[7],
        preprocessed[8],
        preprocessed[9],
        preprocessed[10],
        preprocessed[11],
        preprocessed[12],
        preprocessed[13],
        radius,
        adjusted.clock_rate,
        preprocessed[14],
        (79.5 - hit_window_great / 2.0) / 6.0,
        hit_window_great,
        float(int((adjusted.hit_windows.ar or 0.0) * adjusted.clock_rate)),
        True,
    )
    agg = _aggregate_strains_kernel(
        packed.time,
        adjusted.clock_rate,
        aim_values,
        aim_no_slider_values,
        snap_values,
        agility_values,
        flow_values,
        tap_values,
        speed_values,
        reading_values,
        True,
    )
    result = tuple(float(v) for v in agg)
    factors = _factors_from_result(result, packed)  # type: ignore[arg-type]
    return ObjectStrains(
        time=packed.time,
        x=packed.x,
        y=packed.y,
        aim=aim_values,
        aim_no_slider=aim_no_slider_values,
        snap=snap_values,
        agility=agility_values,
        flow=flow_values,
        tap=tap_values,
        speed=speed_values,
        rhythm=rhythm_values,
        reading=reading_values,
        factors=factors,
    )


def _stars_from_packed(
        packed: PackedOsuMap,
        adjusted: AdjustedBeatmapAttributes,
) -> float:
    result = _calculate_from_packed(
        packed,
        adjusted=adjusted,
        stack_leniency=0.7,
        cs=adjusted.cs,
    )
    aim = 0.02275 * max(result[0], 0.0) ** 0.63
    speed = math.sqrt(max(result[2], 0.0)) * 0.0675
    reading = math.sqrt(max(result[8], 0.0)) * 0.0675
    performance = (
        (4.0 * aim ** 3) ** 1.1
        + (4.0 * speed ** 3) ** 1.1
        + (4.0 * reading ** 3) ** 1.1
    ) ** (1.0 / 1.1)
    return (performance * 1.12) ** (1.0 / 3.0)


def _attributes_from_packed(
        packed: PackedOsuMap,
        *,
        adjusted: AdjustedBeatmapAttributes,
        stack_leniency: float,
) -> OsuDifficultyAttributes:
    result = (
        _calculate_from_packed(
            packed,
            adjusted=adjusted,
            stack_leniency=stack_leniency,
            cs=adjusted.cs,
            include_factors=True,
        )
    )
    aim_difficulty = result[0]
    aim_no_slider = result[1]
    speed_difficulty = result[2]
    reading_difficulty = result[8]

    aim_rating = 0.02275 * max(aim_difficulty, 0.0) ** 0.63
    speed_rating = math.sqrt(max(speed_difficulty, 0.0)) * 0.0675
    reading_rating = math.sqrt(max(reading_difficulty, 0.0)) * 0.0675
    slider_factor = (
        max(aim_no_slider, 0.0) ** 0.63 / max(aim_difficulty, 1e-12) ** 0.63
        if aim_difficulty > 0.0
        else 1.0
    )
    base_aim = 4.0 * aim_rating ** 3
    base_speed = 4.0 * speed_rating ** 3
    base_reading = 4.0 * reading_rating ** 3
    performance = (
        base_aim ** 1.1 + base_speed ** 1.1 + base_reading ** 1.1
    ) ** (1.0 / 1.1)
    stars = (performance * 1.12) ** (1.0 / 3.0)

    attrs = OsuDifficultyAttributes(
        aim=aim_rating,
        speed=speed_rating,
        reading=reading_rating,
        slider_factor=slider_factor,
        ar=adjusted.ar,
        hp=float(adjusted.hp),
        great_hit_window=float(adjusted.hit_windows.od_great or 0.0),
        ok_hit_window=float(adjusted.hit_windows.od_ok or 0.0),
        meh_hit_window=float(adjusted.hit_windows.od_meh or 0.0),
        n_circles=packed.n_circles,
        n_sliders=packed.n_sliders,
        n_spinners=packed.n_spinners,
        n_large_ticks=packed.n_large_ticks,
        stars=stars,
        max_combo=packed.max_combo,
        objects_pruned=packed.truncated,
        od=adjusted.od,
        aim_difficult_slider_count=0.0,
        speed_note_count=0.0,
        aim_difficult_strain_count=0.0,
        speed_difficult_strain_count=0.0,
        reading_difficult_note_count=0.0,
    )
    attrs.aim_top_weighted_slider_factor = slider_factor
    attrs.speed_top_weighted_slider_factor = 0.0
    return attrs


def _calculate_native(
        pm: PerformanceBeatmap,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None,
        cs_override: float | tuple[float, bool] | None,
        hp_override: float | tuple[float, bool] | None,
        od_override: float | tuple[float, bool] | None,
        max_objects: int | None,
) -> Any:
    from copy import copy

    from ...api import _import_difficulty

    if max_objects is not None:
        if max_objects < 1:
            raise ValueError("max_objects must be positive")
        if len(pm.hit_objects) > max_objects:
            pm = copy(pm)
            pm.hit_objects = pm.hit_objects[:max_objects]
            pm.effect_points = pm.effect_points.copy()
    if pm.mode == GameMode.MANIA and njit is not None:
        from .fast_mania import calculate_mania

        return calculate_mania(
            pm, mods, ar_override=ar_override, cs_override=cs_override,
            hp_override=hp_override, od_override=od_override,
        )
    if pm.mode == GameMode.CATCH and njit is not None:
        from .fast_catch import calculate_catch

        return calculate_catch(
            pm, mods, ar_override=ar_override, cs_override=cs_override,
            hp_override=hp_override, od_override=od_override,
        )
    if pm.mode == GameMode.TAIKO and njit is not None:
        from .fast_taiko import calculate_taiko

        return calculate_taiko(
            pm, mods, ar_override=ar_override, cs_override=cs_override,
            hp_override=hp_override, od_override=od_override,
        )
    return _import_difficulty(pm.mode)(
        pm,
        mods,
        ar_override=ar_override,
        cs_override=cs_override,
        hp_override=hp_override,
        od_override=od_override,
    )


def _calculate_native_bytes(
        data: bytes,
        mode: GameMode,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None,
        cs_override: float | tuple[float, bool] | None,
        hp_override: float | tuple[float, bool] | None,
        od_override: float | tuple[float, bool] | None,
        max_objects: int | None,
) -> Any:
    from .fast_native import prepare_native_bytes

    if mode == GameMode.TAIKO and njit is not None:
        from .fast_taiko import calculate_taiko, calculate_taiko_bytes

        result = calculate_taiko_bytes(
            data, mods, ar_override=ar_override, cs_override=cs_override,
            hp_override=hp_override, od_override=od_override,
            max_objects=max_objects,
        )
        if result is not None:
            return result
        objects: list[Any] = []
        pm = prepare_native_bytes(data, max_objects, mode, taiko_objects=objects)
        return calculate_taiko(
            pm, mods, ar_override=ar_override, cs_override=cs_override,
            hp_override=hp_override, od_override=od_override, objects=objects,
        )
    if mode == GameMode.CATCH and njit is not None:
        from .fast_catch import calculate_catch_bytes

        result = calculate_catch_bytes(
            data, mods, ar_override=ar_override, cs_override=cs_override,
            hp_override=hp_override, od_override=od_override,
            max_objects=max_objects,
        )
        if result is not None:
            return result
    if mode == GameMode.MANIA and njit is not None:
        from .fast_mania import calculate_mania_bytes

        result = calculate_mania_bytes(
            data, mods, ar_override=ar_override, cs_override=cs_override,
            hp_override=hp_override, od_override=od_override,
            max_objects=max_objects,
        )
        if result is not None:
            return result
    return _calculate_native(
        prepare_native_bytes(data, max_objects, mode), mods,
        ar_override=ar_override, cs_override=cs_override,
        hp_override=hp_override, od_override=od_override,
        max_objects=None,
    )


def calculate_fast(
        pm: PerformanceBeatmap,
        mods: PerformanceMods,
        *,
        lazer: bool = True,
        ar_override: float | tuple[float, bool] | None = None,
        cs_override: float | tuple[float, bool] | None = None,
        hp_override: float | tuple[float, bool] | None = None,
        od_override: float | tuple[float, bool] | None = None,
        max_objects: int | None = MAX_OBJECTS,
        **_: Any,
) -> Any:
    """Calculate packed osu!standard difficulty or native-mode difficulty."""
    if pm.mode != GameMode.OSU:
        return _calculate_native(
            pm, mods, ar_override=ar_override, cs_override=cs_override,
            hp_override=hp_override, od_override=od_override,
            max_objects=max_objects,
        )
    if getattr(mods, "reflection", Reflection.NONE) != Reflection.NONE:
        raise NotImplementedError("the fast calculator does not support reflection")

    adjusted = AdjustedBeatmapAttributes.create(
        base_cs=pm.base_cs,
        base_ar=pm.base_ar,
        base_od=pm.base_od,
        base_hp=pm.base_hp,
        mode=GameMode.OSU,
        mods=mods,
        ar_override=as_override(ar_override),
        cs_override=as_override(cs_override),
        hp_override=as_override(hp_override),
        od_override=as_override(od_override),
    )
    packed = _pack_map(
        pm,
        max_objects=max_objects,
        radius=64.0 * (1.0 - 0.7 * (adjusted.cs - 5.0) / 5.0) / 2.0 * 1.00041,
        stack_threshold=float(int((adjusted.hit_windows.ar or 0.0) * adjusted.clock_rate))
        * float(getattr(pm, "stack_leniency", 0.7)),
    )
    return _attributes_from_packed(
        packed,
        adjusted=adjusted,
        stack_leniency=float(getattr(pm, "stack_leniency", 0.7)),
    )


def calculate_fast_factors(
        pm: PerformanceBeatmap,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None = None,
        cs_override: float | tuple[float, bool] | None = None,
        hp_override: float | tuple[float, bool] | None = None,
        od_override: float | tuple[float, bool] | None = None,
        max_objects: int | None = MAX_OBJECTS,
        **_: Any,
) -> Any:
    """Return structural factors for standard or native difficulty attributes otherwise."""
    if pm.mode != GameMode.OSU:
        return _calculate_native(
            pm, mods, ar_override=ar_override, cs_override=cs_override,
            hp_override=hp_override, od_override=od_override,
            max_objects=max_objects,
        )
    if getattr(mods, "reflection", Reflection.NONE) != Reflection.NONE:
        raise NotImplementedError("the fast calculator does not support reflection")

    adjusted = AdjustedBeatmapAttributes.create(
        base_cs=pm.base_cs,
        base_ar=pm.base_ar,
        base_od=pm.base_od,
        base_hp=pm.base_hp,
        mode=GameMode.OSU,
        mods=mods,
        ar_override=as_override(ar_override),
        cs_override=as_override(cs_override),
        hp_override=as_override(hp_override),
        od_override=as_override(od_override),
    )
    packed = _pack_map(
        pm,
        max_objects=max_objects,
        radius=64.0 * (1.0 - 0.7 * (adjusted.cs - 5.0) / 5.0) / 2.0 * 1.00041,
        stack_threshold=float(int((adjusted.hit_windows.ar or 0.0) * adjusted.clock_rate))
        * float(getattr(pm, "stack_leniency", 0.7)),
    )
    return _factors_from_packed(packed, adjusted)


def calculate_fast_bytes(
        data: bytes,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None = None,
        cs_override: float | tuple[float, bool] | None = None,
        hp_override: float | tuple[float, bool] | None = None,
        od_override: float | tuple[float, bool] | None = None,
        max_objects: int | None = MAX_OBJECTS,
        **_: Any,
) -> Any:
    """Parse only calculation-relevant sections and calculate packed difficulty."""
    from .fast_native import native_mode

    mode = native_mode(data)
    if mode != GameMode.OSU:
        return _calculate_native_bytes(
            data, mode, mods,
            ar_override=ar_override, cs_override=cs_override,
            hp_override=hp_override, od_override=od_override,
            max_objects=max_objects,
        )
    beatmap = _parse_fast_bytes(data, max_objects, cs_override, ar_override)
    if beatmap.mode != int(GameMode.OSU):
        raise NotImplementedError("the fast calculator only supports osu!standard")
    if getattr(mods, "reflection", Reflection.NONE) != Reflection.NONE:
        raise NotImplementedError("the fast calculator does not support reflection")

    adjusted = AdjustedBeatmapAttributes.create(
        base_cs=beatmap.base_cs,
        base_ar=beatmap.base_ar,
        base_od=beatmap.base_od,
        base_hp=beatmap.base_hp,
        mode=GameMode.OSU,
        mods=mods,
        ar_override=as_override(ar_override),
        cs_override=as_override(cs_override),
        hp_override=as_override(hp_override),
        od_override=as_override(od_override),
    )
    return _attributes_from_packed(
        beatmap.packed,
        adjusted=adjusted,
        stack_leniency=0.7,
    )


def calculate_fast_factors_bytes(
        data: bytes,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None = None,
        cs_override: float | tuple[float, bool] | None = None,
        hp_override: float | tuple[float, bool] | None = None,
        od_override: float | tuple[float, bool] | None = None,
        max_objects: int | None = MAX_OBJECTS,
        **_: Any,
) -> Any:
    """Return structural factors for standard or native difficulty attributes otherwise."""
    from .fast_native import native_mode

    mode = native_mode(data)
    if mode != GameMode.OSU:
        return _calculate_native_bytes(
            data, mode, mods,
            ar_override=ar_override, cs_override=cs_override,
            hp_override=hp_override, od_override=od_override,
            max_objects=max_objects,
        )
    beatmap = _parse_fast_bytes(data, max_objects, cs_override, ar_override)
    if beatmap.mode != int(GameMode.OSU):
        raise NotImplementedError("the fast calculator only supports osu!standard")
    if getattr(mods, "reflection", Reflection.NONE) != Reflection.NONE:
        raise NotImplementedError("the fast calculator does not support reflection")

    adjusted = AdjustedBeatmapAttributes.create(
        base_cs=beatmap.base_cs,
        base_ar=beatmap.base_ar,
        base_od=beatmap.base_od,
        base_hp=beatmap.base_hp,
        mode=GameMode.OSU,
        mods=mods,
        ar_override=as_override(ar_override),
        cs_override=as_override(cs_override),
        hp_override=as_override(hp_override),
        od_override=as_override(od_override),
    )
    return _factors_from_packed(beatmap.packed, adjusted)


def _calculate_native_object_strains(
        pm: PerformanceBeatmap,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None,
        cs_override: float | tuple[float, bool] | None,
        hp_override: float | tuple[float, bool] | None,
        od_override: float | tuple[float, bool] | None,
        taiko_objects: list[Any] | None = None,
) -> Any:
    if pm.mode == GameMode.TAIKO:
        from .fast_taiko import calculate_taiko_object_strains

        return calculate_taiko_object_strains(
            pm, mods,
            ar_override=ar_override, cs_override=cs_override,
            hp_override=hp_override, od_override=od_override,
            objects=taiko_objects,
        )
    if pm.mode == GameMode.CATCH:
        from .fast_catch import calculate_catch_object_strains

        return calculate_catch_object_strains(
            pm, mods,
            ar_override=ar_override, cs_override=cs_override,
            hp_override=hp_override, od_override=od_override,
        )
    if pm.mode == GameMode.MANIA:
        from .fast_mania import calculate_mania_object_strains

        return calculate_mania_object_strains(
            pm, mods,
            ar_override=ar_override, cs_override=cs_override,
            hp_override=hp_override, od_override=od_override,
        )
    raise NotImplementedError(f"unsupported mode: {pm.mode}")


def _calculate_native_object_strains_bytes(
        data: bytes,
        mode: GameMode,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None,
        cs_override: float | tuple[float, bool] | None,
        hp_override: float | tuple[float, bool] | None,
        od_override: float | tuple[float, bool] | None,
        max_objects: int | None,
) -> Any:
    if mode == GameMode.MANIA:
        from .fast_mania import calculate_mania_object_strains_bytes

        result = calculate_mania_object_strains_bytes(
            data, mods,
            ar_override=ar_override, cs_override=cs_override,
            hp_override=hp_override, od_override=od_override,
            max_objects=max_objects,
        )
        if result is not None:
            return result
    elif mode == GameMode.TAIKO:
        from .fast_taiko import calculate_taiko_object_strains_bytes

        result = calculate_taiko_object_strains_bytes(
            data, mods,
            ar_override=ar_override, cs_override=cs_override,
            hp_override=hp_override, od_override=od_override,
            max_objects=max_objects,
        )
        if result is not None:
            return result
    elif mode == GameMode.CATCH:
        from .fast_catch import calculate_catch_object_strains_bytes

        result = calculate_catch_object_strains_bytes(
            data, mods,
            ar_override=ar_override, cs_override=cs_override,
            hp_override=hp_override, od_override=od_override,
            max_objects=max_objects,
        )
        if result is not None:
            return result
    from .fast_native import prepare_native_bytes

    taiko_objects: list[Any] | None = [] if mode == GameMode.TAIKO else None
    pm = prepare_native_bytes(data, max_objects, mode=mode, taiko_objects=taiko_objects)
    return _calculate_native_object_strains(
        pm, mods,
        ar_override=ar_override, cs_override=cs_override,
        hp_override=hp_override, od_override=od_override,
        taiko_objects=taiko_objects,
    )


def calculate_fast_object_strains(
        pm: PerformanceBeatmap,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None = None,
        cs_override: float | tuple[float, bool] | None = None,
        hp_override: float | tuple[float, bool] | None = None,
        od_override: float | tuple[float, bool] | None = None,
        max_objects: int | None = MAX_OBJECTS,
        **_: Any,
) -> Any:
    """Return per-object structural strain curves for osu!, taiko, catch, or mania."""
    if pm.mode != GameMode.OSU:
        return _calculate_native_object_strains(
            pm, mods,
            ar_override=ar_override, cs_override=cs_override,
            hp_override=hp_override, od_override=od_override,
        )
    if getattr(mods, "reflection", Reflection.NONE) != Reflection.NONE:
        raise NotImplementedError("the fast calculator does not support reflection")

    adjusted = AdjustedBeatmapAttributes.create(
        base_cs=pm.base_cs,
        base_ar=pm.base_ar,
        base_od=pm.base_od,
        base_hp=pm.base_hp,
        mode=GameMode.OSU,
        mods=mods,
        ar_override=as_override(ar_override),
        cs_override=as_override(cs_override),
        hp_override=as_override(hp_override),
        od_override=as_override(od_override),
    )
    packed = _pack_map(
        pm,
        max_objects=max_objects,
        radius=64.0 * (1.0 - 0.7 * (adjusted.cs - 5.0) / 5.0) / 2.0 * 1.00041,
        stack_threshold=float(int((adjusted.hit_windows.ar or 0.0) * adjusted.clock_rate))
        * float(getattr(pm, "stack_leniency", 0.7)),
    )
    return _object_strains_from_packed(packed, adjusted)


def calculate_fast_object_strains_bytes(
        data: bytes,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None = None,
        cs_override: float | tuple[float, bool] | None = None,
        hp_override: float | tuple[float, bool] | None = None,
        od_override: float | tuple[float, bool] | None = None,
        max_objects: int | None = MAX_OBJECTS,
        **_: Any,
) -> Any:
    """Parse a native beatmap and return per-object structural strain curves."""
    from .fast_native import native_mode

    mode = native_mode(data)
    if mode != GameMode.OSU:
        return _calculate_native_object_strains_bytes(
            data, mode, mods,
            ar_override=ar_override, cs_override=cs_override,
            hp_override=hp_override, od_override=od_override,
            max_objects=max_objects,
        )
    beatmap = _parse_fast_bytes(data, max_objects, cs_override, ar_override)
    if beatmap.mode != int(GameMode.OSU):
        raise NotImplementedError("the fast calculator only supports osu!standard")
    if getattr(mods, "reflection", Reflection.NONE) != Reflection.NONE:
        raise NotImplementedError("the fast calculator does not support reflection")

    adjusted = AdjustedBeatmapAttributes.create(
        base_cs=beatmap.base_cs,
        base_ar=beatmap.base_ar,
        base_od=beatmap.base_od,
        base_hp=beatmap.base_hp,
        mode=GameMode.OSU,
        mods=mods,
        ar_override=as_override(ar_override),
        cs_override=as_override(cs_override),
        hp_override=as_override(hp_override),
        od_override=as_override(od_override),
    )
    return _object_strains_from_packed(beatmap.packed, adjusted)


def calculate_fast_stars_bytes(
        data: bytes,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None = None,
        cs_override: float | tuple[float, bool] | None = None,
        hp_override: float | tuple[float, bool] | None = None,
        od_override: float | tuple[float, bool] | None = None,
        max_objects: int | None = MAX_OBJECTS,
) -> float:
    """Parse a native osu! beatmap and return only its star rating."""
    from .fast_native import native_mode

    mode = native_mode(data)
    if mode != GameMode.OSU:
        return float(_calculate_native_bytes(
            data, mode, mods,
            ar_override=ar_override, cs_override=cs_override,
            hp_override=hp_override, od_override=od_override,
            max_objects=max_objects,
        ).stars)
    beatmap = _parse_fast_bytes(data, max_objects, cs_override, ar_override)
    if beatmap.mode != int(GameMode.OSU):
        raise NotImplementedError("the fast calculator only supports osu!standard")
    if getattr(mods, "reflection", Reflection.NONE) != Reflection.NONE:
        raise NotImplementedError("the fast calculator does not support reflection")

    adjusted = AdjustedBeatmapAttributes.create(
        base_cs=beatmap.base_cs,
        base_ar=beatmap.base_ar,
        base_od=beatmap.base_od,
        base_hp=beatmap.base_hp,
        mode=GameMode.OSU,
        mods=mods,
        ar_override=as_override(ar_override),
        cs_override=as_override(cs_override),
        hp_override=as_override(hp_override),
        od_override=as_override(od_override),
    )
    return _stars_from_packed(beatmap.packed, adjusted)


class FastDifficulty:
    """Fixed-settings difficulty builder for native osu!, taiko, catch and mania."""

    __slots__ = ("_mods", "_ar", "_cs", "_hp", "_od", "_max_objects")

    def __init__(self, max_objects: int | None = MAX_OBJECTS) -> None:
        self._mods: PerformanceMods | None = None
        self._ar: tuple[float, bool] | None = None
        self._cs: tuple[float, bool] | None = None
        self._hp: tuple[float, bool] | None = None
        self._od: tuple[float, bool] | None = None
        self._max_objects = max_objects

    def mods(self, mods: Any) -> FastDifficulty:
        self._mods = (
            mods if isinstance(mods, PerformanceMods) else PerformanceMods.from_mods(mods)
        )
        return self

    def ar(self, value: float, fixed: bool = False) -> FastDifficulty:
        self._ar = (float(value), bool(fixed))
        return self

    def cs(self, value: float, fixed: bool = False) -> FastDifficulty:
        self._cs = (float(value), bool(fixed))
        return self

    def hp(self, value: float, fixed: bool = False) -> FastDifficulty:
        self._hp = (float(value), bool(fixed))
        return self

    def od(self, value: float, fixed: bool = False) -> FastDifficulty:
        self._od = (float(value), bool(fixed))
        return self

    def calculate(self, beatmap: PerformanceBeatmap) -> Any:
        mods = self._mods or PerformanceMods.from_mods(0)
        pm = getattr(beatmap, "inner", beatmap)
        return calculate_fast(
            pm,
            mods,
            ar_override=self._ar,
            cs_override=self._cs,
            hp_override=self._hp,
            od_override=self._od,
            max_objects=self._max_objects,
        )

    def calculate_bytes(self, data: bytes) -> Any:
        mods = self._mods or PerformanceMods.from_mods(0)
        return calculate_fast_bytes(
            data,
            mods,
            ar_override=self._ar,
            cs_override=self._cs,
            hp_override=self._hp,
            od_override=self._od,
            max_objects=self._max_objects,
        )

    def calculate_factors(self, beatmap: PerformanceBeatmap) -> Any:
        mods = self._mods or PerformanceMods.from_mods(0)
        pm = getattr(beatmap, "inner", beatmap)
        return calculate_fast_factors(
            pm,
            mods,
            ar_override=self._ar,
            cs_override=self._cs,
            hp_override=self._hp,
            od_override=self._od,
            max_objects=self._max_objects,
        )

    def calculate_factors_bytes(self, data: bytes) -> Any:
        mods = self._mods or PerformanceMods.from_mods(0)
        return calculate_fast_factors_bytes(
            data,
            mods,
            ar_override=self._ar,
            cs_override=self._cs,
            hp_override=self._hp,
            od_override=self._od,
            max_objects=self._max_objects,
        )

    def calculate_object_strains(self, beatmap: PerformanceBeatmap) -> Any:
        mods = self._mods or PerformanceMods.from_mods(0)
        pm = getattr(beatmap, "inner", beatmap)
        return calculate_fast_object_strains(
            pm,
            mods,
            ar_override=self._ar,
            cs_override=self._cs,
            hp_override=self._hp,
            od_override=self._od,
            max_objects=self._max_objects,
        )

    def calculate_object_strains_bytes(self, data: bytes) -> Any:
        mods = self._mods or PerformanceMods.from_mods(0)
        return calculate_fast_object_strains_bytes(
            data,
            mods,
            ar_override=self._ar,
            cs_override=self._cs,
            hp_override=self._hp,
            od_override=self._od,
            max_objects=self._max_objects,
        )

    def calculate_stars_bytes(self, data: bytes) -> float:
        mods = self._mods or PerformanceMods.from_mods(0)
        return calculate_fast_stars_bytes(
            data,
            mods,
            ar_override=self._ar,
            cs_override=self._cs,
            hp_override=self._hp,
            od_override=self._od,
            max_objects=self._max_objects,
        )


StructuralCalculator = FastDifficulty
