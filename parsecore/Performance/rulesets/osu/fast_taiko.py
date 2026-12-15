"""Packed taiko skill accumulation over preprocessed difficulty objects."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from ...data.attributes import AdjustedBeatmapAttributes, as_override
from ...data.beatmap import PerformanceBeatmap
from ...data.mode import GameMode
from ...data.mods import PerformanceMods
from ..taiko.convert import convert_to_taiko_objects
from ..taiko.difficulty import TaikoDifficultyAttributes
from ..taiko.hit_objects import TaikoObject
from .fast import njit, np
from .fast_scan import (
    SECTION_DIFFICULTY,
    decimal_table,
    scan_lines,
    scan_taiko,
    section_names,
)
from .fast_taiko_kernels import POW_EXPONENTS, taiko_evaluate, taiko_prepare

_SECTION_NAMES = section_names() if np is not None else None

if njit is not None:

    @njit(cache=True)
    def _taiko_strains(
            start: Any, delta: Any, bpm: Any, hit: Any, mono: Any,
            stamina: Any, rhythm: Any, color: Any, is_convert: bool,
    ) -> tuple[Any, Any]:
        n = len(start)
        values = np.zeros((n, 5), dtype=np.float64)
        peaks = [np.zeros(5, dtype=np.float64)]
        section_peak = np.zeros(5, dtype=np.float64)
        current = np.zeros(5, dtype=np.float64)
        reading_strain = 0.0
        section_end = 0.0

        for i in range(n):
            if i == 0:
                section_end = math.ceil(start[i] / 400.0) * 400.0
            while start[i] > section_end:
                peaks.append(section_peak.copy())
                offset = section_end - (start[i - 1] if i > 0 else 0.0)
                section_peak[0] = current[0] * 0.4 ** (offset / 1000.0)
                section_peak[1] = current[1] * 0.4 ** (offset / 1000.0)
                section_peak[2] = current[2] * 0.8 ** (offset / 1000.0)
                section_peak[3] = current[3] * 0.4 ** (offset / 1000.0)
                section_peak[4] = 0.0
                section_end += 400.0

            decay = 0.4 ** (delta[i] / 1000.0)
            base = stamina[i] * 1.1
            length_bonus = 1.0 if is_convert else 1.0 + 0.5 * min(max((float(mono[i]) - 5.0) / 15.0, 0.0), 1.0)
            current[3] = current[3] * decay + base * (1.0 if is_convert else length_bonus)
            current[4] = current[4] * decay + base
            values[i, 3] = current[3]
            values[i, 4] = current[4] / (1.0 + math.exp(-(float(mono[i]) - 10.0) / 2.0))

            stamina_diff = stamina[i] - 0.5
            rhythm_factor = 1.0 / (1.0 + math.exp(50.0 * (1.0 / 15.0 - stamina_diff)))
            current[0] = current[0] * decay + rhythm[i] * rhythm_factor
            values[i, 0] = current[0]

            current[2] = current[2] * 0.8 ** (delta[i] / 1000.0) + color[i] * 0.12
            values[i, 2] = current[2]

            current[1] *= decay
            if hit[i]:
                damp = 0.5 / (1.0 + math.exp((-1.0 / 25.0) * (4.0 - float(mono[i])))) + 0.5
                reading_strain *= damp
                reading_strain *= 0.4
                effective_bpm = max(1.0, bpm[i])
                mid = 0.5 * (1.0 / (1.0 + math.exp((1.0 / 12.0) * (420.0 - effective_bpm))))
                density = (21_000.0 / effective_bpm) / max(1.0, delta[i])
                penalty = 1.0 / (1.0 + math.exp(15.0 * (0.925 - density)))
                high = (1.0 - 0.33 * penalty) * (1.0 / (
                    1.0 + math.exp(((1.0 + 0.5 * penalty) / 16.0) * ((560.0 + 8.0 * penalty) - effective_bpm))
                ))
                reading_strain += mid + high
                current[1] += reading_strain
            values[i, 1] = current[1]
            for skill in range(5):
                section_peak[skill] = max(section_peak[skill], values[i, skill])

        peaks.append(section_peak.copy())
        peak_array = np.empty((len(peaks), 5), dtype=np.float64)
        for i in range(len(peaks)):
            for skill in range(5):
                peak_array[i, skill] = peaks[i][skill]
        return values, peak_array


@dataclass(frozen=True, slots=True)
class TaikoObjectStrains:
    time: Any
    rhythm: Any
    reading: Any
    color: Any
    stamina: Any
    mono_stamina: Any
    attributes: TaikoDifficultyAttributes


def _taiko_compute(
        base: tuple[float, float, float, float],
        slider_multiplier: float,
        is_convert: bool,
        mods: PerformanceMods,
        overrides: tuple[Any, Any, Any, Any],
        raw_start: Any,
        raw_type: Any,
        tp_time: Any,
        tp_beat: Any,
        ep_time: Any,
        ep_scroll: Any,
) -> tuple[TaikoDifficultyAttributes, Any]:
    base_cs, base_ar, base_od, base_hp = base
    ar_override, cs_override, hp_override, od_override = overrides
    adjusted = AdjustedBeatmapAttributes.create(
        base_cs=base_cs, base_ar=base_ar,
        base_od=base_od, base_hp=base_hp,
        mode=GameMode.TAIKO, mods=mods,
        ar_override=as_override(ar_override),
        cs_override=as_override(cs_override),
        hp_override=as_override(hp_override),
        od_override=as_override(od_override),
    )
    velocity = slider_multiplier
    if mods.hr:
        velocity *= 1.4 * 4.0 / 3.0
    elif mods.ez:
        velocity *= 0.8
    if mods.scroll_speed is not None:
        velocity *= float(mods.scroll_speed)
    great = adjusted.hit_windows.od_great or 0.0
    start, delta, bpm, is_hit, mono, stamina, rhythm, color = taiko_prepare(
        raw_start, raw_type, adjusted.clock_rate, tp_time, 60000.0 / tp_beat,
        ep_time, ep_scroll, velocity, great,
    )
    values, peaks = _taiko_strains(start, delta, bpm, is_hit, mono, stamina, rhythm, color, is_convert)
    (
        rhythm_value, reading_value, color_value, stamina_value, mono_stamina_factor,
        mechanical_difficulty, consistency_factor, stars,
    ) = taiko_evaluate(values, peaks, is_convert, mods.rx, POW_EXPONENTS)
    attrs = TaikoDifficultyAttributes(
        stamina=stamina_value, rhythm=rhythm_value, color=color_value,
        reading=reading_value, great_hit_window=great,
        ok_hit_window=adjusted.hit_windows.od_ok or 0.0,
        mono_stamina_factor=mono_stamina_factor,
        mechanical_difficulty=mechanical_difficulty,
        consistency_factor=consistency_factor, stars=stars,
        max_combo=int(np.count_nonzero(raw_type != 2)), is_convert=is_convert,
        clock_rate=adjusted.clock_rate,
        ar=adjusted.ar, cs=adjusted.cs, hp=adjusted.hp, od=adjusted.od,
    )
    return attrs, values


def _taiko_object_strains(
        raw_start: Any, values: Any, attrs: TaikoDifficultyAttributes,
) -> TaikoObjectStrains:
    count = len(raw_start)
    padded = np.zeros((count, 5), dtype=np.float64)
    if len(values) > 0:
        padded[count - len(values):] = values
    return TaikoObjectStrains(
        time=raw_start,
        rhythm=padded[:, 0],
        reading=padded[:, 1],
        color=padded[:, 2],
        stamina=padded[:, 3],
        mono_stamina=padded[:, 4],
        attributes=attrs,
    )


def _taiko_attributes(
        base: tuple[float, float, float, float],
        slider_multiplier: float,
        is_convert: bool,
        mods: PerformanceMods,
        overrides: tuple[Any, Any, Any, Any],
        raw_start: Any,
        raw_type: Any,
        tp_time: Any,
        tp_beat: Any,
        ep_time: Any,
        ep_scroll: Any,
) -> TaikoDifficultyAttributes:
    attrs, _ = _taiko_compute(
        base, slider_multiplier, is_convert, mods, overrides,
        raw_start, raw_type, tp_time, tp_beat, ep_time, ep_scroll,
    )
    return attrs


def calculate_taiko(
        pm: PerformanceBeatmap,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None,
        cs_override: float | tuple[float, bool] | None,
        hp_override: float | tuple[float, bool] | None,
        od_override: float | tuple[float, bool] | None,
        objects: list[TaikoObject] | None = None,
) -> TaikoDifficultyAttributes:
    if objects is None:
        objects = convert_to_taiko_objects(pm, mods)
    count = len(objects)
    return _taiko_attributes(
        (pm.base_cs, pm.base_ar, pm.base_od, pm.base_hp), pm.slider_multiplier, pm.is_convert,
        mods, (ar_override, cs_override, hp_override, od_override),
        np.fromiter((obj.start_time for obj in objects), dtype=np.float64, count=count),
        np.fromiter((obj.hit_type.value for obj in objects), dtype=np.int64, count=count),
        np.array([point.time for point in pm.timing_points], dtype=np.float64),
        np.array([point.beat_len for point in pm.timing_points], dtype=np.float64),
        np.array([point.time for point in pm.effect_points], dtype=np.float64),
        np.array([getattr(point, "scroll_speed", 1.0) for point in pm.effect_points], dtype=np.float64),
    )


_DAY_MS = 24 * 60 * 60 * 1000.0


def calculate_taiko_bytes(
        data: bytes,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None,
        cs_override: float | tuple[float, bool] | None,
        hp_override: float | tuple[float, bool] | None,
        od_override: float | tuple[float, bool] | None,
        max_objects: int | None,
) -> TaikoDifficultyAttributes | None:
    """Calculate native taiko difficulty straight from bytes.

    Returns ``None`` whenever the compiled scan cannot guarantee the same result
    as ``prepare_native_bytes`` (unusual number syntax, duplicate sections or a
    map ``check_suspicion`` would reject), so the caller can take the Python path.
    """
    if max_objects is not None and max_objects < 1:
        return None
    buf = np.frombuffer(data, dtype=np.uint8)
    lines, sections, count = scan_lines(buf, *_SECTION_NAMES)
    if count < 0:
        return None
    ok, obj_time, obj_type, objects, tp_time, tp_beat, timings, ep_time, ep_scroll, effects = scan_taiko(
        buf, lines, sections, count, -1 if max_objects is None else max_objects,
        *decimal_table(data, buf, lines, sections, count),
    )
    if not ok:
        return None
    order = np.argsort(obj_time[:objects], kind="stable")
    raw_start = obj_time[order]
    if objects >= 2 and (
        objects > 30000 or raw_start[-1] - raw_start[0] > _DAY_MS
        or (objects > 400 and bool(np.any(raw_start[400:] - raw_start[:-400] < 1000.0)))
        or (objects > 1000 and bool(np.any(raw_start[1000:] - raw_start[:-1000] < 10000.0)))
    ):
        return None

    base_ar = base_cs = base_hp = base_od = 5.0
    slider_multiplier = 1.4
    has_ar = False
    try:
        for index in np.flatnonzero(sections[:count] == SECTION_DIFFICULTY):
            key, _, value = data[lines[index, 0]:lines[index, 1]].partition(b":")
            if key == b"ApproachRate":
                base_ar = float(value)
                has_ar = True
            elif key == b"CircleSize":
                base_cs = float(value)
            elif key == b"HPDrainRate":
                base_hp = float(value)
            elif key == b"OverallDifficulty":
                base_od = float(value)
                if not has_ar:
                    base_ar = base_od
            elif key == b"SliderMultiplier":
                slider_multiplier = float(value)
            elif key == b"SliderTickRate":
                float(value)
    except ValueError:
        return None

    return _taiko_attributes(
        (base_cs, base_ar, base_od, base_hp), slider_multiplier, False,
        mods, (ar_override, cs_override, hp_override, od_override),
        raw_start, obj_type[:objects][order],
        tp_time[:timings], tp_beat[:timings], ep_time[:effects], ep_scroll[:effects],
    )


def calculate_taiko_object_strains(
        pm: PerformanceBeatmap,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None,
        cs_override: float | tuple[float, bool] | None,
        hp_override: float | tuple[float, bool] | None,
        od_override: float | tuple[float, bool] | None,
        objects: list[TaikoObject] | None = None,
) -> TaikoObjectStrains:
    if objects is None:
        objects = convert_to_taiko_objects(pm, mods)
    count = len(objects)
    raw_start = np.fromiter((obj.start_time for obj in objects), dtype=np.float64, count=count)
    attrs, values = _taiko_compute(
        (pm.base_cs, pm.base_ar, pm.base_od, pm.base_hp), pm.slider_multiplier, pm.is_convert,
        mods, (ar_override, cs_override, hp_override, od_override),
        raw_start,
        np.fromiter((obj.hit_type.value for obj in objects), dtype=np.int64, count=count),
        np.array([point.time for point in pm.timing_points], dtype=np.float64),
        np.array([point.beat_len for point in pm.timing_points], dtype=np.float64),
        np.array([point.time for point in pm.effect_points], dtype=np.float64),
        np.array([getattr(point, "scroll_speed", 1.0) for point in pm.effect_points], dtype=np.float64),
    )
    return _taiko_object_strains(raw_start, values, attrs)


def calculate_taiko_object_strains_bytes(
        data: bytes,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None,
        cs_override: float | tuple[float, bool] | None,
        hp_override: float | tuple[float, bool] | None,
        od_override: float | tuple[float, bool] | None,
        max_objects: int | None,
) -> TaikoObjectStrains | None:
    if max_objects is not None and max_objects < 1:
        return None
    buf = np.frombuffer(data, dtype=np.uint8)
    lines, sections, count = scan_lines(buf, *_SECTION_NAMES)
    if count < 0:
        return None
    ok, obj_time, obj_type, objects, tp_time, tp_beat, timings, ep_time, ep_scroll, effects = scan_taiko(
        buf, lines, sections, count, -1 if max_objects is None else max_objects,
        *decimal_table(data, buf, lines, sections, count),
    )
    if not ok:
        return None
    order = np.argsort(obj_time[:objects], kind="stable")
    raw_start = obj_time[order]
    if objects >= 2 and (
        objects > 30000 or raw_start[-1] - raw_start[0] > _DAY_MS
        or (objects > 400 and bool(np.any(raw_start[400:] - raw_start[:-400] < 1000.0)))
        or (objects > 1000 and bool(np.any(raw_start[1000:] - raw_start[:-1000] < 10000.0)))
    ):
        return None

    base_ar = base_cs = base_hp = base_od = 5.0
    slider_multiplier = 1.4
    has_ar = False
    try:
        for index in np.flatnonzero(sections[:count] == SECTION_DIFFICULTY):
            key, _, value = data[lines[index, 0]:lines[index, 1]].partition(b":")
            if key == b"ApproachRate":
                base_ar = float(value)
                has_ar = True
            elif key == b"CircleSize":
                base_cs = float(value)
            elif key == b"HPDrainRate":
                base_hp = float(value)
            elif key == b"OverallDifficulty":
                base_od = float(value)
                if not has_ar:
                    base_ar = base_od
            elif key == b"SliderMultiplier":
                slider_multiplier = float(value)
            elif key == b"SliderTickRate":
                float(value)
    except ValueError:
        return None

    attrs, values = _taiko_compute(
        (base_cs, base_ar, base_od, base_hp), slider_multiplier, False,
        mods, (ar_override, cs_override, hp_override, od_override),
        raw_start, obj_type[:objects][order],
        tp_time[:timings], tp_beat[:timings], ep_time[:effects], ep_scroll[:effects],
    )
    return _taiko_object_strains(raw_start, values, attrs)
