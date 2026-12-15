"""Packed osu!catch movement and strain calculation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from parsecore.Beatmap.utils import f32

from ...data.attributes import AdjustedBeatmapAttributes, as_override
from ...data.beatmap import PerformanceBeatmap
from ...data.mode import GameMode
from ...data.mods import PerformanceMods, Reflection
from ..catch.convert import calculate_catch_width, convert_objects
from ..catch.difficulty import CatchDifficultyAttributes
from ..catch.hit_objects import CatchDifficultyObject, ObjectCountBuilder
from .fast import njit, np
from .fast_catch_kernels import catch_curve
from .fast_scan import (
    SECTION_DIFFICULTY,
    decimal_table,
    find_version,
    scan_catch,
    scan_lines,
    section_names,
)

if njit is not None:

    @njit(cache=True)
    def _f32(value: float) -> float:
        return float(np.float32(value))

    @njit(cache=True)
    def _catch_stream(
            x: float, path_x: Any, lengths: Any, start: float, span_duration: float,
            velocity: float, tick_dist: float, length: float, spans: int,
    ) -> tuple[Any, Any, Any, int]:
        limit = min(100000.0, length)
        tick_dist = max(0.0, min(tick_dist, limit))
        events = [(start, 0.0, 0)]
        for span in range(spans):
            reverse = span % 2 == 1
            span_start = start + span * span_duration
            ticks = []
            distance = tick_dist
            if distance > 0.0:
                while distance <= limit:
                    if distance >= limit - velocity * 10.0:
                        break
                    progress = distance / limit
                    time_progress = 1.0 - progress if reverse else progress
                    ticks.append((span_start + time_progress * span_duration, progress, 1))
                    distance += tick_dist
            if reverse:
                for i in range(len(ticks) - 1, -1, -1):
                    events.append(ticks[i])
            else:
                for tick in ticks:
                    events.append(tick)
            if span < spans - 1:
                events.append((span_start + span_duration, float((span + 1) % 2), 0))
        duration = spans * span_duration
        last_span_start = start + (spans - 1) * span_duration
        last_tick_time = max(start + duration / 2.0, last_span_start + span_duration - 36.0)
        last_tick_numer = last_tick_time - last_span_start
        last_progress = last_tick_numer / span_duration if span_duration != 0.0 else math.nan
        if spans % 2 == 0:
            last_progress = 1.0 - last_progress
        events.append((last_tick_time, last_progress, 2))
        events.append((start + duration, float(spans % 2), 0))

        positions = []
        times = []
        kinds = []
        tiny_total = 0
        previous = 0.0
        for idx, (time, progress, kind) in enumerate(events):
            if idx > 0:
                interval = float(int(time) - int(previous))
                if interval > 80.0:
                    spacing = interval
                    while spacing > 100.0:
                        spacing /= 2.0
                    t = spacing
                    while t < interval:
                        tiny_total += 1
                        t += spacing
            previous = time
            if kind == 2:
                continue
            d = min(max(progress, 0.0), 1.0) * length
            left, right = 0, len(lengths)
            while left < right:
                mid = (left + right) // 2
                if lengths[mid] < d:
                    left = mid + 1
                elif lengths[mid] > d:
                    right = mid
                else:
                    left = mid
                    break
            idx_path = left
            if len(path_x) == 0:
                offset = 0.0
            elif idx_path == 0:
                offset = path_x[0]
            elif idx_path >= len(path_x):
                offset = path_x[-1]
            elif abs(lengths[idx_path - 1] - lengths[idx_path]) <= 2.220446049250313e-16:
                offset = path_x[idx_path - 1]
            else:
                weight = (d - lengths[idx_path - 1]) / (lengths[idx_path] - lengths[idx_path - 1])
                offset = _f32(path_x[idx_path - 1] + _f32(_f32(path_x[idx_path] - path_x[idx_path - 1]) * _f32(weight)))
            positions.append(_f32(x + offset))
            times.append(time)
            kinds.append(kind)
        return np.array(positions), np.array(times), np.array(kinds), tiny_total

    @njit(cache=True)
    def _catch_hyper(pos: Any, time: Any, half_width: float) -> tuple[Any, Any]:
        hyper = np.zeros(len(pos), dtype=np.bool_)
        dash = np.zeros(len(pos), dtype=np.float64)
        direction = 0
        excess = half_width
        offset = _f32(_f32(1000.0 / 60.0) / 4.0)
        for i in range(len(pos) - 1):
            next_direction = 1 if pos[i + 1] > pos[i] else -1
            interval = _f32(_f32(int(time[i + 1]) - int(time[i])) - offset)
            distance = _f32(abs(_f32(pos[i + 1] - pos[i]))) - (
                excess if direction == next_direction else half_width
            )
            value = _f32(interval - distance)
            if value < 0.0:
                hyper[i] = True
                excess = half_width
            else:
                dash[i] = value
                excess = min(max(value, 0.0), half_width)
            direction = next_direction
        return hyper, dash

    @njit(cache=True)
    def _catch_movement(
            pos: Any, time: Any, hyper: Any, dash: Any, rate: float, scale: float,
    ) -> float:
        count = time.shape[0]
        if count < 2:
            return 0.0
        distance = np.zeros(count - 1, dtype=np.float64)
        exact = np.zeros(count - 1, dtype=np.float64)
        strain_time = np.zeros(count - 1, dtype=np.float64)
        player_pos = 0.0
        current_strain = 0.0
        section_peak = 0.0
        section_end = 0.0
        peaks = [0.0]

        for j in range(1, count):
            idx = j - 1
            normalized = _f32(pos[j] * scale)
            last_normalized = _f32(pos[j - 1] * scale)
            start = time[j] / rate
            delta = (time[j] - time[j - 1]) / rate
            interval = max(delta, 40.0)
            strain_time[idx] = interval
            last_player = last_normalized if j == 1 else player_pos
            player_pos = min(max(last_player, _f32(normalized - 25.0)), _f32(normalized + 25.0))
            moved = _f32(player_pos - last_player)
            exact_moved = _f32(normalized - last_player)
            distance[idx] = moved
            exact[idx] = exact_moved
            if hyper[j - 1]:
                player_pos = normalized

            if idx == 0:
                section_end = math.ceil(start / 750.0) * 750.0
            while start > section_end:
                peaks.append(section_peak)
                prev_time = time[j - 1] / rate if idx > 0 else 0.0
                section_peak = current_strain * 0.2 ** ((section_end - prev_time) / 1000.0)
                section_end += 750.0

            weighted = interval + 13.0 + 3.0 / rate
            cube = (weighted / 1000.0) ** 3
            addition = abs(moved) ** 1.3 / 510.0
            previous_interval = strain_time[idx - 1] if idx > 0 else 0.0
            previous_moved = distance[idx - 1] if idx > 0 else 0.0
            if abs(moved) > 0.1:
                if idx >= 1 and abs(previous_moved) > 0.1 and (moved > 0.0) != (previous_moved > 0.0):
                    bonus = _f32(min(abs(moved), 50.0) / 50.0)
                    anti_flow = max(_f32(min(abs(previous_moved), 70.0) / 70.0), 0.38)
                    addition += 21.0 / math.sqrt(previous_interval + 16.0) * bonus * anti_flow * max(1.0 - cube, 0.0)
                addition += 12.5 * _f32(min(abs(moved), _f32(41.0 * 2.0))) / _f32(41.0 * 6.0) / math.sqrt(weighted)

            linear = 0
            for back in range(min(idx, 10)):
                previous = idx - back - 1
                past_moved = distance[previous]
                if (moved > 0.0) != (past_moved > 0.0) or moved == 0.0 or past_moved == 0.0:
                    break
                spacing = abs(moved / interval)
                past_spacing = abs(past_moved / strain_time[previous])
                if abs(spacing / past_spacing - 1.0) > 0.05:
                    break
                linear += 1
            addition *= 0.7 ** float(linear)

            if dash[j - 1] <= 20.0:
                edge_bonus = 0.0 if hyper[j - 1] else 5.7
                addition *= 1.0 + edge_bonus * _f32(_f32(20.0 - dash[j - 1]) / 20.0) * (min(interval * rate, 265.0) / 265.0) ** 1.5

            last_exact = exact[idx - 1] if idx > 0 else 0.0
            last_last_exact = exact[idx - 2] if idx > 1 else 0.0
            last_last_interval = strain_time[idx - 2] if idx > 1 else 0.0
            if (
                    idx >= 2
                    and abs(exact_moved) <= 82.0
                    and abs(_f32(exact_moved + last_exact)) <= 1.1920928955078125e-07
                    and abs(_f32(last_exact + last_last_exact)) <= 1.1920928955078125e-07
                    and abs(interval - previous_interval) <= 2.220446049250313e-16
                    and abs(previous_interval - last_last_interval) <= 2.220446049250313e-16
            ):
                addition = 0.0

            current_strain *= 0.2 ** (delta / 1000.0)
            current_strain += addition / weighted
            section_peak = max(current_strain, section_peak)

        peaks.append(section_peak)
        ordered = np.sort(np.array(peaks))[::-1]
        difficulty = 0.0
        weight = 1.0
        for peak in ordered:
            if peak <= 0.0:
                break
            difficulty += peak * weight
            weight *= 0.94
        return math.sqrt(difficulty) * 4.59

    @njit(cache=True)
    def _catch_movement_strains(
            pos: Any, time: Any, hyper: Any, dash: Any, parents: Any, n_raw: int,
            rate: float, scale: float,
    ) -> tuple[float, Any]:
        count = time.shape[0]
        per_raw = np.zeros((n_raw, 4), dtype=np.float64)
        if count < 2:
            return 0.0, per_raw
        distance = np.zeros(count - 1, dtype=np.float64)
        exact = np.zeros(count - 1, dtype=np.float64)
        strain_time = np.zeros(count - 1, dtype=np.float64)
        player_pos = 0.0
        current_strain = 0.0
        section_peak = 0.0
        section_end = 0.0
        peaks = [0.0]

        for j in range(1, count):
            idx = j - 1
            normalized = _f32(pos[j] * scale)
            last_normalized = _f32(pos[j - 1] * scale)
            start = time[j] / rate
            delta = (time[j] - time[j - 1]) / rate
            interval = max(delta, 40.0)
            strain_time[idx] = interval
            last_player = last_normalized if j == 1 else player_pos
            player_pos = min(max(last_player, _f32(normalized - 25.0)), _f32(normalized + 25.0))
            moved = _f32(player_pos - last_player)
            exact_moved = _f32(normalized - last_player)
            distance[idx] = moved
            exact[idx] = exact_moved
            if hyper[j - 1]:
                player_pos = normalized

            if idx == 0:
                section_end = math.ceil(start / 750.0) * 750.0
            while start > section_end:
                peaks.append(section_peak)
                prev_time = time[j - 1] / rate if idx > 0 else 0.0
                section_peak = current_strain * 0.2 ** ((section_end - prev_time) / 1000.0)
                section_end += 750.0

            weighted = interval + 13.0 + 3.0 / rate
            cube = (weighted / 1000.0) ** 3
            dist_term = abs(moved) ** 1.3 / 510.0
            addition = dist_term
            anti_flow_term = 0.0
            previous_interval = strain_time[idx - 1] if idx > 0 else 0.0
            previous_moved = distance[idx - 1] if idx > 0 else 0.0
            if abs(moved) > 0.1:
                if idx >= 1 and abs(previous_moved) > 0.1 and (moved > 0.0) != (previous_moved > 0.0):
                    bonus = _f32(min(abs(moved), 50.0) / 50.0)
                    anti_flow = max(_f32(min(abs(previous_moved), 70.0) / 70.0), 0.38)
                    anti_flow_term = 21.0 / math.sqrt(previous_interval + 16.0) * bonus * anti_flow * max(1.0 - cube, 0.0)
                    addition += anti_flow_term
                addition += 12.5 * _f32(min(abs(moved), _f32(41.0 * 2.0))) / _f32(41.0 * 6.0) / math.sqrt(weighted)

            linear = 0
            for back in range(min(idx, 10)):
                previous = idx - back - 1
                past_moved = distance[previous]
                if (moved > 0.0) != (past_moved > 0.0) or moved == 0.0 or past_moved == 0.0:
                    break
                spacing = abs(moved / interval)
                past_spacing = abs(past_moved / strain_time[previous])
                if abs(spacing / past_spacing - 1.0) > 0.05:
                    break
                linear += 1
            linear_decay = 0.7 ** float(linear)
            addition *= linear_decay

            dash_term = 0.0
            if dash[j - 1] <= 20.0:
                edge_bonus = 0.0 if hyper[j - 1] else 5.7
                dash_mult = edge_bonus * _f32(_f32(20.0 - dash[j - 1]) / 20.0) * (min(interval * rate, 265.0) / 265.0) ** 1.5
                dash_term = addition * dash_mult
                addition *= 1.0 + dash_mult
            if hyper[j - 1]:
                dash_term += abs(exact_moved) / max(weighted, 1.0)

            last_exact = exact[idx - 1] if idx > 0 else 0.0
            last_last_exact = exact[idx - 2] if idx > 1 else 0.0
            last_last_interval = strain_time[idx - 2] if idx > 1 else 0.0
            if (
                    idx >= 2
                    and abs(exact_moved) <= 82.0
                    and abs(_f32(exact_moved + last_exact)) <= 1.1920928955078125e-07
                    and abs(_f32(last_exact + last_last_exact)) <= 1.1920928955078125e-07
                    and abs(interval - previous_interval) <= 2.220446049250313e-16
                    and abs(previous_interval - last_last_interval) <= 2.220446049250313e-16
            ):
                addition = 0.0

            current_strain *= 0.2 ** (delta / 1000.0)
            current_strain += addition / weighted
            section_peak = max(current_strain, section_peak)

            p = parents[j]
            if 0 <= p < n_raw:
                if current_strain > per_raw[p, 0]:
                    per_raw[p, 0] = current_strain
                d_val = (dist_term * linear_decay) / weighted
                if d_val > per_raw[p, 1]:
                    per_raw[p, 1] = d_val
                af_val = (anti_flow_term * linear_decay) / weighted
                if af_val > per_raw[p, 2]:
                    per_raw[p, 2] = af_val
                ds_val = dash_term / weighted
                if ds_val > per_raw[p, 3]:
                    per_raw[p, 3] = ds_val

        peaks.append(section_peak)
        ordered = np.sort(np.array(peaks))[::-1]
        difficulty = 0.0
        weight = 1.0
        for peak in ordered:
            if peak <= 0.0:
                break
            difficulty += peak * weight
            weight *= 0.94
        return math.sqrt(difficulty) * 4.59, per_raw


def calculate_catch(
        pm: PerformanceBeatmap,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None,
        cs_override: float | tuple[float, bool] | None,
        hp_override: float | tuple[float, bool] | None,
        od_override: float | tuple[float, bool] | None,
) -> CatchDifficultyAttributes:
    adjusted = AdjustedBeatmapAttributes.create(
        base_cs=pm.base_cs, base_ar=pm.base_ar,
        base_od=pm.base_od, base_hp=pm.base_hp,
        mode=GameMode.CATCH, mods=mods,
        ar_override=as_override(ar_override),
        cs_override=as_override(cs_override),
        hp_override=as_override(hp_override),
        od_override=as_override(od_override),
    )
    count = ObjectCountBuilder(1 << 62)
    objects = convert_objects(pm, count, mods.reflection, mods.hardrock_offsets, adjusted.cs, fast=True)
    half_width = f32(calculate_catch_width(adjusted.cs) * 0.5)
    half_width = f32(half_width * f32(1.0 - f32(max(f32(adjusted.cs - 5.5), 0.0) * 0.0625)))
    scale = f32(CatchDifficultyObject.NORMALIZED_HALF_CATCHER_WIDTH / half_width)
    size = len(objects)
    positions = np.empty(size, dtype=np.float64)
    times = np.empty(size, dtype=np.float64)
    for i, obj in enumerate(objects):
        positions[i] = obj.effective_x()
        times[i] = obj.start_time
    hyper_width = f32(calculate_catch_width(adjusted.cs) / 2.0) / f32(0.8)
    hyper, dash = _catch_hyper(positions, times, hyper_width)
    return CatchDifficultyAttributes(
        stars=float(_catch_movement(positions, times, hyper, dash, adjusted.clock_rate, scale)),
        preempt=adjusted.hit_windows.ar or 0.0,
        n_fruits=count.fruits, n_droplets=count.droplets, n_tiny_droplets=count.tiny_droplets,
        is_convert=pm.is_convert, ar=adjusted.ar, cs=adjusted.cs,
        hp=adjusted.hp, od=adjusted.od, clock_rate=adjusted.clock_rate,
    )


def calculate_catch_object_strains(
        pm: PerformanceBeatmap,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None,
        cs_override: float | tuple[float, bool] | None,
        hp_override: float | tuple[float, bool] | None,
        od_override: float | tuple[float, bool] | None,
) -> CatchObjectStrains:
    adjusted = AdjustedBeatmapAttributes.create(
        base_cs=pm.base_cs, base_ar=pm.base_ar,
        base_od=pm.base_od, base_hp=pm.base_hp,
        mode=GameMode.CATCH, mods=mods,
        ar_override=as_override(ar_override),
        cs_override=as_override(cs_override),
        hp_override=as_override(hp_override),
        od_override=as_override(od_override),
    )
    raw_times = np.fromiter((obj.start_time for obj in pm.hit_objects), dtype=np.float64, count=len(pm.hit_objects))
    raw_x = np.fromiter((obj.pos.x for obj in pm.hit_objects), dtype=np.float64, count=len(pm.hit_objects))
    count = ObjectCountBuilder(1 << 62)
    objects = convert_objects(pm, count, mods.reflection, mods.hardrock_offsets, adjusted.cs, fast=True)
    size = len(objects)
    positions = np.empty(size, dtype=np.float64)
    times = np.empty(size, dtype=np.float64)
    for i, obj in enumerate(objects):
        positions[i] = obj.effective_x()
        times[i] = obj.start_time
    parents = (
        np.clip(np.searchsorted(raw_times, times, side="right") - 1, 0, len(raw_times) - 1)
        if len(raw_times) > 0
        else np.empty(0, dtype=np.int64)
    )
    return _catch_object_strains(
        positions, times, parents, raw_times, raw_x,
        count.fruits, count.droplets, count.tiny_droplets, adjusted, pm.is_convert,
    )


_INT_TO_REAL = 1.0 / (2147483647.0 + 1.0)
_F32_EPSILON = 1.1920928955078125e-07
_PLAYFIELD_WIDTH = 512.0

if njit is not None:

    @njit(cache=True, inline="always")
    def _f64(value: float) -> float:
        return np.float64(np.float32(value))

    @njit(cache=True)
    def _rng_next(state: Any) -> int:
        t = (state[0] ^ ((state[0] << 11) & 0xFFFFFFFF)) & 0xFFFFFFFF
        state[0] = state[1]
        state[1] = state[2]
        state[2] = state[3]
        state[3] = (state[3] ^ (state[3] >> 19) ^ t ^ (t >> 8)) & 0xFFFFFFFF
        return state[3]

    @njit(cache=True)
    def _rng_next_bool(state: Any) -> bool:
        if state[5] == 32:
            state[4] = _rng_next(state)
            state[5] = 1
        else:
            state[5] += 1
            state[4] >>= 1
        return (state[4] & 1) == 1

    @njit(cache=True)
    def _banana_count(start_time: float, end_time: float) -> int:
        start_i = int(start_time)
        end_i = int(end_time)
        spacing = _f64(float(end_i - start_i))
        while spacing > 100.0:
            spacing = _f64(spacing / 2.0)
        if spacing <= 0.0:
            return 0
        end_f = _f64(float(end_i))
        time = _f64(float(start_i))
        count = 0
        while time <= end_f:
            time = _f64(time + spacing)
            count += 1
        return count

    @njit(cache=True)
    def _hr_offset(x: float, start_time: float, hr: Any, state: Any) -> float:
        """Port of ``_apply_hr_offset``; ``hr`` holds (has last, last pos, last time)."""
        offset_pos = x
        if hr[0] == 0.0 or abs(hr[1]) < _F32_EPSILON:
            hr[0] = 1.0
            hr[1] = offset_pos
            hr[2] = start_time
            return 0.0
        pos_diff = _f64(offset_pos - hr[1])
        time_diff = int(start_time - hr[2])
        if time_diff > 1000:
            hr[1] = offset_pos
            hr[2] = start_time
            return 0.0
        if abs(_f64(pos_diff - 0.0)) <= _F32_EPSILON:
            right = _rng_next_bool(state)
            max_offset = max(float(time_diff) / 4.0, 0.0)
            value = _INT_TO_REAL * float(_rng_next(state) & 0x7FFFFFFF)
            rand = min(_f64(float(int(0.0 + value * (max_offset - 0.0)))), 20.0)
            pos = offset_pos
            if right:
                pos = _f64(pos + rand) if _f64(pos + rand) <= _PLAYFIELD_WIDTH else _f64(pos - rand)
            elif _f64(pos - rand) >= 0.0:
                pos = _f64(pos - rand)
            else:
                pos = _f64(pos + rand)
            return _f64(pos - x)
        if abs(pos_diff) < _f64(float(int(time_diff / 3))):
            if pos_diff > 0.0:
                if _f64(offset_pos + pos_diff) < _PLAYFIELD_WIDTH:
                    offset_pos = _f64(offset_pos + pos_diff)
            elif _f64(offset_pos + pos_diff) > 0.0:
                offset_pos = _f64(offset_pos + pos_diff)
        x_offset = _f64(offset_pos - x)
        hr[1] = offset_pos
        hr[2] = start_time
        return x_offset

    @njit(cache=True)
    def catch_convert(
            kind: Any, ox: Any, start: Any, duration: Any, repeats: Any, expected: Any, ctrl: Any,
            cx: Any, cy: Any, ctype: Any, tp_time: Any, tp_beat: Any, dp_time: Any, dp_sv: Any,
            slider_multiplier: float, tick_rate: float, version: int,
            hr_offsets: bool, mirror: bool,
    ) -> tuple[bool, Any, Any, int, int, int]:
        """Port of ``convert_objects`` + ``effective_x`` for time-sorted objects.

        Returns ``ok``, the sorted effective x positions and times, and the fruit,
        droplet and tiny-droplet counts.
        """
        n = len(kind)
        capacity = n + 16
        xs = np.empty(capacity, dtype=np.float64)
        offsets = np.empty(capacity, dtype=np.float64)
        times = np.empty(capacity, dtype=np.float64)
        size = 0
        fruits = 0
        droplets = 0
        tiny = 0
        state = np.array([1337, 842502087, 3579807591, 273326509, 0, 32], dtype=np.int64)
        hr = np.zeros(3, dtype=np.float64)
        empty = np.empty(0, dtype=np.float64)

        for i in range(n):
            if kind[i] == 0:
                fruits += 1
                x_offset = _hr_offset(ox[i], start[i], hr, state) if hr_offsets else 0.0
                if size == capacity:
                    capacity *= 2
                    xs = np.concatenate((xs, np.empty(capacity - size)))
                    offsets = np.concatenate((offsets, np.empty(capacity - size)))
                    times = np.concatenate((times, np.empty(capacity - size)))
                xs[size] = ox[i]
                offsets[size] = x_offset
                times[size] = start[i]
                size += 1
            elif kind[i] == 1:
                a = ctrl[i, 0]
                b = ctrl[i, 1]
                has_expected = not math.isnan(expected[i])
                ok, px, _py, lengths = catch_curve(
                    cx[a:b], cy[a:b], ctype[a:b], expected[i] if has_expected else 0.0, has_expected,
                )
                if not ok:
                    return False, empty, empty, 0, 0, 0
                path_dist = lengths[-1] if len(lengths) > 0 else 0.0
                t = np.searchsorted(tp_time, start[i], side="right")
                beat_len = tp_beat[max(0, t - 1)] if len(tp_time) > 0 else 1000.0
                d = np.searchsorted(dp_time, start[i], side="right")
                sv = dp_sv[d - 1] if d > 0 else 1.0
                sv_beat = -100.0 / sv
                if sv_beat < 0.0:
                    multiplier = _f64(-sv_beat)
                    if multiplier <= 10.0:
                        multiplier = 10.0
                    elif multiplier >= 10000.0:
                        multiplier = 10000.0
                    multiplier /= 100.0
                else:
                    multiplier = 1.0
                velocity = 100.0 * slider_multiplier / (beat_len * multiplier)
                if velocity == 0.0 or tick_rate == 0.0:
                    return False, empty, empty, 0, 0, 0
                if version < 8:
                    tick_multiplier = 1.0 / sv if sv != 0.0 else math.inf
                else:
                    tick_multiplier = 1.0
                tick_dist = velocity * beat_len / tick_rate * tick_multiplier
                spans = repeats[i] + 1
                span_duration = float(spans) * path_dist / velocity / float(spans)
                effective_x = ox[i]
                if effective_x <= 0.0:
                    effective_x = 0.0
                elif effective_x >= _PLAYFIELD_WIDTH:
                    effective_x = _PLAYFIELD_WIDTH
                positions, stream_times, kinds, tiny_count = _catch_stream(
                    effective_x, px, lengths, start[i], span_duration, velocity,
                    tick_dist, path_dist, spans,
                )
                last_cp_x = cx[b - 1] if b > a else 0.0
                hr[0] = 1.0
                hr[1] = _f64(ox[i] + last_cp_x)
                hr[2] = start[i]
                advance = tiny_count
                for k in range(len(kinds)):
                    if kinds[k]:
                        droplets += 1
                        advance += 1
                    else:
                        fruits += 1
                    if size == capacity:
                        capacity *= 2
                        xs = np.concatenate((xs, np.empty(capacity - size)))
                        offsets = np.concatenate((offsets, np.empty(capacity - size)))
                        times = np.concatenate((times, np.empty(capacity - size)))
                    xs[size] = positions[k]
                    offsets[size] = 0.0
                    times[size] = stream_times[k]
                    size += 1
                tiny += tiny_count
                if hr_offsets:
                    for _ in range(advance):
                        _rng_next(state)
            elif hr_offsets:
                for _ in range(_banana_count(start[i], start[i] + duration[i])):
                    for _ in range(4):
                        _rng_next(state)

        xs = xs[:size]
        offsets = offsets[:size]
        times = times[:size]
        if mirror:
            for k in range(size):
                xs[k] = _f64(_PLAYFIELD_WIDTH - xs[k])
                offsets[k] = -offsets[k]
        keys = times.copy()
        for k in range(size):
            if math.isnan(keys[k]):
                return False, empty, empty, 0, 0, 0
            if keys[k] == 0.0 and math.copysign(1.0, keys[k]) < 0.0:
                keys[k] = -5e-324
        order = np.argsort(keys, kind="mergesort")
        positions = np.empty(size, dtype=np.float64)
        sorted_times = np.empty(size, dtype=np.float64)
        for k in range(size):
            j = order[k]
            value = _f64(xs[j] + offsets[j])
            if value <= 0.0:
                value = 0.0
            elif value >= _PLAYFIELD_WIDTH:
                value = _PLAYFIELD_WIDTH
            positions[k] = value
            sorted_times[k] = times[j]
        return True, positions, sorted_times, fruits, droplets, tiny


    @njit(cache=True)
    def catch_convert_with_parents(
            kind: Any, ox: Any, start: Any, duration: Any, repeats: Any, expected: Any, ctrl: Any,
            cx: Any, cy: Any, ctype: Any, tp_time: Any, tp_beat: Any, dp_time: Any, dp_sv: Any,
            slider_multiplier: float, tick_rate: float, version: int,
            hr_offsets: bool, mirror: bool,
    ) -> tuple[bool, Any, Any, Any, int, int, int]:
        n = len(kind)
        capacity = n + 16
        xs = np.empty(capacity, dtype=np.float64)
        offsets = np.empty(capacity, dtype=np.float64)
        times = np.empty(capacity, dtype=np.float64)
        parent_ids = np.empty(capacity, dtype=np.int64)
        size = 0
        fruits = 0
        droplets = 0
        tiny = 0
        state = np.array([1337, 842502087, 3579807591, 273326509, 0, 32], dtype=np.int64)
        hr = np.zeros(3, dtype=np.float64)
        empty = np.empty(0, dtype=np.float64)
        empty_i = np.empty(0, dtype=np.int64)

        for i in range(n):
            if kind[i] == 0:
                fruits += 1
                x_offset = _hr_offset(ox[i], start[i], hr, state) if hr_offsets else 0.0
                if size == capacity:
                    capacity *= 2
                    xs = np.concatenate((xs, np.empty(capacity - size)))
                    offsets = np.concatenate((offsets, np.empty(capacity - size)))
                    times = np.concatenate((times, np.empty(capacity - size)))
                    parent_ids = np.concatenate((parent_ids, np.empty(capacity - size, dtype=np.int64)))
                xs[size] = ox[i]
                offsets[size] = x_offset
                times[size] = start[i]
                parent_ids[size] = i
                size += 1
            elif kind[i] == 1:
                a = ctrl[i, 0]
                b = ctrl[i, 1]
                has_expected = not math.isnan(expected[i])
                ok, px, _py, lengths = catch_curve(
                    cx[a:b], cy[a:b], ctype[a:b], expected[i] if has_expected else 0.0, has_expected,
                )
                if not ok:
                    return False, empty, empty, empty_i, 0, 0, 0
                path_dist = lengths[-1] if len(lengths) > 0 else 0.0
                t = np.searchsorted(tp_time, start[i], side="right")
                beat_len = tp_beat[max(0, t - 1)] if len(tp_time) > 0 else 1000.0
                d = np.searchsorted(dp_time, start[i], side="right")
                sv = dp_sv[d - 1] if d > 0 else 1.0
                sv_beat = -100.0 / sv
                if sv_beat < 0.0:
                    multiplier = _f64(-sv_beat)
                    if multiplier <= 10.0:
                        multiplier = 10.0
                    elif multiplier >= 10000.0:
                        multiplier = 10000.0
                    multiplier /= 100.0
                else:
                    multiplier = 1.0
                velocity = 100.0 * slider_multiplier / (beat_len * multiplier)
                if velocity == 0.0 or tick_rate == 0.0:
                    return False, empty, empty, empty_i, 0, 0, 0
                if version < 8:
                    tick_multiplier = 1.0 / sv if sv != 0.0 else math.inf
                else:
                    tick_multiplier = 1.0
                tick_dist = velocity * beat_len / tick_rate * tick_multiplier
                spans = repeats[i] + 1
                span_duration = float(spans) * path_dist / velocity / float(spans)
                effective_x = ox[i]
                if effective_x <= 0.0:
                    effective_x = 0.0
                elif effective_x >= _PLAYFIELD_WIDTH:
                    effective_x = _PLAYFIELD_WIDTH
                positions, stream_times, kinds, tiny_count = _catch_stream(
                    effective_x, px, lengths, start[i], span_duration, velocity,
                    tick_dist, path_dist, spans,
                )
                last_cp_x = cx[b - 1] if b > a else 0.0
                hr[0] = 1.0
                hr[1] = _f64(ox[i] + last_cp_x)
                hr[2] = start[i]
                advance = tiny_count
                for k in range(len(kinds)):
                    if kinds[k]:
                        droplets += 1
                        advance += 1
                    else:
                        fruits += 1
                    if size == capacity:
                        capacity *= 2
                        xs = np.concatenate((xs, np.empty(capacity - size)))
                        offsets = np.concatenate((offsets, np.empty(capacity - size)))
                        times = np.concatenate((times, np.empty(capacity - size)))
                        parent_ids = np.concatenate((parent_ids, np.empty(capacity - size, dtype=np.int64)))
                    xs[size] = positions[k]
                    offsets[size] = 0.0
                    times[size] = stream_times[k]
                    parent_ids[size] = i
                    size += 1
                tiny += tiny_count
                if hr_offsets:
                    for _ in range(advance):
                        _rng_next(state)
            elif hr_offsets:
                for _ in range(_banana_count(start[i], start[i] + duration[i])):
                    for _ in range(4):
                        _rng_next(state)

        xs = xs[:size]
        offsets = offsets[:size]
        times = times[:size]
        parent_ids = parent_ids[:size]
        if mirror:
            for k in range(size):
                xs[k] = _f64(_PLAYFIELD_WIDTH - xs[k])
                offsets[k] = -offsets[k]
        keys = times.copy()
        for k in range(size):
            if math.isnan(keys[k]):
                return False, empty, empty, empty_i, 0, 0, 0
            if keys[k] == 0.0 and math.copysign(1.0, keys[k]) < 0.0:
                keys[k] = -5e-324
        order = np.argsort(keys, kind="mergesort")
        positions = np.empty(size, dtype=np.float64)
        sorted_times = np.empty(size, dtype=np.float64)
        sorted_parents = np.empty(size, dtype=np.int64)
        for k in range(size):
            j = order[k]
            value = _f64(xs[j] + offsets[j])
            if value <= 0.0:
                value = 0.0
            elif value >= _PLAYFIELD_WIDTH:
                value = _PLAYFIELD_WIDTH
            positions[k] = value
            sorted_times[k] = times[j]
            sorted_parents[k] = parent_ids[j]
        return True, positions, sorted_times, sorted_parents, fruits, droplets, tiny


@dataclass(frozen=True, slots=True)
class CatchObjectStrains:
    time: Any
    x: Any
    movement: Any
    distance: Any
    anti_flow: Any
    dash: Any
    attributes: CatchDifficultyAttributes


def _catch_object_strains(
        positions: Any, times: Any, parents: Any, raw_times: Any, raw_x: Any,
        fruits: int, droplets: int, tiny: int,
        adjusted: AdjustedBeatmapAttributes, is_convert: bool,
) -> CatchObjectStrains:
    half_width = f32(calculate_catch_width(adjusted.cs) * 0.5)
    half_width = f32(half_width * f32(1.0 - f32(max(f32(adjusted.cs - 5.5), 0.0) * 0.0625)))
    scale = f32(CatchDifficultyObject.NORMALIZED_HALF_CATCHER_WIDTH / half_width)
    hyper_width = f32(calculate_catch_width(adjusted.cs) / 2.0) / f32(0.8)
    hyper, dash = _catch_hyper(positions, times, hyper_width)
    stars, per_raw = _catch_movement_strains(
        positions, times, hyper, dash, parents, len(raw_times), adjusted.clock_rate, scale,
    )
    attrs = CatchDifficultyAttributes(
        stars=float(stars),
        preempt=adjusted.hit_windows.ar or 0.0,
        n_fruits=fruits, n_droplets=droplets, n_tiny_droplets=tiny,
        is_convert=is_convert, ar=adjusted.ar, cs=adjusted.cs,
        hp=adjusted.hp, od=adjusted.od, clock_rate=adjusted.clock_rate,
    )
    return CatchObjectStrains(
        time=raw_times,
        x=raw_x,
        movement=per_raw[:, 0],
        distance=per_raw[:, 1],
        anti_flow=per_raw[:, 2],
        dash=per_raw[:, 3],
        attributes=attrs,
    )


def _catch_attributes(
        positions: Any, times: Any, fruits: int, droplets: int, tiny: int,
        adjusted: AdjustedBeatmapAttributes, is_convert: bool,
) -> CatchDifficultyAttributes:
    half_width = f32(calculate_catch_width(adjusted.cs) * 0.5)
    half_width = f32(half_width * f32(1.0 - f32(max(f32(adjusted.cs - 5.5), 0.0) * 0.0625)))
    scale = f32(CatchDifficultyObject.NORMALIZED_HALF_CATCHER_WIDTH / half_width)
    hyper_width = f32(calculate_catch_width(adjusted.cs) / 2.0) / f32(0.8)
    hyper, dash = _catch_hyper(positions, times, hyper_width)
    return CatchDifficultyAttributes(
        stars=float(_catch_movement(positions, times, hyper, dash, adjusted.clock_rate, scale)),
        preempt=adjusted.hit_windows.ar or 0.0,
        n_fruits=fruits, n_droplets=droplets, n_tiny_droplets=tiny,
        is_convert=is_convert, ar=adjusted.ar, cs=adjusted.cs,
        hp=adjusted.hp, od=adjusted.od, clock_rate=adjusted.clock_rate,
    )


_SECTION_NAMES = section_names() if np is not None else None
_DAY_MS = 24 * 60 * 60 * 1000.0


def calculate_catch_bytes(
        data: bytes,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None,
        cs_override: float | tuple[float, bool] | None,
        hp_override: float | tuple[float, bool] | None,
        od_override: float | tuple[float, bool] | None,
        max_objects: int | None,
) -> CatchDifficultyAttributes | None:
    """Calculate native catch difficulty straight from bytes.

    Returns ``None`` whenever the compiled path cannot guarantee the result of
    ``prepare_native_bytes`` + ``calculate_catch`` (unusual syntax, a map
    ``check_suspicion`` may reject, or a path the Python ``Curve`` raises on).
    """
    if max_objects is not None and max_objects < 1:
        return None
    buf = np.frombuffer(data, dtype=np.uint8)
    lines, sections, count = scan_lines(buf, *_SECTION_NAMES)
    if count < 0:
        return None
    ok, version = find_version(buf, lines, count, 14)
    if not ok:
        return None
    (
        ok, kind, ox, oy, start, duration, repeats, expected, ctrl, objects,
        cx, cy, ctype, tp_time, tp_beat, timings, dp_time, dp_sv, difficulties, deferred,
    ) = scan_catch(
        buf, lines, sections, count, -1 if max_objects is None else max_objects,
        *decimal_table(data, buf, lines, sections, count),
    )
    if not ok:
        return None
    try:
        for index, a, b in deferred.tolist():
            expected[index] = float(data[a:b])
    except ValueError:
        return None
    order = np.argsort(start[:objects], kind="stable")
    kind = kind[order]
    ox = ox[order]
    start = start[order]
    repeats = repeats[order]
    if objects >= 2 and (objects > 500000 or start[-1] - start[0] > _DAY_MS):
        return None
    sliders = kind == 1
    if np.any(sliders & ((repeats > 1000) | (np.abs(ox) > 10000.0) | (np.abs(oy[order]) > 10000.0))):
        return None

    base = {b"ApproachRate": 5.0, b"CircleSize": 5.0, b"HPDrainRate": 5.0, b"OverallDifficulty": 5.0}
    slider_multiplier = 1.4
    tick_rate = 1.0
    has_ar = False
    try:
        for index in np.flatnonzero(sections[:count] == SECTION_DIFFICULTY):
            key, _, value = data[lines[index, 0]:lines[index, 1]].partition(b":")
            if key in base:
                base[key] = float(value)
                if key == b"ApproachRate":
                    has_ar = True
                elif key == b"OverallDifficulty" and not has_ar:
                    base[b"ApproachRate"] = base[key]
            elif key == b"SliderMultiplier":
                slider_multiplier = float(value)
            elif key == b"SliderTickRate":
                tick_rate = float(value)
    except ValueError:
        return None

    adjusted = AdjustedBeatmapAttributes.create(
        base_cs=base[b"CircleSize"], base_ar=base[b"ApproachRate"],
        base_od=base[b"OverallDifficulty"], base_hp=base[b"HPDrainRate"],
        mode=GameMode.CATCH, mods=mods,
        ar_override=as_override(ar_override),
        cs_override=as_override(cs_override),
        hp_override=as_override(hp_override),
        od_override=as_override(od_override),
    )
    try:
        ok, positions, times, fruits, droplets, tiny = catch_convert(
            kind, ox, start, duration[:objects][order], repeats, expected[:objects][order],
            ctrl[:objects][order], cx, cy, ctype,
            tp_time[:timings], tp_beat[:timings], dp_time[:difficulties], dp_sv[:difficulties],
            slider_multiplier, tick_rate, version,
            bool(mods.hardrock_offsets), mods.reflection == Reflection.HORIZONTAL,
        )
    except ZeroDivisionError:
        return None
    if not ok:
        return None
    return _catch_attributes(positions, times, fruits, droplets, tiny, adjusted, False)


def calculate_catch_object_strains_bytes(
        data: bytes,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None,
        cs_override: float | tuple[float, bool] | None,
        hp_override: float | tuple[float, bool] | None,
        od_override: float | tuple[float, bool] | None,
        max_objects: int | None,
) -> CatchObjectStrains | None:
    if max_objects is not None and max_objects < 1:
        return None
    buf = np.frombuffer(data, dtype=np.uint8)
    lines, sections, count = scan_lines(buf, *_SECTION_NAMES)
    if count < 0:
        return None
    ok, version = find_version(buf, lines, count, 14)
    if not ok:
        return None
    (
        ok, kind, ox, oy, start, duration, repeats, expected, ctrl, objects,
        cx, cy, ctype, tp_time, tp_beat, timings, dp_time, dp_sv, difficulties, deferred,
    ) = scan_catch(
        buf, lines, sections, count, -1 if max_objects is None else max_objects,
        *decimal_table(data, buf, lines, sections, count),
    )
    if not ok:
        return None
    try:
        for index, a, b in deferred.tolist():
            expected[index] = float(data[a:b])
    except ValueError:
        return None
    order = np.argsort(start[:objects], kind="stable")
    kind = kind[order]
    ox = ox[order]
    start = start[order]
    repeats = repeats[order]
    if objects >= 2 and (objects > 500000 or start[-1] - start[0] > _DAY_MS):
        return None
    sliders = kind == 1
    if np.any(sliders & ((repeats > 1000) | (np.abs(ox) > 10000.0) | (np.abs(oy[order]) > 10000.0))):
        return None

    base = {b"ApproachRate": 5.0, b"CircleSize": 5.0, b"HPDrainRate": 5.0, b"OverallDifficulty": 5.0}
    slider_multiplier = 1.4
    tick_rate = 1.0
    has_ar = False
    try:
        for index in np.flatnonzero(sections[:count] == SECTION_DIFFICULTY):
            key, _, value = data[lines[index, 0]:lines[index, 1]].partition(b":")
            if key in base:
                base[key] = float(value)
                if key == b"ApproachRate":
                    has_ar = True
                elif key == b"OverallDifficulty" and not has_ar:
                    base[b"ApproachRate"] = base[key]
            elif key == b"SliderMultiplier":
                slider_multiplier = float(value)
            elif key == b"SliderTickRate":
                tick_rate = float(value)
    except ValueError:
        return None

    adjusted = AdjustedBeatmapAttributes.create(
        base_cs=base[b"CircleSize"], base_ar=base[b"ApproachRate"],
        base_od=base[b"OverallDifficulty"], base_hp=base[b"HPDrainRate"],
        mode=GameMode.CATCH, mods=mods,
        ar_override=as_override(ar_override),
        cs_override=as_override(cs_override),
        hp_override=as_override(hp_override),
        od_override=as_override(od_override),
    )
    try:
        ok, positions, times, parents, fruits, droplets, tiny = catch_convert_with_parents(
            kind, ox, start, duration[:objects][order], repeats, expected[:objects][order],
            ctrl[:objects][order], cx, cy, ctype,
            tp_time[:timings], tp_beat[:timings], dp_time[:difficulties], dp_sv[:difficulties],
            slider_multiplier, tick_rate, version,
            bool(mods.hardrock_offsets), mods.reflection == Reflection.HORIZONTAL,
        )
    except ZeroDivisionError:
        return None
    if not ok:
        return None
    return _catch_object_strains(
        positions, times, parents, start, ox, fruits, droplets, tiny, adjusted, False,
    )
