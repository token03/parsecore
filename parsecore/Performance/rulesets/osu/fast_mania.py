"""Compiled native mania strain calculation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from ...data.attributes import AdjustedBeatmapAttributes, as_override
from ...data.beatmap import PerformanceBeatmap
from ...data.mode import GameMode
from ...data.mods import PerformanceMods
from ..mania.convert import convert_to_mania_objects
from ..mania.difficulty import ManiaDifficultyAttributes
from .fast import njit, np

if njit is not None:

    @njit(cache=True)
    def _mania_down_heap(keys: Any, order: Any, i: int, n: int, lo: int) -> None:
        while i <= n // 2:
            child = 2 * i
            if child < n and keys[lo + child - 1] < keys[lo + child]:
                child += 1
            if keys[lo + i - 1] >= keys[lo + child - 1]:
                break
            a, b = lo + i - 1, lo + child - 1
            keys[a], keys[b] = keys[b], keys[a]
            order[a], order[b] = order[b], order[a]
            i = child

    @njit(cache=True)
    def _mania_heap_sort(keys: Any, order: Any, lo: int, hi: int) -> None:
        n = hi - lo + 1
        for i in range(n // 2, 0, -1):
            _mania_down_heap(keys, order, i, n, lo)
        for i in range(n, 1, -1):
            a, b = lo, lo + i - 1
            keys[a], keys[b] = keys[b], keys[a]
            order[a], order[b] = order[b], order[a]
            _mania_down_heap(keys, order, 1, i - 1, lo)

    @njit(cache=True)
    def _mania_quicksort(keys: Any, order: Any, left: int, right: int, depth: int) -> None:
        pending = [(left, right, depth)]
        while pending:
            left, right, depth = pending.pop()
            while left < right:
                if depth == 0:
                    _mania_heap_sort(keys, order, left, right)
                    break
                i, j = left, right
                middle = i + ((j - i) >> 1)
                if i != middle and keys[i] > keys[middle]:
                    keys[i], keys[middle] = keys[middle], keys[i]
                    order[i], order[middle] = order[middle], order[i]
                if i != j and keys[i] > keys[j]:
                    keys[i], keys[j] = keys[j], keys[i]
                    order[i], order[j] = order[j], order[i]
                if middle != j and keys[middle] > keys[j]:
                    keys[middle], keys[j] = keys[j], keys[middle]
                    order[middle], order[j] = order[j], order[middle]
                while True:
                    while keys[i] < keys[middle]:
                        i += 1
                    while keys[middle] < keys[j]:
                        j -= 1
                    if i < j:
                        keys[i], keys[j] = keys[j], keys[i]
                        order[i], order[j] = order[j], order[i]
                        if middle == i:
                            middle = j
                        elif middle == j:
                            middle = i
                    elif i > j:
                        break
                    i += 1
                    j = max(0, j - 1)
                    if i > j:
                        break
                depth -= 1
                if max(j - left, 0) <= right - i:
                    if left < j:
                        pending.append((left, j, depth))
                    left = i
                else:
                    if i < right:
                        pending.append((i, right, depth))
                    right = j

    @njit(cache=True)
    def _mania_order(starts: Any) -> Any:
        order = np.arange(len(starts))
        if len(starts) > 1:
            keys = np.rint(starts)
            _mania_quicksort(keys, order, 0, len(starts) - 1, 32)
        return order

    @njit(cache=True)
    def _mania_parse_body(body: Any, columns: int, limit: int) -> tuple[Any, Any, Any, int, int, bool]:
        starts = [0.0]
        ends = [0.0]
        cols = [0]
        combo = 0
        holds = 0
        n = len(body)
        cursor = 0
        while cursor < n:
            line_end = cursor
            while line_end < n and body[line_end] != 10:
                line_end += 1
            line = cursor
            while line < line_end and (body[line] == 32 or body[line] == 13 or body[line] == 9):
                line += 1
            if line < line_end and body[line] == 91:
                break
            if line < line_end and body[line] != 47 and len(starts) <= limit:
                fields = np.empty(7, dtype=np.int64)
                fields[0] = line
                count = 1
                for i in range(line, line_end):
                    if body[i] == 44:
                        if count < 7:
                            fields[count] = i + 1
                        count += 1
                if count >= 5:
                    if count < 6:
                        fields[5] = line_end
                    values = np.empty(4, dtype=np.int64)
                    for k, field in enumerate((0, 2, 3, 5)):
                        if field == 5 and count < 6:
                            values[k] = 0
                            continue
                        start = fields[field]
                        stop = line_end if field + 1 >= count else fields[field + 1] - 1
                        if field == 5:
                            while start < stop and body[stop - 1] == 13:
                                stop -= 1
                            for j in range(start, stop):
                                if body[j] == 58:
                                    stop = j
                                    break
                        sign = 1
                        if start < stop and body[start] == 45:
                            sign = -1
                            start += 1
                        if start == stop:
                            return np.empty(0), np.empty(0), np.empty(0, dtype=np.int32), 0, 0, False
                        value = 0
                        for j in range(start, stop):
                            digit = body[j] - 48
                            if digit < 0 or digit > 9:
                                return np.empty(0), np.empty(0), np.empty(0, dtype=np.int32), 0, 0, False
                            value = value * 10 + digit
                        values[k] = sign * value
                    flags = values[2]
                    if flags & (2 | 8) or not flags & (1 | 128):
                        return np.empty(0), np.empty(0), np.empty(0, dtype=np.int32), 0, 0, False
                    start = float(values[1])
                    end = start
                    if not flags & 1 and flags & 128:
                        if count < 6:
                            return np.empty(0), np.empty(0), np.empty(0, dtype=np.int32), 0, 0, False
                        end = float(max(values[3], values[1]))
                        combo += 1 + int((end - start) / 100.0)
                        holds += 1
                    else:
                        combo += 1
                    col = int(float(values[0]) // (512.0 / columns))
                    starts.append(start)
                    ends.append(end)
                    cols.append(min(max(col, 0), columns - 1))
            cursor = line_end + 1
        return np.array(starts[1:]), np.array(ends[1:]), np.array(cols[1:], dtype=np.int32), combo, holds, True

    @njit(cache=True)
    def _mania_strain(start: Any, end: Any, column: Any, columns: int, rate: float) -> float:
        count = start.shape[0]
        if count < 2:
            return 0.0
        individual = np.zeros(columns, dtype=np.float64)
        last_start = np.zeros(columns, dtype=np.float64)
        last_end = np.zeros(columns, dtype=np.float64)
        seen = np.zeros(columns, dtype=np.bool_)
        peaks = [0.0]
        highest = 0.0
        overall = 1.0
        macro = 0.0
        section_peak = 0.0
        section_end = 0.0
        prev_processed = 0.0
        previous_start = start[0]

        for i in range(1, count):
            current_start = start[i] / rate
            current_end = end[i] / rate
            delta = (start[i] - previous_start) / rate
            previous_start = start[i]
            if i == 1:
                section_end = math.ceil(current_start / 400.0) * 400.0
            while current_start > section_end:
                peaks.append(section_peak)
                offset = section_end - prev_processed
                section_peak = (
                    highest * 0.125 ** (offset / 1000.0)
                    + overall * 0.30 ** (offset / 1000.0)
                )
                section_end += 400.0

            col = column[i]
            hold_factor = 1.0
            closest_end = abs(current_end - current_start)
            overlapping = False
            for previous_col in range(columns):
                if not seen[previous_col]:
                    continue
                previous_end = last_end[previous_col]
                previous_col_start = last_start[previous_col]
                if previous_end - current_end > 1.0 and current_start - previous_col_start > 1.0:
                    hold_factor = 1.25
                if (
                        previous_end - current_start > 1.0
                        and current_end - previous_end > 1.0
                        and current_start - previous_col_start > 1.0
                ):
                    overlapping = True
                closest_end = min(closest_end, abs(current_end - previous_end))

            addition = (
                1.0 / (1.0 + math.exp(-0.27 * (closest_end - 30.0)))
                if overlapping else 0.0
            )
            if 0 <= col < columns:
                column_time = current_start - last_start[col] if seen[col] else 0.0
                individual[col] *= 0.125 ** (column_time / 1000.0)
                individual[col] += 2.0 * hold_factor
                column_strain = individual[col]
            else:
                column_strain = 2.0 * hold_factor
            if delta <= 1.0:
                highest = max(highest, column_strain)
            else:
                highest = column_strain
            overall *= 0.30 ** (delta / 1000.0)
            overall += (1.0 + addition) * hold_factor
            prev_processed = current_start
            val = highest + overall - macro
            macro *= 1.0
            macro += val * 1.0
            section_peak = max(section_peak, macro)
            if 0 <= col < columns:
                last_start[col] = current_start
                last_end[col] = current_end
                seen[col] = True

        peaks.append(section_peak)
        ordered = np.sort(np.array(peaks))[::-1]
        difficulty = 0.0
        weight = 1.0
        for strain in ordered:
            if strain <= 0.0:
                break
            difficulty += strain * weight
            weight *= 0.9
        return difficulty * 0.018

    @njit(cache=True)
    def _mania_object_strains(
            start: Any, end: Any, column: Any, columns: int, rate: float,
    ) -> tuple[float, Any, Any]:
        count = start.shape[0]
        if count == 0:
            return 0.0, np.empty(0, dtype=np.float64), np.zeros((0, 8), dtype=np.float64)

        # Build sorted unique event timestamps (heads union hold releases where end > start)
        raw_times = np.empty(count * 2, dtype=np.float64)
        t_len = 0
        for i in range(count):
            raw_times[t_len] = start[i]
            t_len += 1
            if end[i] > start[i]:
                raw_times[t_len] = end[i]
                t_len += 1
        raw_times = np.sort(raw_times[:t_len])
        event_times = np.empty(t_len, dtype=np.float64)
        n_events = 0
        for i in range(t_len):
            if n_events == 0 or raw_times[i] != event_times[n_events - 1]:
                event_times[n_events] = raw_times[i]
                n_events += 1
        event_times = event_times[:n_events]
        out = np.zeros((n_events, 8), dtype=np.float64)

        # Official osu!mania strain pass + per-note jack/stream/ln_overlap
        individual = np.zeros(columns, dtype=np.float64)
        jack_col = np.zeros(columns, dtype=np.float64)
        last_start = np.zeros(columns, dtype=np.float64)
        last_end = np.zeros(columns, dtype=np.float64)
        seen = np.zeros(columns, dtype=np.bool_)
        peaks = [0.0]
        highest = 0.0
        overall = 1.0
        macro = 0.0
        section_peak = 0.0
        section_end = 0.0
        prev_processed = 0.0
        previous_start = start[0]
        ln_overlap_cur = 0.0
        stream_cur = 0.0

        # Track per-event head/release stats
        ev_heads = np.zeros(n_events, dtype=np.int32)
        ev_left = np.zeros(n_events, dtype=np.int32)
        ev_right = np.zeros(n_events, dtype=np.int32)
        ev_releases = np.zeros(n_events, dtype=np.int32)
        ev_hold_delta = np.zeros(n_events + 1, dtype=np.int32)
        ev_col_mask = np.zeros(n_events, dtype=np.int64)
        ev_indiv = np.zeros(n_events, dtype=np.float64)
        ev_overall = np.zeros(n_events, dtype=np.float64)
        ev_ln_ov = np.zeros(n_events, dtype=np.float64)
        ev_jack = np.zeros(n_events, dtype=np.float64)
        ev_has_head = np.zeros(n_events, dtype=np.bool_)

        half = columns // 2
        right_start = columns - half
        for i in range(count):
            ev_idx = int(np.searchsorted(event_times, start[i]))
            col = column[i]
            ev_heads[ev_idx] += 1
            ev_has_head[ev_idx] = True
            if 0 <= col < 62:
                ev_col_mask[ev_idx] |= (np.int64(1) << col)
            if col < half:
                ev_left[ev_idx] += 1
            elif col >= right_start:
                ev_right[ev_idx] += 1
            if end[i] > start[i]:
                rel_idx = int(np.searchsorted(event_times, end[i]))
                ev_releases[rel_idx] += 1
                ev_hold_delta[ev_idx] += 1
                ev_hold_delta[rel_idx] -= 1

            if i == 0:
                if 0 <= col < columns:
                    last_start[col] = start[0] / rate
                    last_end[col] = end[0] / rate
                    seen[col] = True
                continue

            current_start = start[i] / rate
            current_end = end[i] / rate
            delta = (start[i] - previous_start) / rate
            previous_start = start[i]
            if i == 1:
                section_end = math.ceil(current_start / 400.0) * 400.0
            while current_start > section_end:
                peaks.append(section_peak)
                offset = section_end - prev_processed
                section_peak = (
                    highest * 0.125 ** (offset / 1000.0)
                    + overall * 0.30 ** (offset / 1000.0)
                )
                section_end += 400.0

            hold_factor = 1.0
            closest_end = abs(current_end - current_start)
            overlapping = False
            for previous_col in range(columns):
                if not seen[previous_col]:
                    continue
                previous_end = last_end[previous_col]
                previous_col_start = last_start[previous_col]
                if previous_end - current_end > 1.0 and current_start - previous_col_start > 1.0:
                    hold_factor = 1.25
                if (
                        previous_end - current_start > 1.0
                        and current_end - previous_end > 1.0
                        and current_start - previous_col_start > 1.0
                ):
                    overlapping = True
                closest_end = min(closest_end, abs(current_end - previous_end))

            addition = (
                1.0 / (1.0 + math.exp(-0.27 * (closest_end - 30.0)))
                if overlapping else 0.0
            )
            if 0 <= col < columns:
                column_time = current_start - last_start[col] if seen[col] else 0.0
                individual[col] *= 0.125 ** (column_time / 1000.0)
                individual[col] += 2.0 * hold_factor
                column_strain = individual[col]
                if seen[col]:
                    jack_col[col] *= 0.125 ** (column_time / 1000.0)
                    jack_col[col] += 1000.0 / max(column_time, 20.0)
                else:
                    jack_col[col] = 0.0
                col_jack = jack_col[col]
            else:
                column_strain = 2.0 * hold_factor
                col_jack = 0.0

            if delta <= 1.0:
                highest = max(highest, column_strain)
            else:
                highest = column_strain
            overall *= 0.30 ** (delta / 1000.0)
            overall += (1.0 + addition) * hold_factor
            ln_overlap_cur *= 0.30 ** (delta / 1000.0)
            ln_overlap_cur += (hold_factor - 1.0) * 4.0 + addition
            prev_processed = current_start
            val = highest + overall - macro
            macro += val
            section_peak = max(section_peak, macro)

            if highest > ev_indiv[ev_idx]:
                ev_indiv[ev_idx] = highest
            if overall > ev_overall[ev_idx]:
                ev_overall[ev_idx] = overall
            if ln_overlap_cur > ev_ln_ov[ev_idx]:
                ev_ln_ov[ev_idx] = ln_overlap_cur
            if col_jack > ev_jack[ev_idx]:
                ev_jack[ev_idx] = col_jack

            if 0 <= col < columns:
                last_start[col] = current_start
                last_end[col] = current_end
                seen[col] = True

        # Event-level pass for release decay + stream, chord, ln_density, hand_imbalance
        active_holds = 0
        cur_indiv = 0.0
        cur_overall = 0.0
        cur_ln_ov = 0.0
        cur_jack = 0.0
        chord_cur = 0.0
        ln_dens_cur = 0.0
        hand_cur = 0.0
        prev_head_mask = np.int64(0)
        prev_head_time = event_times[0] / rate
        has_prev_head = False
        inv_cols = 1.0 / float(max(columns, 1))

        for e in range(n_events):
            ev_dt = (event_times[e] - event_times[e - 1]) / rate if e > 0 else 0.0
            decay30 = 0.30 ** (ev_dt / 1000.0)
            decay125 = 0.125 ** (ev_dt / 1000.0)

            if ev_has_head[e]:
                cur_indiv = ev_indiv[e]
                cur_overall = ev_overall[e]
                cur_ln_ov = ev_ln_ov[e]
                cur_jack = ev_jack[e]
                head_dt = (event_times[e] / rate) - prev_head_time if has_prev_head else 0.0
                stream_cur *= 0.30 ** (head_dt / 1000.0)
                if has_prev_head and head_dt > 1.0:
                    new_cols = ev_col_mask[e] & (~prev_head_mask)
                    if new_cols != 0:
                        stream_cur += 1000.0 / max(head_dt, 20.0)
                prev_head_mask = ev_col_mask[e]
                prev_head_time = event_times[e] / rate
                has_prev_head = True
            else:
                cur_indiv *= decay125
                cur_overall *= decay30
                cur_ln_ov *= decay30
                cur_jack *= decay125
                stream_cur *= decay30

            chord_cur = chord_cur * decay30 + float(ev_heads[e]) * inv_cols
            active_holds += ev_hold_delta[e]
            ln_dens_cur = ln_dens_cur * decay30 + (float(max(active_holds, 0)) + 1.5 * float(ev_releases[e])) * inv_cols
            imb = abs(ev_left[e] - ev_right[e]) / float(ev_heads[e]) if ev_heads[e] > 0 else 0.0
            hand_cur = hand_cur * decay30 + imb

            out[e, 0] = cur_indiv
            out[e, 1] = cur_overall
            out[e, 2] = cur_ln_ov
            out[e, 3] = cur_jack
            out[e, 4] = stream_cur
            out[e, 5] = chord_cur
            out[e, 6] = ln_dens_cur
            out[e, 7] = hand_cur

        peaks.append(section_peak)
        ordered = np.sort(np.array(peaks))[::-1]
        difficulty = 0.0
        weight = 1.0
        for strain in ordered:
            if strain <= 0.0:
                break
            difficulty += strain * weight
            weight *= 0.9
        return difficulty * 0.018, event_times, out


@dataclass(frozen=True, slots=True)
class ManiaObjectStrains:
    time: Any
    individual: Any
    overall: Any
    ln_overlap: Any
    jack: Any
    stream: Any
    chord: Any
    ln_density: Any
    hand_imbalance: Any
    attributes: ManiaDifficultyAttributes


def calculate_mania(
        pm: PerformanceBeatmap,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None,
        cs_override: float | tuple[float, bool] | None,
        hp_override: float | tuple[float, bool] | None,
        od_override: float | tuple[float, bool] | None,
) -> ManiaDifficultyAttributes:
    adjusted = AdjustedBeatmapAttributes.create(
        base_cs=pm.base_cs, base_ar=pm.base_ar,
        base_od=pm.base_od, base_hp=pm.base_hp,
        mode=GameMode.MANIA, mods=mods,
        ar_override=as_override(ar_override),
        cs_override=as_override(cs_override),
        hp_override=as_override(hp_override),
        od_override=as_override(od_override),
    )
    objects, max_combo, n_holds, columns = convert_to_mania_objects(pm, mods=mods)
    starts = np.fromiter((obj.start_time for obj in objects), dtype=np.float64, count=len(objects))
    ends = np.fromiter((obj.end_time for obj in objects), dtype=np.float64, count=len(objects))
    cols = np.fromiter((obj.column for obj in objects), dtype=np.int32, count=len(objects))
    order = _mania_order(starts)
    return ManiaDifficultyAttributes(
        stars=float(_mania_strain(starts[order], ends[order], cols[order], columns, adjusted.clock_rate)),
        n_objects=len(objects), n_hold_notes=n_holds, max_combo=max_combo,
        great_hit_window=adjusted.hit_windows.od_great or 0.0,
        good_hit_window=adjusted.hit_windows.od_ok or 0.0,
        is_convert=pm.is_convert, clock_rate=adjusted.clock_rate,
        ar=adjusted.ar, cs=adjusted.cs, hp=adjusted.hp, od=adjusted.od,
    )


def calculate_mania_bytes(
        data: bytes,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None,
        cs_override: float | tuple[float, bool] | None,
        hp_override: float | tuple[float, bool] | None,
        od_override: float | tuple[float, bool] | None,
        max_objects: int | None,
) -> ManiaDifficultyAttributes | None:
    if max_objects is not None and max_objects < 1:
        raise ValueError("max_objects must be positive")
    header, separator, body = data.partition(b"[HitObjects]")
    if not separator:
        return None
    base_ar = 5.0
    base_cs = 5.0
    base_hp = 5.0
    base_od = 5.0
    has_ar = False
    section = b""
    for raw in header.splitlines():
        line = raw.strip()
        if line.startswith(b"["):
            section = line
        elif section == b"[Difficulty]":
            key, _, value = line.partition(b":")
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
    columns = max(1, round(base_cs))
    starts, ends, cols, max_combo, n_holds, valid = _mania_parse_body(
        np.frombuffer(body, dtype=np.uint8), columns, max_objects if max_objects is not None else len(body)
    )
    if not valid:
        return None
    if len(starts) > 1 and np.any(starts[1:] < starts[:-1]):
        initial = np.argsort(starts, kind="stable")
        starts, ends, cols = starts[initial], ends[initial], cols[initial]
    order = _mania_order(starts)
    adjusted = AdjustedBeatmapAttributes.create(
        base_cs=base_cs, base_ar=base_ar, base_od=base_od, base_hp=base_hp,
        mode=GameMode.MANIA, mods=mods,
        ar_override=as_override(ar_override), cs_override=as_override(cs_override),
        hp_override=as_override(hp_override), od_override=as_override(od_override),
    )
    return ManiaDifficultyAttributes(
        stars=float(_mania_strain(starts[order], ends[order], cols[order], columns, adjusted.clock_rate)),
        n_objects=len(starts), n_hold_notes=n_holds, max_combo=max_combo,
        great_hit_window=adjusted.hit_windows.od_great or 0.0,
        good_hit_window=adjusted.hit_windows.od_ok or 0.0,
        is_convert=False, clock_rate=adjusted.clock_rate,
        ar=adjusted.ar, cs=adjusted.cs, hp=adjusted.hp, od=adjusted.od,
    )


def calculate_mania_object_strains(
        pm: PerformanceBeatmap,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None,
        cs_override: float | tuple[float, bool] | None,
        hp_override: float | tuple[float, bool] | None,
        od_override: float | tuple[float, bool] | None,
) -> ManiaObjectStrains:
    adjusted = AdjustedBeatmapAttributes.create(
        base_cs=pm.base_cs, base_ar=pm.base_ar,
        base_od=pm.base_od, base_hp=pm.base_hp,
        mode=GameMode.MANIA, mods=mods,
        ar_override=as_override(ar_override),
        cs_override=as_override(cs_override),
        hp_override=as_override(hp_override),
        od_override=as_override(od_override),
    )
    objects, max_combo, n_holds, columns = convert_to_mania_objects(pm, mods=mods)
    starts = np.fromiter((obj.start_time for obj in objects), dtype=np.float64, count=len(objects))
    ends = np.fromiter((obj.end_time for obj in objects), dtype=np.float64, count=len(objects))
    cols = np.fromiter((obj.column for obj in objects), dtype=np.int32, count=len(objects))
    order = _mania_order(starts)
    stars, event_times, vals = _mania_object_strains(
        starts[order], ends[order], cols[order], columns, adjusted.clock_rate,
    )
    attrs = ManiaDifficultyAttributes(
        stars=float(stars),
        n_objects=len(objects), n_hold_notes=n_holds, max_combo=max_combo,
        great_hit_window=adjusted.hit_windows.od_great or 0.0,
        good_hit_window=adjusted.hit_windows.od_ok or 0.0,
        is_convert=pm.is_convert, clock_rate=adjusted.clock_rate,
        ar=adjusted.ar, cs=adjusted.cs, hp=adjusted.hp, od=adjusted.od,
    )
    return ManiaObjectStrains(
        time=event_times,
        individual=vals[:, 0],
        overall=vals[:, 1],
        ln_overlap=vals[:, 2],
        jack=vals[:, 3],
        stream=vals[:, 4],
        chord=vals[:, 5],
        ln_density=vals[:, 6],
        hand_imbalance=vals[:, 7],
        attributes=attrs,
    )


def calculate_mania_object_strains_bytes(
        data: bytes,
        mods: PerformanceMods,
        *,
        ar_override: float | tuple[float, bool] | None,
        cs_override: float | tuple[float, bool] | None,
        hp_override: float | tuple[float, bool] | None,
        od_override: float | tuple[float, bool] | None,
        max_objects: int | None,
) -> ManiaObjectStrains | None:
    if max_objects is not None and max_objects < 1:
        raise ValueError("max_objects must be positive")
    header, separator, body = data.partition(b"[HitObjects]")
    if not separator:
        return None
    base_ar = 5.0
    base_cs = 5.0
    base_hp = 5.0
    base_od = 5.0
    has_ar = False
    section = b""
    for raw in header.splitlines():
        line = raw.strip()
        if line.startswith(b"["):
            section = line
        elif section == b"[Difficulty]":
            key, _, value = line.partition(b":")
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
    columns = max(1, round(base_cs))
    starts, ends, cols, max_combo, n_holds, valid = _mania_parse_body(
        np.frombuffer(body, dtype=np.uint8), columns, max_objects if max_objects is not None else len(body)
    )
    if not valid:
        return None
    if len(starts) > 1 and np.any(starts[1:] < starts[:-1]):
        initial = np.argsort(starts, kind="stable")
        starts, ends, cols = starts[initial], ends[initial], cols[initial]
    order = _mania_order(starts)
    adjusted = AdjustedBeatmapAttributes.create(
        base_cs=base_cs, base_ar=base_ar, base_od=base_od, base_hp=base_hp,
        mode=GameMode.MANIA, mods=mods,
        ar_override=as_override(ar_override), cs_override=as_override(cs_override),
        hp_override=as_override(hp_override), od_override=as_override(od_override),
    )
    stars, event_times, vals = _mania_object_strains(
        starts[order], ends[order], cols[order], columns, adjusted.clock_rate,
    )
    attrs = ManiaDifficultyAttributes(
        stars=float(stars),
        n_objects=len(starts), n_hold_notes=n_holds, max_combo=max_combo,
        great_hit_window=adjusted.hit_windows.od_great or 0.0,
        good_hit_window=adjusted.hit_windows.od_ok or 0.0,
        is_convert=False, clock_rate=adjusted.clock_rate,
        ar=adjusted.ar, cs=adjusted.cs, hp=adjusted.hp, od=adjusted.od,
    )
    return ManiaObjectStrains(
        time=event_times,
        individual=vals[:, 0],
        overall=vals[:, 1],
        ln_overlap=vals[:, 2],
        jack=vals[:, 3],
        stream=vals[:, 4],
        chord=vals[:, 5],
        ln_density=vals[:, 6],
        hand_imbalance=vals[:, 7],
        attributes=attrs,
    )
