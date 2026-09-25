"""Compiled native mania strain calculation."""

from __future__ import annotations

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
