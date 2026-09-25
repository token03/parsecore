"""Compiled taiko preprocessing, evaluators and skill aggregation.

These kernels mirror ``taiko/skills.py`` over flat arrays: every mono streak,
alternating pattern, repeating pattern and rhythm grouping is a contiguous
index range, so the object graph collapses to start/length arrays.
"""

from __future__ import annotations

import math
from typing import Any

from ..taiko.skills import (
    COLOR_SKILL_MULTIPLIER,
    DECAY_WEIGHT,
    READING_SKILL_MULTIPLIER,
    RHYTHM_SKILL_MULTIPLIER,
    STAMINA_SKILL_MULTIPLIER,
)
from .fast import njit, np

_E = math.e
_COMMON_RATIOS = (
    1.0 / 1.0, 2.0 / 1.0, 1.0 / 2.0, 3.0 / 1.0, 1.0 / 3.0,
    3.0 / 2.0, 2.0 / 3.0, 5.0 / 4.0, 4.0 / 5.0,
)
_MARGIN = 5.0
_MAX_REPETITION_INTERVAL = 16
POW_EXPONENTS = np.array([1.5, 1.0 / 1.5, 2.0, 1.0 / 2.0, 0.10]) if np is not None else None

if njit is not None:

    @njit(cache=True)
    def _py_sum(values: Any, count: int) -> float:
        """CPython 3.12 ``sum`` over floats (Neumaier compensated)."""
        total = 0.0
        c = 0.0
        for k in range(count):
            x = values[k]
            t = total + x
            if abs(total) >= abs(x):
                c += (total - t) + x
            else:
                c += (x - t) + total
            total = t
        if c != 0.0 and math.isfinite(c):
            total += c
        return total

    @njit(cache=True)
    def _logistic(x: float, midpoint_offset: float, multiplier: float) -> float:
        return 1.0 / (1.0 + math.exp(multiplier * (midpoint_offset - x)))

    @njit(cache=True)
    def _reverse_lerp(value: float, start: float, end: float) -> float:
        if end == start:
            return 0.0
        return max(0.0, min(1.0, (value - start) / (end - start)))

    @njit(cache=True)
    def _bell_curve(x: float, mean: float, width: float) -> float:
        return 1.0 * math.exp(_E * -(((x - mean) * (x - mean)) / (width * width)))

    @njit(cache=True)
    def _ratio_difficulty(ratio: float) -> float:
        if math.isnan(ratio) or math.isinf(ratio) or ratio == 0.0 or abs(ratio) < 1e-300:
            ratio = 0.0
        difficulty = 0.0
        for i in range(1, 9):
            difficulty += -1.0 * (math.cos(float(i) * math.pi * ratio) ** 4.0)
        difficulty += 8.0 / (1.0 + ratio)
        difficulty += _bell_curve(ratio, 1.0, 0.5)
        difficulty -= _bell_curve(ratio, 1.0, 0.3)
        difficulty = max(difficulty, 0.0)
        difficulty /= math.sqrt(8.0)
        return difficulty

    @njit(cache=True)
    def _group_by_interval(values: Any, n: int) -> tuple[Any, Any, int]:
        """Mirror ``_group_by_interval``; groups are contiguous (start, length)."""
        starts = np.empty(max(n, 1), dtype=np.int64)
        lengths = np.empty(max(n, 1), dtype=np.int64)
        count = 0
        i = 0
        while i < n:
            first = i
            i += 1
            broke = False
            while i < n - 1:
                if not abs(values[i] - values[i + 1]) <= _MARGIN:
                    if values[i + 1] > values[i] + _MARGIN:
                        i += 1
                    broke = True
                    break
                i += 1
            if not broke and n > 2 and i < n and abs(values[n - 1] - values[n - 2]) <= _MARGIN:
                i += 1
            starts[count] = first
            lengths[count] = i - first
            count += 1
        return starts, lengths, count

    @njit(cache=True)
    def _pattern_repeats(a: int, b: int, pattern_start: Any, pattern_len: Any,
                         streak_start: Any, streak_len: Any, hit_type: Any) -> bool:
        sa = pattern_start[a]
        sb = pattern_start[b]
        if streak_len[sa] != streak_len[sb] or pattern_len[a] != pattern_len[b]:
            return False
        return hit_type[streak_start[sa]] == hit_type[streak_start[sb]]

    @njit(cache=True)
    def _same_interval(g: int, count: int, hio: Any, has_hio: Any) -> float:
        intervals = np.empty(count, dtype=np.float64)
        found = 0
        curr = g
        for _ in range(count):
            if curr < 0:
                break
            if has_hio[curr]:
                intervals[found] = hio[curr]
                found += 1
            curr -= 1
        if found < count:
            return 1.0
        for i in range(found):
            for j in range(i + 1, found):
                if intervals[j] == 0.0:
                    continue
                if abs(1.0 - intervals[i] / intervals[j]) <= 0.1:
                    return 0.8
        return 1.0

    @njit(cache=True)
    def _repeated_interval_penalty(g: int, glen: int, duration: float, hit_window: float,
                                   hio: Any, has_hio: Any) -> float:
        long_penalty = _same_interval(g, 3, hio, has_hio)
        short_penalty = _same_interval(g, 4, hio, has_hio) if glen < 6 else 1.0
        if hit_window > 0:
            duration_penalty = max(1.0 - duration * 2.0 / hit_window, 0.5)
        else:
            duration_penalty = 0.5
        return min(long_penalty, short_penalty) * duration_penalty

    @njit(cache=True)
    def taiko_prepare(
            raw_start: Any, raw_type: Any, clock_rate: float,
            tp_time: Any, tp_bpm: Any, ep_time: Any, ep_scroll: Any,
            slider_velocity: float, hit_window: float,
    ) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any]:
        """Build per-object strain inputs identical to the reference preprocessing.

        Returns start, delta, effective bpm, is-hit, index-in-mono-streak and the
        stamina, rhythm and colour evaluator values.
        """
        n = max(len(raw_start) - 2, 0)
        start = np.empty(n, dtype=np.float64)
        delta = np.empty(n, dtype=np.float64)
        bpm = np.empty(n, dtype=np.float64)
        ratio = np.empty(n, dtype=np.float64)
        hit_type = np.empty(n, dtype=np.int64)
        is_hit = np.empty(n, dtype=np.bool_)
        note_idx = np.zeros(n, dtype=np.int64)
        mono_idx = np.zeros(n, dtype=np.int64)
        notes = np.empty(n, dtype=np.int64)
        centers = np.empty(n, dtype=np.int64)
        rims = np.empty(n, dtype=np.int64)
        note_count = 0
        center_count = 0
        rim_count = 0
        timing_idx = -1
        effect_idx = -1
        prev_delta = 0.0

        for i in range(n):
            curr = raw_start[i + 2]
            d = (curr - raw_start[i + 1]) / clock_rate
            delta[i] = d
            kind = raw_type[i + 2]
            hit_type[i] = kind
            is_hit[i] = kind != 2
            if kind == 0:
                note_idx[i] = note_count
                mono_idx[i] = center_count
                notes[note_count] = i
                centers[center_count] = i
                note_count += 1
                center_count += 1
            elif kind == 1:
                note_idx[i] = note_count
                mono_idx[i] = rim_count
                notes[note_count] = i
                rims[rim_count] = i
                note_count += 1
                rim_count += 1
            s = curr / clock_rate
            start[i] = s
            normalized = s * clock_rate
            while timing_idx + 1 < len(tp_time) and tp_time[timing_idx + 1] <= normalized:
                timing_idx += 1
            curr_bpm = tp_bpm[max(timing_idx, 0)] if len(tp_time) > 0 else 60.0
            while effect_idx + 1 < len(ep_time) and ep_time[effect_idx + 1] <= normalized:
                effect_idx += 1
            scroll = ep_scroll[effect_idx] if effect_idx >= 0 else 1.0
            bpm[i] = curr_bpm * (slider_velocity * scroll * clock_rate)
            if i == 0:
                ratio[i] = 1.0
            else:
                actual = d / prev_delta if prev_delta != 0.0 else 1.0
                best = _COMMON_RATIOS[0]
                best_dist = abs(best - actual)
                for r in _COMMON_RATIOS[1:]:
                    dist = abs(r - actual)
                    if dist < best_dist:
                        best = r
                        best_dist = dist
                ratio[i] = best
            prev_delta = d

        # Colour hierarchy: mono streaks -> alternating patterns -> repeating patterns.
        streak_of = np.zeros(n, dtype=np.int64)
        streak_start = np.empty(max(n, 1), dtype=np.int64)
        streak_len = np.zeros(max(n, 1), dtype=np.int64)
        streaks = 0
        if n > 0:
            streak_start[0] = 0
            streak_len[0] = 1
            streaks = 1
            for i in range(1, n):
                target = note_idx[i] - 1
                same = is_hit[i] and 0 <= target < note_count and hit_type[notes[target]] == hit_type[i]
                if not same:
                    streak_start[streaks] = i
                    streak_len[streaks] = 0
                    streaks += 1
                streak_len[streaks - 1] += 1
                streak_of[i] = streaks - 1

        mono = np.empty(n, dtype=np.int32)
        for i in range(n):
            mono[i] = i - streak_start[streak_of[i]]

        pattern_of_streak = np.zeros(max(streaks, 1), dtype=np.int64)
        streak_in_pattern = np.zeros(max(streaks, 1), dtype=np.int64)
        pattern_start = np.empty(max(streaks, 1), dtype=np.int64)
        pattern_len = np.zeros(max(streaks, 1), dtype=np.int64)
        patterns = 0
        for s in range(streaks):
            if s == 0 or streak_len[s] != streak_len[s - 1]:
                pattern_start[patterns] = s
                pattern_len[patterns] = 0
                patterns += 1
            pattern_of_streak[s] = patterns - 1
            streak_in_pattern[s] = pattern_len[patterns - 1]
            pattern_len[patterns - 1] += 1

        rep_of_pattern = np.zeros(max(patterns, 1), dtype=np.int64)
        pattern_in_rep = np.zeros(max(patterns, 1), dtype=np.int64)
        rep_start = np.empty(max(patterns, 1), dtype=np.int64)
        rep_len = np.zeros(max(patterns, 1), dtype=np.int64)
        reps = 0
        p = 0
        while p < patterns:
            rep_start[reps] = p
            take = 0
            if patterns - p > 2 and _pattern_repeats(
                    p, p + 2, pattern_start, pattern_len, streak_start, streak_len, hit_type):
                while patterns - (p + take) > 2 and _pattern_repeats(
                        p + take, p + take + 2, pattern_start, pattern_len,
                        streak_start, streak_len, hit_type):
                    take += 1
                take += min(2, patterns - (p + take))
            else:
                take = 1
            for k in range(take):
                rep_of_pattern[p + k] = reps
                pattern_in_rep[p + k] = k
            rep_len[reps] = take
            reps += 1
            p += take

        rep_interval = np.empty(max(reps, 1), dtype=np.int64)
        for r in range(reps):
            rep_interval[r] = _MAX_REPETITION_INTERVAL + 1
            if r == 0:
                continue
            other = r - 1
            interval = 1
            while interval < _MAX_REPETITION_INTERVAL:
                repeats = rep_len[r] == rep_len[other]
                if repeats:
                    for k in range(min(2, rep_len[r])):
                        a = pattern_start[rep_start[r] + k]
                        b = pattern_start[rep_start[other] + k]
                        if streak_len[a] != streak_len[b]:
                            repeats = False
                            break
                if repeats:
                    rep_interval[r] = min(interval, _MAX_REPETITION_INTERVAL)
                    break
                if other == 0:
                    break
                other -= 1
                interval += 1

        # Rhythm groupings over hit notes.
        note_delta = np.empty(max(note_count, 1), dtype=np.float64)
        for k in range(note_count):
            note_delta[k] = delta[notes[k]]
        group_start, group_len, groups = _group_by_interval(note_delta, note_count)
        hio = np.zeros(max(groups, 1), dtype=np.float64)
        has_hio = np.zeros(max(groups, 1), dtype=np.bool_)
        hio_ratio = np.ones(max(groups, 1), dtype=np.float64)
        group_interval = np.empty(max(groups, 1), dtype=np.float64)
        for g in range(groups):
            first = group_start[g]
            length = group_len[g]
            if length > 1:
                values = np.sort(note_delta[first:first + length])
                target = note_delta[first + 1]
                k = 0
                median = target
                while k < length:
                    lo = k
                    anchor = values[k]
                    last_value = anchor
                    width = 1
                    k += 1
                    while k < length:
                        v = values[k]
                        if v == last_value:
                            k += 1
                            continue
                        if abs(v - anchor) <= _MARGIN:
                            width += 1
                            last_value = v
                            k += 1
                        else:
                            break
                    if anchor <= target <= last_value:
                        distinct = np.empty(width, dtype=np.float64)
                        distinct[0] = values[lo]
                        filled = 1
                        for m in range(lo + 1, k):
                            if values[m] != distinct[filled - 1]:
                                distinct[filled] = values[m]
                                filled += 1
                        mid = width // 2
                        median = distinct[mid] if width % 2 == 1 else (distinct[mid - 1] + distinct[mid]) / 2.0
                        break
                modal = np.rint(median)
                if g > 0 and has_hio[g - 1] and abs(modal - hio[g - 1]) <= _MARGIN:
                    hio[g] = hio[g - 1]
                else:
                    hio[g] = modal
                has_hio[g] = True
            if g > 0 and has_hio[g - 1] and has_hio[g]:
                hio_ratio[g] = math.inf if hio[g - 1] == 0.0 else hio[g] / hio[g - 1]
            if g > 0:
                gap = start[notes[first]] - start[notes[group_start[g - 1]]]
                group_interval[g] = 0.0 if abs(gap) <= _MARGIN else gap
            else:
                group_interval[g] = math.inf

        pattern_group_start, pattern_group_len, pattern_groups = _group_by_interval(group_interval, groups)
        pattern_first_group = np.zeros(max(groups, 1), dtype=np.bool_)
        pattern_ratio = np.ones(max(groups, 1), dtype=np.float64)
        prev_group_interval = 0.0
        for pg in range(pattern_groups):
            first = pattern_group_start[pg]
            curr_interval = group_interval[first + 1] if pattern_group_len[pg] > 1 else group_interval[first]
            pattern_first_group[first] = True
            if pg > 0 and prev_group_interval != 0.0:
                pattern_ratio[first] = curr_interval / prev_group_interval
            prev_group_interval = curr_interval

        rhythm = np.zeros(n, dtype=np.float64)
        for g in range(groups):
            first = group_start[g]
            length = group_len[g]
            obj = notes[first]
            duration = start[notes[first + length - 1]] - start[obj]
            penalty = _repeated_interval_penalty(g, length, duration, hit_window, hio, has_hio)
            inner = _ratio_difficulty(hio_ratio[g]) * penalty
            if g > 0 and has_hio[g - 1] and length > 1:
                duration_diff = duration - hio[g - 1] * length
                if duration_diff > 0.0:
                    inner *= _logistic(duration_diff / hit_window, 0.7, 1.0)
            inner *= _logistic(duration / hit_window, 0.6, 1.0)
            same_rhythm = 0.0 + 10.0 * inner ** 0.75
            if g > 0:
                prev_first = group_start[g - 1]
                gap_interval = delta[notes[prev_first]]
                rhythm_interval = hio[g - 1] if has_hio[g - 1] else gap_interval
                gap_factor = _logistic(gap_interval / max(rhythm_interval, 1.0), 1.75, 20.0)
                length_factor = _reverse_lerp(float(group_len[g - 1]), 8.0, 2.0)
                gap_penalty = 1.0 - 0.75 * gap_factor * length_factor
            else:
                gap_penalty = 1.0
            same_pattern = 0.0
            if pattern_first_group[g]:
                same_pattern += 1.15 * _ratio_difficulty(pattern_ratio[g])
            rhythm[obj] = 0.0 + max(same_rhythm, same_pattern) * penalty * gap_penalty

        # Colour and stamina evaluators.
        color = np.zeros(n, dtype=np.float64)
        stamina = np.zeros(n, dtype=np.float64)
        recent = np.empty(2, dtype=np.float64)
        for i in range(n):
            s = streak_of[i]
            first = streak_start[s]
            if first == i:
                pa = pattern_of_streak[s]
                r = rep_of_pattern[pa]
                rep_eval = 2.0 * (1.0 - 1.0 / (1.0 + math.exp(_E * float(rep_interval[r]) - 2.0 * _E)))
                alt_eval = 1.0 / (1.0 + math.exp(_E * float(pattern_in_rep[pa]) - 2.0 * _E)) * rep_eval
                difficulty = 0.0
                difficulty += 1.0 / (1.0 + math.exp(_E * float(streak_in_pattern[s]) - 2.0 * _E)) * alt_eval * 0.5
                if streak_start[pattern_start[pa]] == i:
                    difficulty += alt_eval
                    if pattern_start[rep_start[r]] == s:
                        difficulty += rep_eval
                consistent = 0
                total = 0.0
                recent_count = 0
                if i >= 2:
                    current_ratio = ratio[i]
                    previous_ratio = ratio[i - 2]
                    recent[recent_count] = current_ratio
                    recent_count += 1
                    broke = False
                    if previous_ratio != 0.0 and abs(1.0 - current_ratio / previous_ratio) <= 0.01:
                        consistent += 1
                        total += current_ratio
                        broke = True
                    if not broke and i - 2 > 1:
                        recent[recent_count] = ratio[i - 2]
                        recent_count += 1
                        if ratio[i - 2] != 0.0 and abs(1.0 - ratio[i - 2] / ratio[i - 2]) <= 0.01:
                            consistent += 1
                            total += ratio[i - 2]
                if consistent > 0:
                    difficulty *= 1.0 - total / float(consistent + 1) * 0.8
                elif recent_count > 1:
                    avg = _py_sum(recent, recent_count) / recent_count
                    max_dev = 0.0
                    for k in range(recent_count):
                        max_dev = max(max_dev, abs(recent[k] - avg))
                    t = _reverse_lerp(max_dev, 0.0, 1.0)
                    difficulty *= 0.7 + 0.3 * (t * t * t * (t * (6.0 * t - 15.0) + 10.0))
                color[i] = difficulty

            if not is_hit[i]:
                continue
            fingers = 8
            target = note_idx[first] - 1
            if 0 <= target < note_count and start[i] - start[notes[target]] < 300.0:
                fingers = 2
            else:
                target = note_idx[first + streak_len[s] - 1] + 1
                if 0 <= target < note_count and start[notes[target]] - start[i] < 300.0:
                    fingers = 2
            strain = 0.5
            if i >= 2:
                target = mono_idx[i] - fingers
                prev_mono = -1
                if hit_type[i] == 0 and 0 <= target < center_count:
                    prev_mono = centers[target]
                elif hit_type[i] == 1 and 0 <= target < rim_count:
                    prev_mono = rims[target]
                if prev_mono >= 0:
                    strain += (
                        20.0 / max(start[i] - start[prev_mono], 1.0)
                        + 0.5 * (20.0 / max(start[i] - start[i - 2], 1.0))
                    )
            stamina[i] = strain

        return start, delta, bpm, is_hit, mono, stamina, rhythm, color

    @njit(cache=True)
    def _difficulty_value(peaks: Any) -> float:
        filtered = np.sort(peaks[peaks > 0.0])[::-1]
        difficulty = 0.0
        weight = 1.0
        for strain in filtered:
            difficulty += strain * weight
            weight *= DECAY_WEIGHT
        return difficulty

    @njit(cache=True)
    def _combine(values: Any, is_relax: bool, is_convert: bool,
                 pattern_multiplier: float, strain_length_bonus: float, exponents: Any) -> tuple[Any, int]:
        out = np.empty(len(values), dtype=np.float64)
        count = 0
        color_multiplier = 0.0 if is_relax else COLOR_SKILL_MULTIPLIER
        for i in range(len(values)):
            r = values[i, 0] * RHYTHM_SKILL_MULTIPLIER * pattern_multiplier
            c = values[i, 2] * color_multiplier
            rd = values[i, 1] * READING_SKILL_MULTIPLIER
            s = values[i, 3] * STAMINA_SKILL_MULTIPLIER * strain_length_bonus
            s /= 1.5 if (is_convert or is_relax) else 1.0
            inner = 0.0
            inner += c ** exponents[0]
            inner += s ** exponents[0]
            total = 0.0
            total += (inner ** exponents[1]) ** exponents[2]
            total += r ** exponents[2]
            total += rd ** exponents[2]
            peak = total ** exponents[3]
            if peak > 0.0:
                out[count] = peak
                count += 1
        return out, count

    @njit(cache=True)
    def taiko_evaluate(values: Any, peaks: Any, is_convert: bool, is_relax: bool, exponents: Any) -> tuple[
            float, float, float, float, float, float, float, float]:
        """Mirror ``eval_skills`` given object strains and section peaks (column order
        rhythm, reading, colour, stamina, single-colour stamina).

        ``exponents`` must be ``POW_EXPONENTS`` passed at runtime: with constant
        exponents LLVM rewrites ``pow(x, 2.0)`` and ``pow(x, 0.5)``, which is not
        bit-identical to the libm ``pow`` the reference uses.
        """
        section = peaks[1:]
        rhythm_skill = _difficulty_value(section[:, 0].copy()) * RHYTHM_SKILL_MULTIPLIER
        reading_skill = _difficulty_value(section[:, 1].copy()) * READING_SKILL_MULTIPLIER
        color_skill = _difficulty_value(section[:, 2].copy()) * COLOR_SKILL_MULTIPLIER
        stamina_value = _difficulty_value(section[:, 3].copy())
        stamina_skill = stamina_value * STAMINA_SKILL_MULTIPLIER
        mono_rating = _difficulty_value(section[:, 4].copy()) * STAMINA_SKILL_MULTIPLIER
        if abs(stamina_skill) >= 1e-12:
            msr = mono_rating / stamina_skill
            mono_factor = msr * msr * msr * msr * msr
        else:
            mono_factor = 1.0

        n = len(values)
        difficult_strains = 0.0
        if n > 0:
            top = stamina_value / 10.0
            if abs(top) <= 1e-12:
                difficult_strains = float(n)
            else:
                for i in range(n):
                    difficult_strains += 1.1 / (1.0 + math.exp(-10.0 * (values[i, 3] / top - 0.88)))

        product = stamina_skill * color_skill
        pattern_multiplier = product ** exponents[4] if product > 0 else 0.0
        strain_length_bonus = 1.0 + 0.15 * _reverse_lerp(difficult_strains, 1000.0, 1555.0)

        object_peaks, object_count = _combine(values, is_relax, is_convert, pattern_multiplier, strain_length_bonus, exponents)
        section_peaks, section_count = _combine(section, is_relax, is_convert, pattern_multiplier, strain_length_bonus, exponents)
        combined = 0.0
        consistency = 0.0
        if section_count > 0:
            weight = 1.0
            for strain in np.sort(section_peaks[:section_count])[::-1]:
                combined += strain * weight
                weight *= DECAY_WEIGHT
            if object_count > 0:
                total = _py_sum(object_peaks, object_count)
                take = min(1 + object_count // 20, object_count)
                ordered = np.sort(object_peaks[:object_count])[::-1]
                top_avg = _py_sum(ordered, take) / take
                if top_avg != 0.0:
                    consistency = total / (top_avg * object_count)
            else:
                combined = 0.0
        stars = combined * 1.4
        if stars >= 0.0:
            stars = 10.43 * math.log(stars / 8.0 + 1.0)
        total_skill = rhythm_skill + reading_skill + color_skill + stamina_skill
        skill_rating = stars / total_skill if total_skill > 0 else 0.0
        color_difficulty = color_skill * skill_rating
        stamina_difficulty = stamina_skill * skill_rating
        return (
            rhythm_skill * skill_rating, reading_skill * skill_rating,
            color_difficulty, stamina_difficulty, mono_factor,
            color_difficulty + stamina_difficulty, consistency, stars,
        )
