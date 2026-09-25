"""Compiled exact-or-fail scanning of ``.osu`` bytes.

Numbers are only accepted when they can be decoded bit-identically to Python's
``float``/``int``: plain decimals whose significand fits in 53 bits and which
have at most 22 fractional digits are exact under Clinger's fast path (one
correctly rounded division of two exactly representable values). Anything
else makes the caller fall back to the Python parser.
"""

from __future__ import annotations

from typing import Any

from .fast import njit, np

SECTION_OTHER = 0
SECTION_DIFFICULTY = 1
SECTION_TIMING = 2
SECTION_OBJECTS = 3
SECTION_GENERAL = 4

if njit is not None:
    _POW10 = np.array([10.0 ** k for k in range(23)])
    _MAX_EXACT = 1 << 53

    @njit(cache=True, inline="always")
    def is_space(c: int) -> bool:
        return c == 32 or 9 <= c <= 13

    @njit(cache=True)
    def trim(buf: Any, a: int, b: int) -> tuple[int, int]:
        while a < b and is_space(buf[a]):
            a += 1
        while b > a and is_space(buf[b - 1]):
            b -= 1
        return a, b

    @njit(cache=True)
    def parse_float(buf: Any, a: int, b: int) -> tuple[bool, float]:
        """Parse ``float(buf[a:b])`` exactly, or report failure."""
        a, b = trim(buf, a, b)
        if a >= b:
            return False, 0.0
        negative = False
        if buf[a] == 45 or buf[a] == 43:
            negative = buf[a] == 45
            a += 1
        mantissa = 0
        fraction = 0
        digits = 0
        dot = False
        for i in range(a, b):
            c = buf[i]
            if 48 <= c <= 57:
                mantissa = mantissa * 10 + (c - 48)
                if mantissa >= _MAX_EXACT:
                    return False, 0.0
                digits += 1
                if dot:
                    fraction += 1
            elif c == 46 and not dot:
                dot = True
            else:
                return False, 0.0
        if digits == 0 or fraction > 22:
            return False, 0.0
        value = float(mantissa)
        if fraction:
            value /= _POW10[fraction]
        return True, -value if negative else value

    @njit(cache=True)
    def _is_long_decimal(buf: Any, a: int, b: int) -> bool:
        """Whether ``buf[a:b]`` is a plain decimal that ``parse_float`` rejects only
        for its length."""
        if a < b and (buf[a] == 45 or buf[a] == 43):
            a += 1
        digits = 0
        dot = False
        for i in range(a, b):
            c = buf[i]
            if 48 <= c <= 57:
                digits += 1
            elif c == 46 and not dot:
                dot = True
            else:
                return False
        return digits > 15

    @njit(cache=True)
    def long_decimals(buf: Any, lines: Any, sections: Any, count: int) -> Any:
        """Trimmed ``(start, end)`` of long plain decimals in timing/object lines,
        split on ``,`` and ``:``, in increasing order."""
        out = np.empty((16, 2), dtype=np.int64)
        found = 0
        for line in range(count):
            if sections[line] != SECTION_TIMING and sections[line] != SECTION_OBJECTS:
                continue
            a = lines[line, 0]
            b = lines[line, 1]
            begin = a
            for k in range(a, b + 1):
                if k == b or buf[k] == 44 or buf[k] == 58 or buf[k] == 124:
                    c, d = trim(buf, begin, k)
                    if d - c >= 16 and _is_long_decimal(buf, c, d):
                        if found == len(out):
                            out = np.concatenate((out, np.empty_like(out)))
                        out[found, 0] = c
                        out[found, 1] = d
                        found += 1
                    begin = k + 1
        return out[:found]

    @njit(cache=True)
    def parse_float_ex(buf: Any, a: int, b: int, table_pos: Any, table_val: Any) -> tuple[bool, float]:
        """``parse_float`` that also accepts decimals pre-parsed by Python's ``float``
        (``table_pos`` holds their trimmed start/end, sorted)."""
        ok, value = parse_float(buf, a, b)
        if ok or len(table_val) == 0:
            return ok, value
        a, b = trim(buf, a, b)
        i = np.searchsorted(table_pos[:, 0], a)
        if i < len(table_val) and table_pos[i, 0] == a and table_pos[i, 1] == b:
            return True, table_val[i]
        return False, 0.0

    @njit(cache=True)
    def parse_int(buf: Any, a: int, b: int) -> tuple[bool, int]:
        """Parse ``int(buf[a:b])`` for plain decimal integers, or report failure."""
        a, b = trim(buf, a, b)
        if a >= b:
            return False, 0
        negative = False
        if buf[a] == 45 or buf[a] == 43:
            negative = buf[a] == 45
            a += 1
        if a >= b or b - a > 18:
            return False, 0
        value = 0
        for i in range(a, b):
            c = buf[i]
            if not 48 <= c <= 57:
                return False, 0
            value = value * 10 + (c - 48)
        return True, -value if negative else value

    @njit(cache=True)
    def split_fields(buf: Any, a: int, b: int, bounds: Any) -> int:
        """Fill ``bounds`` with ``(start, end)`` of comma-separated fields; return the
        field count (which may exceed ``len(bounds)``)."""
        count = 0
        start = a
        for i in range(a, b + 1):
            if i == b or buf[i] == 44:
                if count < len(bounds):
                    bounds[count, 0] = start
                    bounds[count, 1] = i
                count += 1
                start = i + 1
        return count

    @njit(cache=True)
    def _matches(buf: Any, a: int, b: int, name: Any) -> bool:
        if b - a != len(name):
            return False
        for k in range(len(name)):
            if buf[a + k] != name[k]:
                return False
        return True

    @njit(cache=True)
    def scan_lines(buf: Any, names: Any, name_bounds: Any) -> tuple[Any, Any, int]:
        """Split into stripped, non-empty, non-comment lines with a section id.

        ``names`` holds the section headers matching ``SECTION_DIFFICULTY``..
        (concatenated, delimited by ``name_bounds``). Returns an ``(n, 2)`` array of
        line bounds, their section ids and the line count; a count of ``-1`` means
        a recognised section appeared twice.
        """
        upper = 1
        for c in buf:
            if c == 10 or c == 13:
                upper += 1
        lines = np.empty((upper, 2), dtype=np.int64)
        sections = np.empty(upper, dtype=np.int8)
        seen = np.zeros(len(name_bounds) + 1, dtype=np.bool_)
        section = SECTION_OTHER
        count = 0
        pos = 0
        n = len(buf)
        while pos < n:
            end = pos
            while end < n and buf[end] != 10 and buf[end] != 13:
                end += 1
            a, b = trim(buf, pos, end)
            if end < n and buf[end] == 13 and end + 1 < n and buf[end + 1] == 10:
                end += 1
            pos = end + 1
            if a >= b or (b - a >= 2 and buf[a] == 47 and buf[a + 1] == 47):
                continue
            if buf[a] == 91 and buf[b - 1] == 93:
                section = SECTION_OTHER
                for k in range(len(name_bounds)):
                    if _matches(buf, a, b, names[name_bounds[k, 0]:name_bounds[k, 1]]):
                        section = k + 1
                        if seen[section]:
                            return lines, sections, -1
                        seen[section] = True
                        break
                continue
            lines[count, 0] = a
            lines[count, 1] = b
            sections[count] = section
            count += 1
        return lines, sections, count


def section_names() -> tuple[Any, Any]:
    """Return the header bytes and bounds for ``scan_lines``."""
    headers = (b"[Difficulty]", b"[TimingPoints]", b"[HitObjects]", b"[General]")
    bounds = np.empty((len(headers), 2), dtype=np.int64)
    offset = 0
    for k, header in enumerate(headers):
        bounds[k] = offset, offset + len(header)
        offset += len(header)
    return np.frombuffer(b"".join(headers), dtype=np.uint8), bounds


if njit is not None:

    @njit(cache=True)
    def _isclose(a: float, b: float) -> bool:
        return a == b or abs(a - b) <= 1e-9 * max(abs(a), abs(b))

    @njit(cache=True)
    def scan_taiko(buf: Any, lines: Any, sections: Any, count: int, max_objects: int, table_pos: Any, table_val: Any) -> tuple[
            bool, Any, Any, int, Any, Any, int, Any, Any, int]:
        """Mirror the native taiko branch of ``prepare_native_bytes``.

        Returns ``ok`` followed by object times/types, timing-point times/beat
        lengths and effect-point times/scroll speeds (each with its length). Any
        input the Python parser might treat differently yields ``ok=False``.
        """
        fields = np.empty((8, 2), dtype=np.int64)
        obj_time = np.empty(count, dtype=np.float64)
        obj_type = np.empty(count, dtype=np.int64)
        tp_time = np.empty(count, dtype=np.float64)
        tp_beat = np.empty(count, dtype=np.float64)
        ep_time = np.empty(count, dtype=np.float64)
        ep_kiai = np.empty(count, dtype=np.bool_)
        ep_scroll = np.empty(count, dtype=np.float64)
        objects = 0
        timings = 0
        effects = 0

        has_pending = False
        pending_time = 0.0
        has_timing = False
        pending_beat = 0.0
        has_effect = False
        pending_kiai = False
        pending_scroll = 1.0
        last_kiai = False
        last_scroll = 1.0
        failed = (False, obj_time, obj_type, 0, tp_time, tp_beat, 0, ep_time, ep_scroll, 0)

        for line in range(count + 1):
            flush = line == count or (sections[line] == SECTION_TIMING and has_pending)
            if line < count and sections[line] == SECTION_TIMING:
                a = lines[line, 0]
                b = lines[line, 1]
                for k in range(a, b - 1):
                    if buf[k] == 47 and buf[k + 1] == 47:
                        b = k
                        break
                parts = split_fields(buf, a, b, fields)
                if parts < 2:
                    return failed
                ok, time = parse_float_ex(buf, fields[0, 0], fields[0, 1], table_pos, table_val)
                ok2, beat = parse_float_ex(buf, fields[1, 0], fields[1, 1], table_pos, table_val)
                if not ok or not ok2 or abs(time) > 2147483647 or abs(beat) > 2147483647:
                    return failed
                if has_pending and time < pending_time:
                    return failed
                flush = has_pending and time != pending_time
            elif line < count:
                flush = False

            if flush and has_pending:
                if has_timing:
                    tp_time[timings] = pending_time
                    tp_beat[timings] = max(6.0, min(60000.0, pending_beat))
                    timings += 1
                if has_effect and (last_kiai != pending_kiai or abs(last_scroll - pending_scroll) >= 1e-7):
                    last_kiai = pending_kiai
                    last_scroll = pending_scroll
                    if effects == 0 or not (
                            ep_kiai[effects - 1] == pending_kiai and _isclose(pending_scroll, ep_scroll[effects - 1])):
                        ep_time[effects] = pending_time
                        ep_kiai[effects] = pending_kiai
                        ep_scroll[effects] = pending_scroll
                        effects += 1
                has_timing = False
                has_effect = False
            if line == count:
                break

            if sections[line] == SECTION_TIMING:
                has_pending = True
                pending_time = time
                red = True
                if parts > 6:
                    c, d = trim(buf, fields[6, 0], fields[6, 1])
                    red = c < d and buf[c] == 49
                flags = 0
                if parts > 7:
                    c, d = trim(buf, fields[7, 0], fields[7, 1])
                    if c < d:
                        ok, flags = parse_int(buf, c, d)
                        if not ok:
                            return failed
                if red:
                    has_timing = True
                    pending_beat = beat
                if not red or not has_effect:
                    has_effect = True
                    pending_kiai = (flags & 1) != 0
                    speed = 100.0 / -beat if beat < 0.0 else 1.0
                    pending_scroll = max(0.01, min(10.0, speed))
            elif sections[line] == SECTION_OBJECTS:
                if max_objects >= 0 and objects >= max_objects:
                    continue
                parts = split_fields(buf, lines[line, 0], lines[line, 1], fields)
                if parts < 5:
                    continue
                ok, time = parse_float_ex(buf, fields[2, 0], fields[2, 1], table_pos, table_val)
                ok2, flags = parse_int(buf, fields[3, 0], fields[3, 1])
                ok3, sound = parse_int(buf, fields[4, 0], fields[4, 1])
                if not ok or not ok2 or not ok3:
                    return failed
                obj_time[objects] = time
                if not ((flags & 1) != 0 or (flags & (2 | 8 | 128)) == 0):
                    obj_type[objects] = 2
                elif (sound | 1) & (8 | 2):
                    obj_type[objects] = 1
                else:
                    obj_type[objects] = 0
                objects += 1

        return True, obj_time, obj_type, objects, tp_time, tp_beat, timings, ep_time, ep_scroll, effects


_MAX_PARSE_VALUE = 2147483647

if njit is not None:

    @njit(cache=True)
    def find_version(buf: Any, lines: Any, count: int, default: int) -> tuple[bool, int]:
        """Mirror the ``osu file format v`` handling (the last such line wins)."""
        prefix = b"osu file format v"
        version = default
        for line in range(count):
            a = lines[line, 0]
            b = lines[line, 1]
            if b - a < len(prefix):
                continue
            matched = True
            for k in range(len(prefix)):
                if buf[a + k] != prefix[k]:
                    matched = False
                    break
            if not matched:
                continue
            v = b - 1
            while buf[v] != 118:
                v -= 1
            ok, version = parse_int(buf, v + 1, b)
            if not ok:
                return False, 0
        return True, version

    @njit(cache=True, inline="always")
    def _f32(value: float) -> float:
        return np.float64(np.float32(value))

    @njit(cache=True, inline="always")
    def _is_alpha(c: int) -> bool:
        return 65 <= c <= 90 or 97 <= c <= 122

    @njit(cache=True)
    def _path_type(buf: Any, a: int, b: int) -> int:
        """``PathType.new_from_str`` mapped to the ``fast_catch_kernels`` codes."""
        if a >= b:
            return 3
        c = buf[a]
        if c == 66 or c == 98:
            return 2
        if c == 76 or c == 108:
            return 0
        if c == 80 or c == 112:
            return 1
        return 3

    @njit(cache=True)
    def _read_point(buf: Any, a: int, b: int, ox: float, oy: float) -> tuple[bool, float, float]:
        colon = -1
        second = b
        for k in range(a, b):
            if buf[k] == 58:
                if colon < 0:
                    colon = k
                else:
                    second = k
                    break
        if colon < 0:
            return False, 0.0, 0.0
        ok, x = parse_int(buf, a, colon)
        ok2, y = parse_int(buf, colon + 1, second)
        if not ok or not ok2 or abs(x) > _MAX_PARSE_VALUE or abs(y) > _MAX_PARSE_VALUE:
            return False, 0.0, 0.0
        return True, _f32(_f32(float(x)) - ox), _f32(_f32(float(y)) - oy)

    @njit(cache=True)
    def _convert_points(
            buf: Any, tokens: Any, first_token: int, last_token: int, end_token: int,
            first: bool, ox: float, oy: float,
            cx: Any, cy: Any, ctype: Any, out: int,
    ) -> int:
        """Port of ``convert_points``; appends at ``out`` and returns the new end, or
        ``-1`` where the Python version raises."""
        kind = _path_type(buf, tokens[first_token, 0], tokens[first_token, 1])
        size = (1 if first else 0) + (last_token - first_token - 1) + (1 if end_token >= 0 else 0)
        vx = np.empty(size, dtype=np.float64)
        vy = np.empty(size, dtype=np.float64)
        vt = np.full(size, -1, dtype=np.int64)
        n = 0
        if first:
            vx[0] = 0.0
            vy[0] = 0.0
            n = 1
        for t in range(first_token + 1, last_token):
            ok, x, y = _read_point(buf, tokens[t, 0], tokens[t, 1], ox, oy)
            if not ok:
                return -1
            vx[n] = x
            vy[n] = y
            n += 1
        end_len = 0
        if end_token >= 0:
            ok, x, y = _read_point(buf, tokens[end_token, 0], tokens[end_token, 1], ox, oy)
            if not ok:
                return -1
            vx[n] = x
            vy[n] = y
            n += 1
            end_len = 1
        if kind == 1:
            if n == 3:
                if abs((vy[1] - vy[0]) * (vx[2] - vx[0]) - (vx[1] - vx[0]) * (vy[2] - vy[0])) < 1e-7:
                    kind = 0
            else:
                kind = 2
        if n == 0:
            return -1
        vt[0] = kind
        start = 0
        end = 0
        while True:
            end += 1
            if end >= n - end_len:
                break
            if vx[end] != vx[end - 1] or vy[end] != vy[end - 1]:
                continue
            if kind == 3 and end > 1:
                continue
            if end == n - end_len - 1:
                continue
            vt[end - 1] = kind
            for k in range(start, end):
                cx[out] = vx[k]
                cy[out] = vy[k]
                ctype[out] = vt[k]
                out += 1
            start = end + 1
        if end > start:
            for k in range(start, end):
                cx[out] = vx[k]
                cy[out] = vy[k]
                ctype[out] = vt[k]
                out += 1
        return out

    @njit(cache=True)
    def _convert_path(buf: Any, a: int, b: int, ox: float, oy: float,
                      cx: Any, cy: Any, ctype: Any, out: int) -> int:
        """Port of ``convert_path_str``; returns the new end or ``-1``."""
        pieces = 1
        for k in range(a, b):
            if buf[k] == 124:
                pieces += 1
            elif buf[k] >= 128:
                return -1
        tokens = np.empty((pieces, 2), dtype=np.int64)
        t = 0
        begin = a
        for k in range(a, b + 1):
            if k == b or buf[k] == 124:
                tokens[t, 0] = begin
                tokens[t, 1] = k
                t += 1
                begin = k + 1
        start = 0
        end = 0
        first = True
        while end < pieces:
            end += 1
            if end < pieces and tokens[end, 1] > tokens[end, 0] and _is_alpha(buf[tokens[end, 0]]):
                end_token = end + 1 if end + 1 < pieces else -1
                if end_token >= 0 and tokens[end_token, 1] == tokens[end_token, 0]:
                    end_token = -1
                out = _convert_points(buf, tokens, start, end, end_token, first, ox, oy, cx, cy, ctype, out)
                if out < 0:
                    return -1
                start = end
                first = False
        if end > start:
            out = _convert_points(buf, tokens, start, end, -1, first, ox, oy, cx, cy, ctype, out)
        return out

    @njit(cache=True)
    def scan_catch(buf: Any, lines: Any, sections: Any, count: int, max_objects: int, table_pos: Any, table_val: Any) -> tuple[
            bool, Any, Any, Any, Any, Any, Any, Any, Any, int, Any, Any, Any,
            Any, Any, int, Any, Any, int, Any]:
        """Mirror the catch branch of ``prepare_native_bytes``.

        Returns ``ok``; per-object kind (0 circle, 1 slider, 2 spinner/hold), x, y,
        start, duration, repeats, expected distance (NaN when absent) and control
        point ranges with their count; flat control points; timing-point
        times/beat lengths and difficulty-point times/velocities with counts; and
        ``(object, start, end)`` of slider lengths too long for ``parse_float``,
        which the caller must parse with Python's ``float``.
        """
        fields = np.empty((9, 2), dtype=np.int64)
        kind = np.empty(count, dtype=np.int64)
        ox = np.empty(count, dtype=np.float64)
        oy = np.empty(count, dtype=np.float64)
        start = np.empty(count, dtype=np.float64)
        duration = np.zeros(count, dtype=np.float64)
        repeats = np.zeros(count, dtype=np.int64)
        expected = np.full(count, np.nan)
        ctrl = np.zeros((count, 2), dtype=np.int64)
        capacity = 64
        for line in range(count):
            if sections[line] == SECTION_OBJECTS:
                capacity += lines[line, 1] - lines[line, 0]
        cx = np.empty(capacity, dtype=np.float64)
        cy = np.empty(capacity, dtype=np.float64)
        ctype = np.empty(capacity, dtype=np.int64)
        points = 0
        tp_time = np.empty(count, dtype=np.float64)
        tp_beat = np.empty(count, dtype=np.float64)
        dp_time = np.empty(count, dtype=np.float64)
        dp_sv = np.empty(count, dtype=np.float64)
        deferred = np.empty((count, 3), dtype=np.int64)
        deferrals = 0
        objects = 0
        timings = 0
        difficulties = 0
        failed = (False, kind, ox, oy, start, duration, repeats, expected, ctrl, 0,
                  cx, cy, ctype, tp_time, tp_beat, 0, dp_time, dp_sv, 0, deferred[:0])

        has_pending = False
        pending_time = 0.0
        has_timing = False
        pending_beat = 0.0
        has_difficulty = False
        pending_velocity = 1.0
        last_velocity = 1.0

        for line in range(count + 1):
            flush = line == count
            if line < count and sections[line] == SECTION_TIMING:
                a = lines[line, 0]
                b = lines[line, 1]
                for k in range(a, b - 1):
                    if buf[k] == 47 and buf[k + 1] == 47:
                        b = k
                        break
                parts = split_fields(buf, a, b, fields)
                if parts < 2:
                    return failed
                ok, time = parse_float_ex(buf, fields[0, 0], fields[0, 1], table_pos, table_val)
                ok2, beat = parse_float_ex(buf, fields[1, 0], fields[1, 1], table_pos, table_val)
                if not ok or not ok2 or abs(time) > 2147483647 or abs(beat) > 2147483647:
                    return failed
                if has_pending and time < pending_time:
                    return failed
                flush = has_pending and time != pending_time
                if parts > 7:
                    c, d = trim(buf, fields[7, 0], fields[7, 1])
                    if c < d and not parse_int(buf, c, d)[0]:
                        return failed

            if flush and has_pending:
                if has_timing:
                    tp_time[timings] = pending_time
                    tp_beat[timings] = max(6.0, min(60000.0, pending_beat))
                    timings += 1
                if has_difficulty and abs(last_velocity - pending_velocity) >= 1e-7:
                    last_velocity = pending_velocity
                    sv = max(0.1, min(10.0, pending_velocity))
                    if difficulties == 0 or not (
                            sv == dp_sv[difficulties - 1]
                            or abs(sv - dp_sv[difficulties - 1]) <= 1e-9 * max(abs(sv), abs(dp_sv[difficulties - 1]))):
                        dp_time[difficulties] = pending_time
                        dp_sv[difficulties] = sv
                        difficulties += 1
                has_timing = False
                has_difficulty = False
            if line == count:
                break

            if sections[line] == SECTION_TIMING:
                has_pending = True
                pending_time = time
                red = True
                if parts > 6:
                    c, d = trim(buf, fields[6, 0], fields[6, 1])
                    red = c < d and buf[c] == 49
                if red:
                    has_timing = True
                    pending_beat = beat
                if not red or not has_difficulty:
                    has_difficulty = True
                    speed = 100.0 / -beat if beat < 0.0 else 1.0
                    pending_velocity = max(0.1, min(10.0, speed))
            elif sections[line] == SECTION_OBJECTS:
                if max_objects >= 0 and objects >= max_objects:
                    continue
                parts = split_fields(buf, lines[line, 0], lines[line, 1], fields)
                if parts < 5:
                    continue
                ok, x = parse_int(buf, fields[0, 0], fields[0, 1])
                ok2, y = parse_int(buf, fields[1, 0], fields[1, 1])
                ok3, time = parse_float_ex(buf, fields[2, 0], fields[2, 1], table_pos, table_val)
                ok4, flags = parse_int(buf, fields[3, 0], fields[3, 1])
                ok5, _sound = parse_int(buf, fields[4, 0], fields[4, 1])
                if not (ok and ok2 and ok3 and ok4 and ok5):
                    return failed
                ox[objects] = float(x)
                oy[objects] = float(y)
                start[objects] = time
                if flags & 1:
                    kind[objects] = 0
                elif flags & 8:
                    if parts < 6:
                        return failed
                    ok, end = parse_float_ex(buf, fields[5, 0], fields[5, 1], table_pos, table_val)
                    if not ok:
                        return failed
                    kind[objects] = 2
                    duration[objects] = max(0.0, end - time)
                elif flags & 128:
                    end = time
                    if parts > 5:
                        a = fields[5, 0]
                        b = fields[5, 1]
                        for k in range(a, b):
                            if buf[k] == 58:
                                b = k
                                break
                        ok, end = parse_float_ex(buf, a, b, table_pos, table_val)
                        if not ok:
                            return failed
                    kind[objects] = 2
                    duration[objects] = max(0.0, end - time)
                elif flags & 2:
                    if parts < 7:
                        return failed
                    ok, span = parse_int(buf, fields[6, 0], fields[6, 1])
                    if not ok:
                        return failed
                    kind[objects] = 1
                    repeats[objects] = max(0, span - 1)
                    if parts > 7:
                        ok, dist = parse_float_ex(buf, fields[7, 0], fields[7, 1], table_pos, table_val)
                        if ok:
                            expected[objects] = dist
                        else:
                            deferred[deferrals, 0] = objects
                            deferred[deferrals, 1] = fields[7, 0]
                            deferred[deferrals, 2] = fields[7, 1]
                            deferrals += 1
                    ctrl[objects, 0] = points
                    points = _convert_path(
                        buf, fields[5, 0], fields[5, 1], _f32(float(x)), _f32(float(y)),
                        cx, cy, ctype, points,
                    )
                    if points < 0:
                        return failed
                    ctrl[objects, 1] = points
                else:
                    kind[objects] = 0
                objects += 1

        return (True, kind, ox, oy, start, duration, repeats, expected, ctrl, objects,
                cx, cy, ctype, tp_time, tp_beat, timings, dp_time, dp_sv, difficulties,
                deferred[:deferrals])


# ``osu/fast.py`` path codes (distinct from ``fast_catch_kernels``).
_OSU_CATMULL = 0
_OSU_BEZIER = 1
_OSU_LINEAR = 2
_OSU_PERFECT = 3
_OSU_MAX_COORDINATE = 10_000_000.0
_OSU_MAX_TIME = 1_000_000_000.0
_OSU_MAX_REPEATS = 4096
_VERSION_PREFIX = b"osu file format v"

if njit is not None:

    @njit(cache=True)
    def _starts_with(buf: Any, a: int, b: int, prefix: Any) -> bool:
        if b - a < len(prefix):
            return False
        for k in range(len(prefix)):
            if buf[a + k] != prefix[k]:
                return False
        return True

    @njit(cache=True)
    def _osu_point(buf: Any, a: int, b: int, ox: float, oy: float) -> tuple[bool, float, float]:
        """``_path_point``: ``x`` before the first colon, ``y`` is the whole rest."""
        colon = -1
        for k in range(a, b):
            if buf[k] == 58:
                colon = k
                break
        if colon < 0:
            return False, 0.0, 0.0
        ok, x = parse_int(buf, a, colon)
        ok2, y = parse_int(buf, colon + 1, b)
        if not ok or not ok2:
            return False, 0.0, 0.0
        px = float(x) - ox
        py = float(y) - oy
        if abs(px) > _OSU_MAX_COORDINATE or abs(py) > _OSU_MAX_COORDINATE:
            return False, 0.0, 0.0
        return True, px, py

    @njit(cache=True)
    def _osu_segment(
            buf: Any, tokens: Any, start: int, end: int, endpoint: int, first: bool,
            ox: float, oy: float, cx: Any, cy: Any, ctype: Any, out: int,
    ) -> int:
        """``_append_path_segment``; returns the new end or ``-1`` where it raises."""
        size = (1 if first else 0) + (end - start - 1) + (1 if endpoint >= 0 else 0)
        if size <= 0:
            return -1
        sx = np.empty(size, dtype=np.float64)
        sy = np.empty(size, dtype=np.float64)
        n = 0
        if first:
            sx[0] = 0.0
            sy[0] = 0.0
            n = 1
        for t in range(start + 1, end):
            ok, x, y = _osu_point(buf, tokens[t, 0], tokens[t, 1], ox, oy)
            if not ok:
                return -1
            sx[n] = x
            sy[n] = y
            n += 1
        if endpoint >= 0:
            ok, x, y = _osu_point(buf, tokens[endpoint, 0], tokens[endpoint, 1], ox, oy)
            if not ok:
                return -1
            sx[n] = x
            sy[n] = y
            n += 1
        kind = _OSU_CATMULL
        if tokens[start, 1] > tokens[start, 0]:
            c = buf[tokens[start, 0]]
            if c == 66 or c == 98:
                kind = _OSU_BEZIER
            elif c == 76 or c == 108:
                kind = _OSU_LINEAR
            elif c == 80 or c == 112:
                kind = _OSU_PERFECT
        if kind == _OSU_PERFECT:
            if n != 3:
                kind = _OSU_BEZIER
            elif abs((sy[1] - sy[0]) * (sx[2] - sx[0]) - (sx[1] - sx[0]) * (sy[2] - sy[0])) < 1e-7:
                kind = _OSU_LINEAR
        st = np.full(n, -1, dtype=np.int64)
        st[0] = kind
        end_len = 1 if endpoint >= 0 else 0
        first_index = 0
        index = 0
        while True:
            index += 1
            if index >= n - end_len:
                break
            if sx[index] != sx[index - 1] or sy[index] != sy[index - 1]:
                continue
            if kind == _OSU_CATMULL and index > 1:
                continue
            if index == n - end_len - 1:
                continue
            st[index - 1] = kind
            for k in range(first_index, index):
                cx[out] = sx[k]
                cy[out] = sy[k]
                ctype[out] = st[k]
                out += 1
            first_index = index + 1
        if index > first_index:
            for k in range(first_index, index):
                cx[out] = sx[k]
                cy[out] = sy[k]
                ctype[out] = st[k]
                out += 1
        return out

    @njit(cache=True)
    def _osu_path(buf: Any, a: int, b: int, ox: float, oy: float,
                  cx: Any, cy: Any, ctype: Any, out: int) -> int:
        """``_append_raw_slider_path``; returns the new end or ``-1``."""
        pieces = 1
        for k in range(a, b):
            if buf[k] == 124:
                pieces += 1
        tokens = np.empty((pieces, 2), dtype=np.int64)
        t = 0
        begin = a
        for k in range(a, b + 1):
            if k == b or buf[k] == 124:
                tokens[t, 0] = begin
                tokens[t, 1] = k
                t += 1
                begin = k + 1
        start = 0
        end = 0
        first = True
        while end < pieces:
            end += 1
            if end < pieces and tokens[end, 1] > tokens[end, 0] and _is_alpha(buf[tokens[end, 0]]):
                endpoint = end + 1 if end + 1 < pieces else -1
                out = _osu_segment(buf, tokens, start, end, endpoint, first, ox, oy, cx, cy, ctype, out)
                if out < 0:
                    return -1
                start = end
                first = False
        if end > start:
            out = _osu_segment(buf, tokens, start, end, -1, first, ox, oy, cx, cy, ctype, out)
        return out

    @njit(cache=True)
    def scan_osu(buf: Any, lines: Any, sections: Any, count: int, max_objects: int, table_pos: Any, table_val: Any) -> tuple[
            bool, int, int, bool, Any, Any, Any, Any, Any, Any, Any, int, Any, Any, Any, Any,
            Any, Any, Any, Any, Any]:
        """Mirror the timing and hit-object loop of ``fast._parse_fast_bytes``.

        Returns ``ok``, the (start, end) of the single version line (``-1`` if none),
        ``truncated``, per-object time/x/y/kind/repeats/distance, deferred slider
        lengths ``(object, start, end)`` for Python's ``float``, the object count,
        control offsets and flat control x/y/type, per-object path bounds and the
        timing (time, beat) and difficulty (time, velocity) points.
        """
        fields = np.empty((8, 2), dtype=np.int64)
        times = np.empty(count, dtype=np.float64)
        xs = np.empty(count, dtype=np.float64)
        ys = np.empty(count, dtype=np.float64)
        kinds = np.zeros(count, dtype=np.int64)
        repeats = np.zeros(count, dtype=np.int64)
        distances = np.zeros(count, dtype=np.float64)
        deferred = np.empty((count, 3), dtype=np.int64)
        paths = np.zeros((count, 2), dtype=np.int64)
        offsets = np.zeros(count + 1, dtype=np.int64)
        capacity = 64
        for line in range(count):
            if sections[line] == SECTION_OBJECTS:
                capacity += lines[line, 1] - lines[line, 0]
        cx = np.empty(capacity, dtype=np.float64)
        cy = np.empty(capacity, dtype=np.float64)
        ctype = np.empty(capacity, dtype=np.int64)
        tp_time = np.empty(count, dtype=np.float64)
        tp_beat = np.empty(count, dtype=np.float64)
        dp_time = np.empty(count, dtype=np.float64)
        dp_sv = np.empty(count, dtype=np.float64)
        prefix = np.frombuffer(_VERSION_PREFIX, dtype=np.uint8)
        version_a = -1
        version_b = -1
        truncated = False
        objects = 0
        deferrals = 0
        points = 0
        timings = 0
        difficulties = 0
        failed = (False, -1, -1, False, times, xs, ys, kinds, repeats, distances, deferred[:0], 0,
                  offsets, cx, cy, ctype, paths, tp_time, tp_beat, dp_time, dp_sv)

        for line in range(count):
            a = lines[line, 0]
            b = lines[line, 1]
            if _starts_with(buf, a, b, prefix):
                if version_a >= 0:
                    return failed
                version_a = a + len(prefix)
                version_b = b
                continue
            section = sections[line]
            if section == SECTION_TIMING:
                parts = split_fields(buf, a, b, fields)
                if parts < 2:
                    continue
                ok, time = parse_float_ex(buf, fields[0, 0], fields[0, 1], table_pos, table_val)
                ok2, beat = parse_float_ex(buf, fields[1, 0], fields[1, 1], table_pos, table_val)
                if not ok or not ok2:
                    return failed
                if abs(time) > _OSU_MAX_TIME:
                    continue
                change = True
                if parts > 6:
                    c, d = trim(buf, fields[6, 0], fields[6, 1])
                    change = c < d and buf[c] == 49
                if beat > 0.0 and change:
                    tp_time[timings] = time
                    tp_beat[timings] = max(6.0, min(60000.0, beat))
                    timings += 1
                dp_time[difficulties] = time
                dp_sv[difficulties] = max(0.1, min(10.0, 100.0 / -beat)) if beat < 0.0 else 1.0
                difficulties += 1
            elif section == SECTION_OBJECTS:
                if max_objects >= 0 and objects >= max_objects:
                    truncated = True
                    continue
                parts = split_fields(buf, a, b, fields)
                if parts < 5:
                    continue
                ok, start = parse_float_ex(buf, fields[2, 0], fields[2, 1], table_pos, table_val)
                ok2, flags = parse_int(buf, fields[3, 0], fields[3, 1])
                ok3, x = parse_float_ex(buf, fields[0, 0], fields[0, 1], table_pos, table_val)
                ok4, y = parse_float_ex(buf, fields[1, 0], fields[1, 1], table_pos, table_val)
                if not (ok and ok2 and ok3 and ok4):
                    return failed
                if abs(start) > _OSU_MAX_TIME or abs(x) > _OSU_MAX_COORDINATE or abs(y) > _OSU_MAX_COORDINATE:
                    return failed
                times[objects] = start
                xs[objects] = x
                ys[objects] = y
                if flags & 2 and parts >= 7:
                    kinds[objects] = 1
                    paths[objects, 0] = fields[5, 0]
                    paths[objects, 1] = fields[5, 1]
                    points = _osu_path(buf, fields[5, 0], fields[5, 1], x, y, cx, cy, ctype, points)
                    if points < 0:
                        return failed
                    ok, span = parse_int(buf, fields[6, 0], fields[6, 1])
                    if not ok or max(0, span - 1) > _OSU_MAX_REPEATS:
                        return failed
                    repeats[objects] = max(0, span - 1)
                    if parts > 7:
                        ok, dist = parse_float_ex(buf, fields[7, 0], fields[7, 1], table_pos, table_val)
                        if ok:
                            if max(0.0, dist) > 100_000.0:
                                return failed
                            distances[objects] = max(0.0, dist)
                        else:
                            deferred[deferrals, 0] = objects
                            deferred[deferrals, 1] = fields[7, 0]
                            deferred[deferrals, 2] = fields[7, 1]
                            deferrals += 1
                elif flags & 8 and parts >= 6:
                    ok, end = parse_float_ex(buf, fields[5, 0], fields[5, 1], table_pos, table_val)
                    if not ok or abs(end) > _OSU_MAX_TIME:
                        return failed
                    kinds[objects] = 2
                    distances[objects] = max(0.0, end - start)
                objects += 1
                offsets[objects] = points

        return (True, version_a, version_b, truncated, times, xs, ys, kinds, repeats, distances,
                deferred[:deferrals], objects, offsets, cx, cy, ctype, paths,
                tp_time[:timings], tp_beat[:timings], dp_time[:difficulties], dp_sv[:difficulties])


def decimal_table(data: bytes, buf: Any, lines: Any, sections: Any, count: int) -> tuple[Any, Any]:
    """Pre-parse the long decimals ``parse_float`` cannot decode exactly."""
    positions = long_decimals(buf, lines, sections, count)
    values = np.array([float(data[a:b]) for a, b in positions.tolist()], dtype=np.float64)
    return positions, values


if njit is not None:

    @njit(cache=True)
    def convert_path(buf: Any, ox: float, oy: float) -> tuple[bool, Any, Any, Any]:
        """Standalone ``convert_path_str`` over a path field (offsets already f32)."""
        capacity = len(buf) + 2
        cx = np.empty(capacity, dtype=np.float64)
        cy = np.empty(capacity, dtype=np.float64)
        ctype = np.empty(capacity, dtype=np.int64)
        end = _convert_path(buf, 0, len(buf), ox, oy, cx, cy, ctype, 0)
        if end < 0:
            return False, cx[:0], cy[:0], ctype[:0]
        return True, cx[:end], cy[:end], ctype[:end]
