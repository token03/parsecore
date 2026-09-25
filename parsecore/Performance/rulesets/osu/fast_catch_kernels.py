"""Compiled osu!catch conversion: slider paths, juice streams and palpable objects.

The curve code is a line-by-line port of ``Beatmap.section.hit_objects.slider.Curve``
(catch mode) where every ``Pos`` operation rounds through float32 exactly as
``Pos.__post_init__``/``f32`` do. Anything the Python code would raise on is
reported as a failure so callers can fall back to it.
"""

from __future__ import annotations

import math
from typing import Any

from .fast import njit, np

# Control-point path types (``-1`` means "no type", i.e. a plain anchor).
PATH_NONE = -1
PATH_LINEAR = 0
PATH_PERFECT = 1
PATH_BSPLINE = 2
PATH_CATMULL = 3

_F32_EPSILON = 1.1920928955078125e-07
_EPSILON = 2.220446049250313e-16
_BEZIER_LIMIT = 0.25 * 0.25 * 4.0
_CATMULL_DETAIL = 50
_ARC_TOLERANCE = 0.1

if njit is not None:

    @njit(cache=True, inline="always")
    def f32(value: float) -> float:
        # ``float(np.float32(x))`` stays float32-typed in Numba, which silently
        # turns later ``math.atan2``/``math.acos`` calls into ``atan2f``/``acosf``.
        return np.float64(np.float32(value))

    @njit(cache=True, inline="always")
    def _length(x: float, y: float) -> float:
        return f32(math.sqrt(f32(f32(x * x) + f32(y * y))))

    @njit(cache=True, inline="always")
    def _dot(ax: float, ay: float, bx: float, by: float) -> float:
        return f32(f32(ax * bx) + f32(ay * by))

    @njit(cache=True)
    def _bezier_subdivide(points: Any) -> tuple[Any, Any]:
        count = points.shape[0]
        mid = points.copy()
        left = np.empty_like(points)
        right = np.empty_like(points)
        for i in range(count - 1, 0, -1):
            left[count - i - 1, 0] = mid[0, 0]
            left[count - i - 1, 1] = mid[0, 1]
            right[i, 0] = mid[i, 0]
            right[i, 1] = mid[i, 1]
            for j in range(i):
                mid[j, 0] = f32(f32(mid[j, 0] + mid[j + 1, 0]) * 0.5)
                mid[j, 1] = f32(f32(mid[j, 1] + mid[j + 1, 1]) * 0.5)
        left[count - 1, 0] = mid[0, 0]
        left[count - 1, 1] = mid[0, 1]
        right[0, 0] = mid[0, 0]
        right[0, 1] = mid[0, 1]
        return left, right

    @njit(cache=True)
    def _approximate_bezier(points: Any, px: Any, py: Any) -> None:
        stack = [points.copy()]
        while len(stack) > 0:
            parent = stack.pop()
            flat = True
            for i in range(parent.shape[0] - 2):
                x = f32(f32(parent[i, 0] - f32(parent[i + 1, 0] * 2.0)) + parent[i + 2, 0])
                y = f32(f32(parent[i, 1] - f32(parent[i + 1, 1] * 2.0)) + parent[i + 2, 1])
                if _dot(x, y, x, y) > _BEZIER_LIMIT:
                    flat = False
                    break
            left, right = _bezier_subdivide(parent)
            if flat:
                px.append(parent[0, 0])
                py.append(parent[0, 1])
                count = parent.shape[0]
                lr = np.empty((2 * count - 1, 2), dtype=np.float64)
                lr[:count] = left
                lr[count:] = right[1:]
                for i in range(1, lr.shape[0] - 2, 2):
                    px.append(f32(f32(f32(lr[i, 0] + f32(lr[i + 1, 0] * 2.0)) + lr[i + 2, 0]) * 0.25))
                    py.append(f32(f32(f32(lr[i, 1] + f32(lr[i + 1, 1] * 2.0)) + lr[i + 2, 1]) * 0.25))
            else:
                stack.append(right)
                stack.append(left)
        px.append(points[points.shape[0] - 1, 0])
        py.append(points[points.shape[0] - 1, 1])

    @njit(cache=True)
    def _catmull_point(c1: float, c2: float, c3: float, c4: float, t1: float) -> float:
        t2 = f32(t1 * t1)
        t3 = f32(t2 * t1)
        return f32(0.5 * f32(f32(f32(c1 + f32(c2 * t1)) + f32(c3 * t2)) + f32(c4 * t3)))

    @njit(cache=True)
    def _approximate_catmull(points: Any, px: Any, py: Any) -> None:
        n = points.shape[0]
        if n == 1:
            return
        for i in range(n - 1):
            v1x = points[i - 1, 0] if i > 0 else points[i, 0]
            v1y = points[i - 1, 1] if i > 0 else points[i, 1]
            v2x = points[i, 0]
            v2y = points[i, 1]
            v3x = points[i + 1, 0]
            v3y = points[i + 1, 1]
            if i < n - 2:
                v4x = points[i + 2, 0]
                v4y = points[i + 2, 1]
            else:
                v4x = f32(f32(v3x * 2.0) - v2x)
                v4y = f32(f32(v3y * 2.0) - v2y)
            x1 = f32(2.0 * v2x)
            x2 = f32(-v1x + v3x)
            x3 = f32(f32(f32(f32(2.0 * v1x) - f32(5.0 * v2x)) + f32(4.0 * v3x)) - v4x)
            x4 = f32(f32(-v1x + f32(3.0 * f32(v2x - v3x))) + v4x)
            y1 = f32(2.0 * v2y)
            y2 = f32(-v1y + v3y)
            y3 = f32(f32(f32(f32(2.0 * v1y) - f32(5.0 * v2y)) + f32(4.0 * v3y)) - v4y)
            y4 = f32(f32(-v1y + f32(3.0 * f32(v2y - v3y))) + v4y)
            for c in range(_CATMULL_DETAIL):
                t_a = f32(c / float(_CATMULL_DETAIL))
                t_b = f32((c + 1) / float(_CATMULL_DETAIL))
                px.append(_catmull_point(x1, x2, x3, x4, t_a))
                py.append(_catmull_point(y1, y2, y3, y4, t_a))
                px.append(_catmull_point(x1, x2, x3, x4, t_b))
                py.append(_catmull_point(y1, y2, y3, y4, t_b))

    @njit(cache=True)
    def _approximate_arc(points: Any, px: Any, py: Any) -> int:
        """Return 1 if an arc was emitted, 0 to fall back to bezier, -1 on a
        condition the Python implementation raises on."""
        ax = points[0, 0]
        ay = points[0, 1]
        bx = points[1, 0]
        by = points[1, 1]
        cx = points[2, 0]
        cy = points[2, 1]
        cross = f32(f32(f32(by - ay) * f32(cx - ax)) - f32(f32(bx - ax) * f32(cy - ay)))
        if abs(cross) <= _F32_EPSILON:
            return 0
        bc_y = f32(by - cy)
        ca_y = f32(cy - ay)
        ab_y = f32(ay - by)
        d = f32(2.0 * f32(f32(f32(ax * bc_y) + f32(bx * ca_y)) + f32(cx * ab_y)))
        if d == 0.0:
            return -1
        a_sq = _dot(ax, ay, ax, ay)
        b_sq = _dot(bx, by, bx, by)
        c_sq = _dot(cx, cy, cx, cy)
        centre_x = f32(f32(f32(f32(f32(a_sq * bc_y) + f32(b_sq * ca_y)) + f32(c_sq * ab_y)) / d))
        centre_y = f32(f32(f32(f32(f32(a_sq * f32(cx - bx)) + f32(b_sq * f32(ax - cx)))
                               + f32(c_sq * f32(bx - ax))) / d))
        da_x = f32(ax - centre_x)
        da_y = f32(ay - centre_y)
        dc_x = f32(cx - centre_x)
        dc_y = f32(cy - centre_y)
        radius = _length(da_x, da_y)
        theta_start = math.atan2(da_y, da_x)
        theta_end = math.atan2(dc_y, dc_x)
        while theta_end < theta_start:
            theta_end += 2.0 * math.pi
        direction = 1.0
        theta_range = theta_end - theta_start
        ac_x = f32(cx - ax)
        ac_y = f32(cy - ay)
        if _dot(ac_y, -ac_x, f32(bx - ax), f32(by - ay)) < 0.0:
            direction = -direction
            theta_range = 2.0 * math.pi - theta_range
        if f32(2.0 * radius) <= _ARC_TOLERANCE:
            sub_points = 2
        else:
            if radius == 0.0:
                return -1
            cosine = f32(1.0 - f32(_ARC_TOLERANCE / radius))
            if not -1.0 <= cosine <= 1.0:
                return -1
            divisor = f32(2.0 * f32(math.acos(cosine)))
            if abs(divisor) <= _F32_EPSILON:
                sub_points = 2
            else:
                ratio = theta_range / divisor
                if not math.isfinite(ratio):
                    return -1
                sub_points = max(2, int(math.ceil(ratio)))
        if sub_points >= 1000:
            return 0
        divisor = float(sub_points - 1)
        directed_range = direction * theta_range
        for i in range(sub_points):
            fract = i / divisor
            theta = theta_start + fract * directed_range
            px.append(f32(centre_x + f32(f32(math.cos(theta)) * radius)))
            py.append(f32(centre_y + f32(f32(math.sin(theta)) * radius)))
        return 1

    @njit(cache=True)
    def _optimize_catmull(px: Any, py: Any, start: int, optimized: float) -> float:
        """The osu!-mode Catmull point reduction in ``Curve._calculate_subpath``;
        returns the updated running ``optimized_len``."""
        sub_x = px[start:]
        sub_y = py[start:]
        while len(px) > start:
            px.pop()
            py.pop()
        has_last = False
        last_x = 0.0
        last_y = 0.0
        removed = 0.0
        count = len(sub_x)
        for i in range(count):
            if not has_last:
                px.append(sub_x[i])
                py.append(sub_y[i])
                last_x = sub_x[i]
                last_y = sub_y[i]
                has_last = True
                continue
            dist_from_start = _length(f32(last_x - sub_x[i]), f32(last_y - sub_y[i]))
            removed += _length(f32(sub_x[i - 1] - sub_x[i]), f32(sub_y[i - 1] - sub_y[i]))
            if dist_from_start > 6.0 or (i + 1) % (_CATMULL_DETAIL * 2) == 0 or i == count - 1:
                px.append(sub_x[i])
                py.append(sub_y[i])
                optimized += removed - dist_from_start
                has_last = False
                removed = 0.0
        return optimized

    @njit(cache=True)
    def catch_curve(cx: Any, cy: Any, ctype: Any, expected: float, has_expected: bool,
                    osu_mode: bool = False) -> tuple[bool, Any, Any, Any]:
        """Port of ``Curve(mode, points, expected)`` for catch (or, with ``osu_mode``,
        standard): returns ``ok`` and the sampled path x/y plus cumulative lengths."""
        optimized_len = 0.0
        n = len(cx)
        px = [0.0]
        py = [0.0]
        px.clear()
        py.clear()
        start = 0
        for i in range(n):
            if ctype[i] == PATH_NONE and i < n - 1:
                continue
            count = i + 1 - start
            if count == 1:
                px.append(cx[start])
                py.append(cy[start])
            elif count > 1:
                kind = ctype[start] if ctype[start] != PATH_NONE else PATH_LINEAR
                path_len = len(px)
                segment = np.empty((count, 2), dtype=np.float64)
                segment[:, 0] = cx[start:i + 1]
                segment[:, 1] = cy[start:i + 1]
                if kind == PATH_LINEAR:
                    for k in range(count):
                        px.append(segment[k, 0])
                        py.append(segment[k, 1])
                elif kind == PATH_PERFECT:
                    arc = _approximate_arc(segment, px, py) if count == 3 else 0
                    if arc < 0:
                        return False, np.empty(0), np.empty(0), np.empty(0)
                    if arc == 0:
                        _approximate_bezier(segment, px, py)
                elif kind == PATH_BSPLINE:
                    _approximate_bezier(segment, px, py)
                else:
                    _approximate_catmull(segment, px, py)
                    if osu_mode:
                        optimized_len = _optimize_catmull(px, py, path_len, optimized_len)
                if path_len > 0:
                    if len(px) <= path_len:
                        return False, np.empty(0), np.empty(0), np.empty(0)
                    if px[path_len - 1] == px[path_len] and py[path_len - 1] == py[path_len]:
                        px.pop(path_len)
                        py.pop(path_len)
            start = i

        lengths = [0.0]
        calculated = optimized_len
        for i in range(len(px) - 1):
            calculated += _length(f32(px[i + 1] - px[i]), f32(py[i + 1] - py[i]))
            lengths.append(calculated)

        if has_expected and abs(calculated - expected) >= _EPSILON:
            m = len(px)
            if m >= 2 and px[m - 1] == px[m - 2] and py[m - 1] == py[m - 2] and expected > calculated:
                lengths.append(calculated)
            elif len(lengths) > 1:
                lengths.pop()
                last_valid = 0
                for i in range(len(lengths) - 1, -1, -1):
                    if lengths[i] < expected:
                        last_valid = i + 1
                        break
                truncated_empty = False
                if last_valid < len(lengths):
                    while len(lengths) > last_valid:
                        lengths.pop()
                    while len(px) > last_valid + 1:
                        px.pop()
                        py.pop()
                    if len(lengths) == 0:
                        lengths.append(0.0)
                        truncated_empty = True
                if not truncated_empty:
                    end = len(lengths)
                    prev = end - 1
                    dx = f32(px[end] - px[prev])
                    dy = f32(py[end] - py[prev])
                    length = _length(dx, dy)
                    scale = f32(1.0 / length) if length != 0.0 else math.inf
                    nx = f32(dx * scale)
                    ny = f32(dy * scale)
                    amount = f32(expected - lengths[prev])
                    px[end] = f32(px[prev] + f32(nx * amount))
                    py[end] = f32(py[prev] + f32(ny * amount))
                    lengths.append(expected)

        return True, np.array(px), np.array(py), np.array(lengths)
