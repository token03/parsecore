"""Direct native-mode beatmap preparation for the non-standard rulesets."""

from __future__ import annotations

import math

from parsecore.Beatmap.section.enums import GameMode as BeatmapGameMode
from parsecore.Beatmap.section.enums import SampleBank, SplineType
from parsecore.Beatmap.section.hit_objects.hit_objects import convert_path_str
from parsecore.Beatmap.section.hit_objects.slider import PathControlPoint, PathType
from parsecore.Beatmap.section.timing_points import TimingPointsState
from parsecore.Beatmap.utils import Pos as BeatmapPos

from ...data.beatmap import (
    DifficultyPoint,
    EffectPoint,
    PerformanceBeatmap,
    TimingPoint,
    check_suspicion,
)
from ...data.hit_objects import HitObject, HoldNote, Pos, Slider, Spinner
from ...data.mode import GameMode
from ..taiko.hit_objects import TaikoObject


def native_mode(data: bytes) -> GameMode:
    section = b""
    end = data.find(b"[HitObjects]")
    for raw in data[:end if end >= 0 else len(data)].splitlines():
        line = raw.strip()
        if line.startswith(b"["):
            section = line
        elif section == b"[General]" and line.startswith(b"Mode:"):
            return GameMode(int(line.partition(b":")[2]))
    return GameMode.OSU


def _native_points(lines: list[bytes], mode: GameMode) -> tuple[list[TimingPoint], list[DifficultyPoint], list[EffectPoint]] | None:
    timing: list[TimingPoint] = []
    difficulty: list[DifficultyPoint] = []
    effects: list[EffectPoint] = []
    pending_time: float | None = None
    pending_timing: float | None = None
    pending_difficulty: tuple[float, float] | None = None
    pending_effect: tuple[bool, float] | None = None
    last_velocity = 1.0
    last_ticks = True
    last_kiai = False
    last_scroll = 1.0

    def flush() -> None:
        nonlocal last_velocity, last_ticks, last_kiai, last_scroll
        if pending_time is None:
            return
        if pending_timing is not None:
            timing.append(TimingPoint.create(pending_time, pending_timing))
        if pending_difficulty is not None:
            velocity, beat_len = pending_difficulty
            point = DifficultyPoint.create(pending_time, beat_len, velocity)
            if last_ticks != point.generate_ticks or abs(last_velocity - velocity) >= 1e-7:
                last_velocity = velocity
                last_ticks = point.generate_ticks
                if not difficulty or not point.is_redundant(difficulty[-1]):
                    difficulty.append(point)
        if pending_effect is not None:
            kiai, speed = pending_effect
            point = EffectPoint.create(pending_time, kiai)
            point.scroll_speed = speed
            if last_kiai != kiai or abs(last_scroll - speed) >= 1e-7:
                last_kiai = kiai
                last_scroll = speed
                if not effects or not point.is_redundant(effects[-1]):
                    effects.append(point)

    try:
        for raw in lines:
            parts = raw.split(b"//", 1)[0].split(b",")
            time = float(parts[0].strip())
            beat_len = float(parts[1].strip())
            if (
                not math.isfinite(time) or not math.isfinite(beat_len)
                or abs(time) > 2147483647 or abs(beat_len) > 2147483647
                or (pending_time is not None and time < pending_time)
            ):
                return None
            if pending_time is not None and time != pending_time:
                flush()
                pending_timing = None
                pending_difficulty = None
                pending_effect = None
            pending_time = time
            red = parts[6].strip().startswith(b"1") if len(parts) > 6 else True
            flags = int(parts[7].strip()) if len(parts) > 7 and parts[7].strip() else 0
            if red and not math.isnan(beat_len):
                pending_timing = max(6.0, min(60000.0, beat_len))
            speed = 100.0 / -beat_len if beat_len < 0.0 else 1.0
            velocity = max(0.1, min(10.0, speed)) if not math.isnan(beat_len) else 1.0
            if not red or pending_difficulty is None:
                pending_difficulty = velocity, -100.0 / velocity if velocity > 0 else 0.0
            scroll = max(0.01, min(10.0, speed)) if mode in (GameMode.TAIKO, GameMode.MANIA) else 1.0
            if not red or pending_effect is None:
                pending_effect = bool(flags & 1), scroll
        flush()
    except (ValueError, IndexError, OverflowError, ZeroDivisionError):
        return None
    return timing, difficulty, effects


def prepare_native_bytes(
        data: bytes, max_objects: int | None, mode: GameMode | None = None,
        taiko_objects: list[TaikoObject] | None = None,
) -> PerformanceBeatmap:
    if max_objects is not None and max_objects < 1:
        raise ValueError("max_objects must be positive")

    pm = PerformanceBeatmap.__new__(PerformanceBeatmap)
    pm.version = 14
    pm.mode = mode if mode is not None else native_mode(data)
    pm.is_convert = False
    pm.stack_leniency = 0.7
    pm.base_ar = 5.0
    pm.base_cs = 5.0
    pm.base_hp = 5.0
    pm.base_od = 5.0
    pm.slider_multiplier = 1.4
    pm.slider_tick_rate = 1.0
    pm.hit_objects = []
    pm.breaks = []
    has_ar = False
    timing_lines: list[bytes] = []
    section = b""

    for raw in data.splitlines():
        line = raw.strip()
        if not line or line.startswith(b"//"):
            continue
        if line.startswith(b"osu file format v"):
            pm.version = int(line.rsplit(b"v", 1)[1])
        elif line.startswith(b"[") and line.endswith(b"]"):
            section = line
        elif section == b"[General]":
            key, _, value = line.partition(b":")
            if key == b"StackLeniency":
                pm.stack_leniency = float(value)
        elif section == b"[Difficulty]":
            key, _, value = line.partition(b":")
            if key == b"ApproachRate":
                pm.base_ar = float(value)
                has_ar = True
            elif key == b"CircleSize":
                pm.base_cs = float(value)
            elif key == b"HPDrainRate":
                pm.base_hp = float(value)
            elif key == b"OverallDifficulty":
                pm.base_od = float(value)
                if not has_ar:
                    pm.base_ar = pm.base_od
            elif key == b"SliderMultiplier":
                pm.slider_multiplier = float(value)
            elif key == b"SliderTickRate":
                pm.slider_tick_rate = float(value)
        elif section == b"[Events]" and line.startswith(b"2,"):
            parts = line.split(b",")
            if len(parts) >= 3:
                pm.breaks.append((float(parts[1]), float(parts[2])))
        elif section == b"[TimingPoints]":
            timing_lines.append(line)
        elif section == b"[HitObjects]":
            if max_objects is not None and (
                len(taiko_objects) if taiko_objects is not None else len(pm.hit_objects)
            ) >= max_objects:
                continue
            parts = line.split(b",")
            if len(parts) < 5:
                continue
            if taiko_objects is not None:
                flags = int(parts[3])
                taiko_objects.append(TaikoObject.from_hit(
                    float(parts[2]),
                    bool(flags & 1) or not flags & (2 | 8 | 128),
                    int(parts[4]) | 1,
                ))
                continue
            x = float(int(parts[0]))
            y = float(int(parts[1]))
            start = float(parts[2])
            flags = int(parts[3])
            sound = int(parts[4]) | 1
            pos = Pos(x, y)
            kind = None
            if flags & 1:
                if len(parts) > 5 and len(parts[5].split(b":")) > 4 and parts[5].split(b":")[4]:
                    sound &= ~1
            elif flags & 8:
                kind = Spinner(max(0.0, float(parts[5]) - start))
                pos = Pos(256.0, 192.0)
                if len(parts) > 6 and len(parts[6].split(b":")) > 4 and parts[6].split(b":")[4]:
                    sound &= ~1
            elif flags & 128:
                end = float(parts[5].split(b":", 1)[0]) if len(parts) > 5 else start
                kind = HoldNote(max(0.0, end - start))
                if len(parts) > 5 and len(parts[5].split(b":")) > 5 and parts[5].split(b":")[5]:
                    sound &= ~1
            elif flags & 2:
                repeat = max(0, int(parts[6]) - 1)
                node_sounds = [sound] * (repeat + 2)
                if len(parts) > 8 and parts[8]:
                    for i, token in enumerate(parts[8].split(b"|")):
                        if i >= len(node_sounds):
                            break
                        try:
                            edge = int(token)
                        except ValueError:
                            edge = 0
                        node_sounds[i] = edge if 0 <= edge <= 255 else 0
                if pm.mode == GameMode.CATCH and parts[5].startswith(b"L|") and parts[5].count(b"|") == 1:
                    endpoint = parts[5][2:].split(b":")
                    try:
                        control_points = [
                            PathControlPoint(BeatmapPos(), PathType(SplineType.Linear)),
                            PathControlPoint(
                                BeatmapPos(float(int(endpoint[0])), float(int(endpoint[1]))) - BeatmapPos(x, y)
                            ),
                        ]
                    except (ValueError, IndexError):
                        control_points = convert_path_str(parts[5].decode("ascii"), BeatmapPos(x, y))
                elif pm.mode == GameMode.CATCH:
                    control_points = convert_path_str(parts[5].decode("ascii"), BeatmapPos(x, y))
                else:
                    control_points = []
                kind = Slider(
                    expected_dist=float(parts[7]) if len(parts) > 7 else None,
                    repeats=repeat,
                    control_points=control_points,
                    node_sounds=node_sounds,
                )
            pm.hit_objects.append(HitObject(pos, start, kind, sound))

    objects = taiko_objects if taiko_objects is not None else pm.hit_objects
    objects.sort(key=lambda obj: obj.start_time)
    check_suspicion(objects, pm.mode, pm.base_cs)

    parsed = _native_points(timing_lines, pm.mode)
    if parsed is not None:
        pm.timing_points, pm.difficulty_points, pm.effect_points = parsed
        return pm

    state = TimingPointsState(BeatmapGameMode(int(pm.mode)), SampleBank.Normal, 100)
    for line in timing_lines:
        state.parse_timing_points(line.decode("utf-8-sig"))
    state.flush_pending()
    points = state.control_points
    pm.timing_points = [
        TimingPoint.create(point.time, point.beat_len) for point in points.timing_points
        if point.beat_len > 0
    ]
    pm.difficulty_points = []
    for point in points.difficulty_points:
        velocity = point.slider_velocity
        difficulty = DifficultyPoint.create(
            point.time, -100.0 / velocity if velocity > 0 else 0.0, velocity
        )
        if not pm.difficulty_points or not difficulty.is_redundant(pm.difficulty_points[-1]):
            pm.difficulty_points.append(difficulty)
    pm.effect_points = []
    for point in points.effect_points:
        effect = EffectPoint.create(point.time, point.kiai)
        effect.scroll_speed = point.scroll_speed
        if not pm.effect_points or not effect.is_redundant(pm.effect_points[-1]):
            pm.effect_points.append(effect)
    return pm
