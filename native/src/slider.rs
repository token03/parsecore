use std::ops::Range;

use crate::{
    beatmap::{Beatmap, HitObject, Mode, Slider},
    curve::Curve,
    pos::Pos,
};

const TAIL_LENIENCY: f64 = -36.0;
const MAX_LENGTH: f64 = 100_000.0;
const MAX_NESTED: usize = 1_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NestedKind {
    Tick,
    Repeat,
    Tail,
}

#[derive(Clone, Copy, Debug)]
pub struct Nested {
    pub time: f64,
    pub progress: f64,
    pub kind: NestedKind,
}

#[derive(Clone, Copy, Debug)]
pub struct SliderTiming {
    pub velocity: f64,
    pub spans: i32,
    pub span_duration: f64,
    pub end_time: f64,
    tick_distance: f64,
    length: f64,
}

impl SliderTiming {
    pub fn new(map: &Beatmap, object: &HitObject, slider: &Slider, length: f64) -> Self {
        let beat_length = map.beat_length_at(object.time);
        let (slider_velocity, generates_ticks) = map.velocity_at(object.time);
        let bpm_multiplier =
            f64::from(((100.0 / slider_velocity) as f32).clamp(10.0, 10_000.0)) / 100.0;
        let velocity = 100.0 * map.slider_multiplier / (beat_length * bpm_multiplier);
        let tick_multiplier = if map.version < 8 {
            slider_velocity.recip()
        } else {
            1.0
        };
        let tick_distance = if generates_ticks || map.mode == Mode::Catch {
            velocity * beat_length / map.slider_tick_rate * tick_multiplier
        } else {
            f64::INFINITY
        };
        let spans = f64::from(slider.spans);
        let duration = spans * length / velocity;
        let end_time = object.time + duration;
        let duration = if map.mode == Mode::Catch {
            duration
        } else {
            end_time - object.time
        };
        Self {
            velocity,
            spans: slider.spans,
            span_duration: duration / spans,
            end_time,
            tick_distance: tick_distance.clamp(0.0, length.min(MAX_LENGTH)),
            length: length.min(MAX_LENGTH),
        }
    }

    pub fn last_tick_time(&self, start_time: f64) -> f64 {
        let spans = f64::from(self.spans);
        let last_span = start_time + (spans - 1.0) * self.span_duration;
        (start_time + spans * self.span_duration / 2.0)
            .max(last_span + self.span_duration + TAIL_LENIENCY)
    }

    pub fn append_nested(&self, start_time: f64, nested: &mut Vec<Nested>) -> Result<(), String> {
        let first = nested.len();
        let last_tick_distance = self.length - self.velocity * 10.0;
        for span in 0..self.spans {
            let reversed = span % 2 == 1;
            let span_start = start_time + f64::from(span) * self.span_duration;
            let span_first = nested.len();
            let mut distance = self.tick_distance;
            while distance > 0.0 && distance <= self.length && distance < last_tick_distance {
                if nested.len() - first >= MAX_NESTED {
                    return Err("slider has too many ticks".into());
                }
                let progress = distance / self.length;
                let time_progress = if reversed { 1.0 - progress } else { progress };
                nested.push(Nested {
                    time: span_start + time_progress * self.span_duration,
                    progress,
                    kind: NestedKind::Tick,
                });
                distance += self.tick_distance;
            }
            if reversed {
                nested[span_first..].reverse();
            }
            if span + 1 < self.spans {
                nested.push(Nested {
                    time: span_start + self.span_duration,
                    progress: f64::from((span + 1) % 2),
                    kind: NestedKind::Repeat,
                });
            }
        }
        nested.push(Nested {
            time: start_time + f64::from(self.spans) * self.span_duration,
            progress: f64::from(self.spans % 2),
            kind: NestedKind::Tail,
        });
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Checkpoint {
    pub offset: Pos,
    pub is_repeat: bool,
}

#[derive(Clone, Debug)]
pub struct SliderPath {
    pub end_time: f64,
    pub repeats: u32,
    pub ticks: u32,
    pub tail: Pos,
    pub path_end: Pos,
    pub lazy_end: Pos,
    pub approach: Pos,
    pub lazy_travel_time: f64,
    pub checkpoints: Range<usize>,
}

pub struct SliderPaths<'a> {
    map: &'a Beatmap,
    curve: Curve,
    nested: Vec<Nested>,
    pub checkpoints: Vec<Checkpoint>,
}

impl<'a> SliderPaths<'a> {
    pub fn new(map: &'a Beatmap) -> Self {
        Self {
            map,
            curve: Curve::default(),
            nested: Vec::new(),
            checkpoints: Vec::new(),
        }
    }

    pub fn trace(&mut self, object: &HitObject, slider: &Slider) -> Result<SliderPath, String> {
        let points = &self.map.control_points[slider.points.clone()];
        self.curve.rebuild(points, slider.length, true);
        let timing = SliderTiming::new(self.map, object, slider, self.curve.length());
        self.nested.clear();
        timing.append_nested(object.time, &mut self.nested)?;

        let nested = &mut self.nested;
        if !nested.is_sorted_by_key(|event| event.time) {
            nested.sort_by(|a, b| a.time.total_cmp(&b.time));
        }
        let repeats = nested
            .iter()
            .filter(|e| e.kind == NestedKind::Repeat)
            .count();
        let ticks = nested.iter().filter(|e| e.kind == NestedKind::Tick).count();
        let tail = self.curve.position_at(f64::from(timing.spans % 2));

        let approach = nested.len().checked_sub(2).map_or(Pos::default(), |index| {
            self.curve.position_at(nested[index].progress)
        });

        let duration = timing.end_time - object.time;
        let mut tracking_end =
            (object.time + duration + TAIL_LENIENCY).max(object.time + duration / 2.0);
        let last_tick = nested.iter().rposition(|e| e.kind == NestedKind::Tick);
        if let Some(index) = last_tick.filter(|&index| nested[index].time > tracking_end) {
            tracking_end = nested[index].time;
            nested[index..].rotate_left(1);
        }
        let lazy_travel_time = tracking_end - object.time;
        let spans_tracked = lazy_travel_time / (duration / f64::from(timing.spans));
        let lazy_progress = if spans_tracked % 2.0 >= 1.0 {
            1.0 - spans_tracked % 1.0
        } else {
            spans_tracked % 1.0
        };

        let first = self.checkpoints.len();
        self.checkpoints
            .extend(nested.iter().map(|event| Checkpoint {
                offset: self.curve.position_at(event.progress),
                is_repeat: event.kind == NestedKind::Repeat,
            }));
        Ok(SliderPath {
            end_time: timing.end_time,
            repeats: repeats as u32,
            ticks: ticks as u32,
            tail,
            path_end: if repeats % 2 == 0 {
                tail
            } else {
                self.curve.position_at(1.0)
            },
            lazy_end: self.curve.position_at(lazy_progress),
            approach,
            lazy_travel_time,
            checkpoints: first..self.checkpoints.len(),
        })
    }
}
