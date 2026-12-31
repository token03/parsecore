use crate::{
    beatmap::{Beatmap, HitKind},
    pos::Pos,
    settings::Settings,
    slider::{Checkpoint, SliderPath, SliderPaths},
};

pub const NORMALIZED_RADIUS: f32 = 50.0;
const ASSUMED_SLIDER_RADIUS: f64 = 90.0;
const OBJECT_RADIUS: f32 = 64.0;
const FIELD_ROUNDING: f32 = 1.00041;
const PLAYFIELD: Pos = Pos::new(512.0, 384.0);
const STACK_DISTANCE: f32 = 3.0;

#[derive(Clone, Debug)]
pub enum Kind {
    Circle,
    Slider(SliderPath),
    Spinner,
}

#[derive(Clone, Debug)]
pub struct Object {
    pub pos: Pos,
    pub time: f64,
    pub end_time: f64,
    pub kind: Kind,
}

impl Object {
    pub fn is_slider(&self) -> bool {
        matches!(self.kind, Kind::Slider(_))
    }

    pub fn is_spinner(&self) -> bool {
        matches!(self.kind, Kind::Spinner)
    }

    fn end_pos(&self) -> Pos {
        match &self.kind {
            Kind::Slider(slider) => self.pos + slider.tail,
            _ => self.pos,
        }
    }

    fn path_end_pos(&self) -> Pos {
        match &self.kind {
            Kind::Slider(slider) => self.pos + slider.path_end,
            _ => self.pos,
        }
    }
}

pub struct Objects {
    pub list: Vec<Object>,
    checkpoints: Vec<Checkpoint>,
    version: i32,
    stack_leniency: f32,
    pub circles: u32,
    pub sliders: u32,
    pub spinners: u32,
    pub max_combo: u32,
}

impl Objects {
    pub fn new(map: &Beatmap) -> Result<Self, String> {
        let mut paths = SliderPaths::new(map);
        let (mut circles, mut sliders, mut spinners, mut nested) = (0, 0, 0, 0);
        let mut list = Vec::with_capacity(map.objects.len());
        for object in &map.objects {
            let (pos, end_time, kind) = match &object.kind {
                HitKind::Circle => {
                    circles += 1;
                    (object.pos, object.time, Kind::Circle)
                }
                HitKind::Slider(slider) => {
                    let path = paths.trace(object, slider)?;
                    sliders += 1;
                    nested += path.checkpoints.len() as u32;
                    (object.pos, path.end_time, Kind::Slider(path))
                }
                HitKind::Spinner { duration } | HitKind::Hold { duration } => {
                    spinners += 1;
                    (PLAYFIELD * 0.5, object.time + duration, Kind::Spinner)
                }
            };
            list.push(Object {
                pos,
                time: object.time,
                end_time,
                kind,
            });
        }
        Ok(Self {
            max_combo: list.len() as u32 + nested,
            list,
            checkpoints: paths.checkpoints,
            version: map.version,
            stack_leniency: map.stack_leniency,
            circles,
            sliders,
            spinners,
        })
    }

    fn flip(&mut self) {
        for object in &mut self.list {
            object.pos.y = PLAYFIELD.y - object.pos.y;
            if let Kind::Slider(slider) = &mut object.kind {
                for offset in [
                    &mut slider.tail,
                    &mut slider.path_end,
                    &mut slider.lazy_end,
                    &mut slider.approach,
                ] {
                    offset.y = -offset.y;
                }
            }
        }
        for checkpoint in &mut self.checkpoints {
            checkpoint.offset.y = -checkpoint.offset.y;
        }
    }
}

pub struct Geometry {
    pub radius: f64,
    pub small_circle_bonus: f64,
    pub stacked: Vec<Pos>,
    pub stacked_end: Vec<Pos>,
    pub jump: Vec<f64>,
    pub lazy_jump: Vec<f64>,
    pub travel: Vec<f64>,
    pub lazy_travel: Vec<f64>,
    pub angle: Vec<Option<f64>>,
    pub vector_angle: Vec<Option<f64>>,
}

impl Geometry {
    pub fn new(objects: &mut Objects, settings: &Settings, flashlight: bool) -> Self {
        if settings.mods.hard_rock() {
            objects.flip();
        }
        let geometry = Self::measure(objects, settings, flashlight);
        if settings.mods.hard_rock() {
            objects.flip();
        }
        geometry
    }

    fn measure(objects: &Objects, settings: &Settings, flashlight: bool) -> Self {
        let list = &objects.list;
        let count = list.len();
        let cs_offset = (settings.cs - 5.0) / 5.0;
        let scale = (1.0 - f64::from(0.7_f32) * cs_offset) as f32 / 2.0 * FIELD_ROUNDING;
        let radius = OBJECT_RADIUS * scale;
        let normalize = NORMALIZED_RADIUS / radius;

        let heights = stack_heights(objects, settings.preempt());
        let mut offsets: Vec<Pos> = heights
            .iter()
            .zip(list)
            .map(|(&height, object)| {
                let offset = height as f32 * scale * -6.4;
                if object.is_spinner() {
                    Pos::default()
                } else {
                    Pos::new(offset, offset)
                }
            })
            .collect();
        let stacked: Vec<Pos> = list
            .iter()
            .zip(&offsets)
            .map(|(object, &offset)| object.pos + offset)
            .collect();

        let mut lazy_travel = vec![0.0; count];
        let mut travel = vec![0.0; count];
        let mut cursor_end = stacked.clone();
        for index in 1..count {
            if let Kind::Slider(slider) = &list[index].kind {
                let checkpoints = &objects.checkpoints[slider.checkpoints.clone()];
                let head = list[index].pos;
                let (distance, end) =
                    trace_cursor(head, offsets[index], slider, checkpoints, f64::from(radius));
                lazy_travel[index] = distance;
                travel[index] = distance * f64::from(slider.repeats).powf(0.3).max(1.0);
                cursor_end[index] = end;
            }
        }

        let mut jump = vec![0.0; count];
        let mut lazy_jump = vec![0.0; count];
        let mut angle = vec![None; count];
        let mut vector_angle = vec![None; count];
        for index in 1..count {
            let (current, last) = (&list[index], &list[index - 1]);
            if current.is_spinner() || last.is_spinner() {
                continue;
            }
            let pos = stacked[index];
            let last_cursor = cursor_end[index - 1];
            jump[index] = f64::from((stacked[index - 1] - pos).length() * normalize);
            lazy_jump[index] = f64::from((pos - last_cursor).length() * normalize);

            if index < 3 || list[index - 2].is_spinner() {
                continue;
            }
            let before_last = cursor_end[index - 2];
            let (pivot, turn) = match &last.kind {
                Kind::Slider(slider) if travel[index - 1] > 0.0 => {
                    let head = stacked[index - 1];
                    let approach = last.pos + slider.approach + offsets[index - 1];
                    let turn = turn_angle(before_last, head, pos).min(turn_angle(
                        approach,
                        last_cursor,
                        pos,
                    ));
                    (head, turn)
                }
                _ => (last_cursor, turn_angle(before_last, last_cursor, pos)),
            };
            let direction = pos - pivot;
            angle[index] = Some(turn);
            vector_angle[index] = Some(
                f64::from(direction.y)
                    .abs()
                    .atan2(f64::from(direction.x).abs()),
            );
        }

        let stacked_end = if flashlight {
            for (offset, object) in offsets.iter_mut().zip(list) {
                *offset = object.end_pos() + *offset;
            }
            offsets
        } else {
            Vec::new()
        };

        Self {
            stacked_end,
            radius: f64::from(radius),
            small_circle_bonus: (1.0 + (30.0 - f64::from(radius)) / 70.0).max(1.0),
            stacked,
            jump,
            lazy_jump,
            travel,
            lazy_travel,
            angle,
            vector_angle,
        }
    }
}

fn turn_angle(from: Pos, pivot: Pos, to: Pos) -> f64 {
    let (before, after) = (from - pivot, to - pivot);
    let cross = before.x * after.y - before.y * after.x;
    f64::from(cross).atan2(f64::from(before.dot(after))).abs()
}

fn trace_cursor(
    head: Pos,
    offset: Pos,
    slider: &SliderPath,
    checkpoints: &[Checkpoint],
    radius: f64,
) -> (f64, Pos) {
    let scale = f64::from(NORMALIZED_RADIUS) / radius;
    let lazy_end = head + offset + slider.lazy_end;
    let mut cursor = head + offset;
    let mut travelled = 0.0;
    for (index, checkpoint) in checkpoints.iter().enumerate() {
        let mut movement = head + checkpoint.offset + offset - cursor;
        let mut required = ASSUMED_SLIDER_RADIUS;
        if index + 1 == checkpoints.len() {
            let lazy_movement = lazy_end - cursor;
            if lazy_movement.length() < movement.length() {
                movement = lazy_movement;
            }
        } else if checkpoint.is_repeat {
            required = f64::from(NORMALIZED_RADIUS);
        }
        let length = scale * f64::from(movement.length());
        if length > required {
            let share = (length - required) / length;
            cursor += movement * share as f32;
            travelled += length * share;
        }
    }
    (travelled, cursor)
}

fn stack_heights(objects: &Objects, preempt: f64) -> Vec<i32> {
    let threshold = preempt.trunc() as f32 * objects.stack_leniency;
    let mut heights = vec![0; objects.list.len()];
    if objects.version >= 6 {
        stack_backwards(&objects.list, threshold, &mut heights);
    } else {
        stack_forwards(&objects.list, threshold, &mut heights);
    }
    heights
}

fn stack_backwards(list: &[Object], threshold: f32, heights: &mut [i32]) {
    for last in (1..list.len()).rev() {
        if heights[last] != 0 || list[last].is_spinner() {
            continue;
        }
        let mut top = last;
        let from_circle = !list[last].is_slider();
        for index in (0..last).rev() {
            let object = &list[index];
            if object.is_spinner() {
                continue;
            }
            if from_circle {
                let gap = i64::from(list[top].time as i32) - i64::from(object.end_time as i32);
                if gap as f32 > threshold {
                    break;
                }
                let end = object.end_pos();
                if object.is_slider() && end.distance(list[top].pos) < STACK_DISTANCE {
                    let shift = heights[top] - heights[index] + 1;
                    for stacked in index + 1..=last {
                        if end.distance(list[stacked].pos) < STACK_DISTANCE {
                            heights[stacked] -= shift;
                        }
                    }
                    break;
                }
                if object.pos.distance(list[top].pos) < STACK_DISTANCE {
                    heights[index] = heights[top] + 1;
                    top = index;
                }
            } else {
                if list[top].time - object.time > f64::from(threshold) {
                    break;
                }
                if object.end_pos().distance(list[top].pos) < STACK_DISTANCE {
                    heights[index] = heights[top] + 1;
                    top = index;
                }
            }
        }
    }
}

fn stack_forwards(list: &[Object], threshold: f32, heights: &mut [i32]) {
    for index in 0..list.len() {
        let object = &list[index];
        if heights[index] != 0 && !object.is_slider() {
            continue;
        }
        let path_end = object.path_end_pos();
        let mut time = object.end_time;
        let mut under_slider = 0;
        for later in index + 1..list.len() {
            if list[later].time - f64::from(threshold) > time {
                break;
            }
            if list[later].pos.distance(object.pos) < STACK_DISTANCE {
                heights[index] += 1;
                time = list[later].time;
            } else if list[later].pos.distance(path_end) < STACK_DISTANCE {
                under_slider += 1;
                heights[later] -= under_slider;
                time = list[later].time;
            }
        }
    }
}
