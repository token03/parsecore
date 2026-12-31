use std::f64::consts::PI;

use super::{
    geometry::Geometry,
    timing::{Pace, Timing},
};
use crate::{
    math::{norm, reverse_lerp, smootherstep, smoothstep},
    pos::Pos,
};

const DIAMETER: f64 = 100.0;
const RADIUS: f64 = 50.0;
const SNAP_MULTIPLIER: f64 = 70.9;
const AGILITY_MULTIPLIER: f64 = 2.35;
const FLOW_MULTIPLIER: f64 = 242.0;
const TOTAL_MULTIPLIER: f64 = 1.12;
const SNAP_NORM_EXPONENT: f64 = 1.2;
const REPETITION_NOTES: usize = 6;

#[derive(Default)]
pub struct Aim {
    pub total: Vec<f64>,
    pub without_sliders: Vec<f64>,
    pub snap: Vec<f64>,
    pub agility: Vec<f64>,
    pub flow: Vec<f64>,
}

pub struct AimContext<'a> {
    pub geometry: &'a Geometry,
    pub timing: &'a Timing<'a>,
    pub pace: &'a [Pace],
    pub overall_difficulty: f64,
}

#[derive(Clone, Copy, Default)]
struct Movement {
    distance: f64,
    velocity: f64,
    last_distance: f64,
    last_velocity: f64,
    slider_velocity: f64,
}

struct Turn {
    repetition: f64,
    overlap: f64,
    same_middle: f64,
    flow_consistency: f64,
    rhythm_ratio: f64,
    rhythm_change: f64,
    angles: Option<(f64, f64)>,
    acuteness: f64,
}

impl AimContext<'_> {
    pub fn evaluate(&self, with_components: bool) -> Aim {
        let count = self.timing.start.len();
        let od_factor = 0.985 + self.overall_difficulty.max(0.0).powi(2) / 4000.0;
        let mut aim = Aim {
            total: vec![0.0; count],
            ..Aim::default()
        };
        if with_components {
            for component in [
                &mut aim.without_sliders,
                &mut aim.snap,
                &mut aim.agility,
                &mut aim.flow,
            ] {
                component.resize(count, 0.0);
            }
        }

        for index in 1..count {
            let decay = self.pace[index].aim_decay;
            let accumulate = |strains: &mut Vec<f64>, difficulty: f64| {
                strains[index] = strains[index - 1] * decay + difficulty * (1.0 - decay);
            };
            let agility = self.agility(index);
            let turn = self.can_aim(index).then(|| self.turn(index));
            let follows_slider = (index.saturating_sub(2)..=index)
                .any(|near| near > 0 && self.timing.is_slider(near));

            let (snap, flow) = self.snap_and_flow(index, turn.as_ref(), true);
            let total = combine(snap, agility, flow) * od_factor;
            accumulate(&mut aim.total, total);
            if with_components {
                let (snap, flow, total) = if follows_slider {
                    let (snap, flow) = self.snap_and_flow(index, turn.as_ref(), false);
                    (snap, flow, combine(snap, agility, flow) * od_factor)
                } else {
                    (snap, flow, total)
                };
                accumulate(&mut aim.without_sliders, total);
                accumulate(&mut aim.snap, snap);
                accumulate(&mut aim.agility, agility);
                accumulate(&mut aim.flow, flow);
            }
        }
        aim
    }

    fn can_aim(&self, index: usize) -> bool {
        index > 2 && !self.timing.is_spinner(index) && !self.timing.is_spinner(index - 1)
    }

    fn agility(&self, index: usize) -> f64 {
        const DISTANCE_CAP: f64 = 120.0;
        if self.timing.is_spinner(index) {
            return 0.0;
        }
        let geometry = self.geometry;
        let distance = geometry.lazy_travel[index - 1] + geometry.lazy_jump[index];
        let bonus = geometry.small_circle_bonus;
        distance.min(DISTANCE_CAP) / DISTANCE_CAP * 1000.0 / self.timing.adjusted_delta[index]
            * (bonus * bonus.sqrt())
            * self.pace[index].agility_bonus
    }

    fn snap_and_flow(&self, index: usize, turn: Option<&Turn>, with_sliders: bool) -> (f64, f64) {
        let Some(turn) = turn else {
            return (0.0, 0.0);
        };
        let movement = self.movement(index, with_sliders);
        (
            self.snap(index, turn, &movement),
            self.flow(index, turn, &movement),
        )
    }

    fn movement(&self, index: usize, with_sliders: bool) -> Movement {
        let geometry = self.geometry;
        let distances = if with_sliders {
            &geometry.lazy_jump
        } else {
            &geometry.jump
        };
        let delta = self.timing.adjusted_delta[index];
        let (distance, last_distance) = (distances[index], distances[index - 1]);
        let travelled = if with_sliders && self.timing.is_slider(index - 1) {
            geometry.lazy_travel[index - 1]
        } else {
            0.0
        };
        let slider_velocity = if with_sliders && self.timing.is_slider(index) {
            geometry.travel[index] / self.timing.travel_time[index]
        } else {
            0.0
        };
        Movement {
            distance,
            velocity: (distance + travelled) / delta,
            last_distance,
            last_velocity: last_distance / self.timing.adjusted_delta[index - 1],
            slider_velocity,
        }
    }

    fn turn(&self, index: usize) -> Turn {
        let geometry = self.geometry;
        let deltas = &self.timing.adjusted_delta;
        let (delta, last_delta) = (deltas[index], deltas[index - 1]);
        let stacked = &geometry.stacked;
        let angles = geometry.angle[index].zip(geometry.angle[index - 1]);

        let overlap = if index > 3 {
            let factor =
                |a: usize, b: usize| overlap_factor(stacked[a], stacked[b], geometry.radius);
            1.0 - factor(index, index - 1) * factor(index, index - 2) * factor(index - 1, index - 2)
        } else {
            1.0
        };
        let middle_distance = if index > 3 {
            stacked[index - 3].distance(stacked[index - 1])
        } else {
            1.0
        };
        Turn {
            repetition: angles.map_or(1.0, |angles| self.repetition(index, angles)),
            overlap,
            same_middle: 1.0 - 0.55 * f64::from((1.0 - middle_distance).max(0.0)),
            flow_consistency: angles.map_or(1.0, |(angle, last_angle)| {
                let turn = ((angle - last_angle).abs() / 2.0).sin() * 180.0;
                0.8 + (turn / (delta * 0.1) / 270.0).sqrt()
            }),
            rhythm_ratio: delta.min(last_delta) / delta.max(last_delta),
            rhythm_change: 1.0 + ((delta - last_delta).abs() / 50.0).powi(4).min(0.25),
            angles,
            acuteness: geometry.angle[index].map_or(0.0, acuteness),
        }
    }

    fn snap(&self, index: usize, turn: &Turn, movement: &Movement) -> f64 {
        let delta = self.timing.adjusted_delta[index];
        let mut difficulty = movement.velocity * turn.repetition;

        if let Some((angle, last_angle)) = turn.angles {
            let slowest = movement.velocity.min(movement.last_velocity);
            let mut acute = 0.0;
            let bpm = 30_000.0 / delta;
            if turn.rhythm_ratio > 0.8 && bpm > 300.0 {
                let acuteness = turn.acuteness;
                let novelty = 1.0 - acuteness.min(self::acuteness(last_angle).powi(3));
                acute = acuteness
                    * (0.08 + 0.92 * novelty)
                    * slowest
                    * smootherstep(bpm, 300.0, 400.0)
                    * smootherstep(movement.distance, 0.0, DIAMETER * 2.0);
            }

            let wideness = wideness(angle);
            let novelty = 1.0 - wideness.min(self::wideness(last_angle).powi(3));
            let wide_velocity = (movement.velocity * delta / self.pace[index].wide_angle_time)
                .min(movement.last_distance / self.pace[index - 1].wide_angle_time);
            let wide = wideness * (0.25 + 0.75 * novelty) * wide_velocity * turn.same_middle;

            difficulty += (acute * 2.41).max(wide * 9.67);
            difficulty += slowest
                * wiggle(movement.distance, angle)
                * wiggle(movement.last_distance, last_angle)
                * 1.02;
        }

        difficulty += self.velocity_change(index, movement) * turn.rhythm_ratio.powi(2) * 0.9;
        difficulty += 1.5
            * if movement.slider_velocity < 1.0 {
                movement.slider_velocity
            } else {
                movement.slider_velocity.powf(0.75)
            };
        difficulty * self.geometry.small_circle_bonus * self.pace[index].snap_bonus
    }

    fn flow(&self, index: usize, turn: &Turn, movement: &Movement) -> f64 {
        let spacing = smootherstep(movement.distance, 0.0, RADIUS);
        if spacing == 0.0 {
            return 0.0;
        }
        let mut difficulty = movement.velocity
            * self.geometry.small_circle_bonus.sqrt()
            * turn.rhythm_change
            * turn.flow_consistency;
        difficulty += movement.velocity * turn.acuteness * turn.overlap;
        difficulty += self.velocity_change(index, movement) * turn.overlap * 0.52;
        difficulty += movement.slider_velocity;
        difficulty.powf(1.45) * spacing
    }

    fn velocity_change(&self, index: usize, movement: &Movement) -> f64 {
        let deltas = &self.timing.adjusted_delta;
        let velocity = movement.distance / deltas[index];
        let last_velocity = movement.last_velocity;
        let fastest = velocity.max(last_velocity);
        if fastest == 0.0 {
            return 0.0;
        }
        let change = (last_velocity - velocity).abs();
        let cap = DIAMETER * 1.25 / deltas[index].min(deltas[index - 1]);
        change.min(cap) * smoothstep(change / fastest, 0.0, 1.0)
    }

    fn repetition(&self, index: usize, (angle, last_angle): (f64, f64)) -> f64 {
        let deltas = &self.timing.adjusted_delta;
        let vector_angles = &self.geometry.vector_angle;
        let delta = deltas[index];
        let mut repeats = 0.0;
        for past in (1..index).rev().take(REPETITION_NOTES) {
            if delta.max(deltas[past]) > 1.1 * delta.min(deltas[past]) {
                break;
            }
            if let (Some(vector), Some(past_vector)) = (vector_angles[index], vector_angles[past]) {
                let difference = (vector - past_vector).abs();
                if difference < PI / 16.0 {
                    repeats += (8.0 * difference).cos();
                }
            }
        }
        let novelty = (0.5 / repeats).min(1.0).powi(2);
        let stack = smootherstep(self.geometry.lazy_jump[index], 0.0, DIAMETER);
        let similarity = (2.0 * ((angle - last_angle).abs() * stack).min(PI / 4.0)).cos();
        let nerf = 0.15 * acuteness(last_angle) * similarity;
        (1.0 - nerf + nerf * novelty * 0.5 * stack).powi(2)
    }
}

fn combine(snap: f64, agility: f64, flow: f64) -> f64 {
    let snap = snap * SNAP_MULTIPLIER;
    let agility = agility * AGILITY_MULTIPLIER;
    let flow = flow * FLOW_MULTIPLIER;
    let snap = if snap == 0.0 {
        agility
    } else {
        norm(SNAP_NORM_EXPONENT, [snap, agility])
    };
    if snap == 0.0 && flow == 0.0 {
        return 0.0;
    }
    let snap_probability = if flow == 0.0 {
        0.0
    } else {
        1.0 / (1.0 + (snap / flow).powf(7.27))
    };
    (snap * snap_probability + flow * (1.0 - snap_probability)) * TOTAL_MULTIPLIER
}

fn wiggle(distance: f64, angle: f64) -> f64 {
    let sharpness = smootherstep(angle, 110_f64.to_radians(), 60_f64.to_radians());
    if sharpness == 0.0 || distance <= RADIUS || distance >= DIAMETER * 3.0 {
        return 0.0;
    }
    smootherstep(distance, RADIUS, DIAMETER)
        * reverse_lerp(distance, DIAMETER * 3.0, DIAMETER).powf(1.8)
        * sharpness
}

fn wideness(angle: f64) -> f64 {
    smoothstep(angle, 40_f64.to_radians(), 140_f64.to_radians())
}

fn acuteness(angle: f64) -> f64 {
    smoothstep(angle, 140_f64.to_radians(), 40_f64.to_radians())
}

fn overlap_factor(a: Pos, b: Pos, radius: f64) -> f64 {
    let gap = (f64::from(a.distance(b)) - radius).max(0.0) / radius;
    (1.0 - gap * gap).clamp(0.0, 1.0)
}
