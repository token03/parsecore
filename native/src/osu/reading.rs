use std::f64::consts::PI;

use super::{geometry::Geometry, timing::Timing};
use crate::math::{reverse_lerp, smootherstep, strain_decay};

const WINDOW: f64 = 3000.0;
const DISTANCE_THRESHOLD: f64 = 150.0;
const MIN_PREEMPT: f64 = 450.0;
const ANGLE_WINDOW: f64 = 2000.0;
const HIDDEN_MULTIPLIER: f64 = 0.28;
const SKILL_MULTIPLIER: f64 = 2.5;
const REDUCED_DURATION: f64 = 60_000.0;

pub struct Reading {
    pub visible: Vec<f64>,
    pub hidden: Vec<f64>,
}

pub struct ReadingContext<'a> {
    pub geometry: &'a Geometry,
    pub timing: &'a Timing<'a>,
    pub preempt: f64,
    pub overall_difficulty: f64,
}

struct Visibility {
    is_far: Vec<f64>,
    angle_weight: Vec<f64>,
    stack_factor: Vec<f64>,
    alternation: Vec<f64>,
}

impl Visibility {
    fn new(geometry: &Geometry, timing: &Timing) -> Self {
        let far = |&distance: &f64| smootherstep(distance, 15.0, DISTANCE_THRESHOLD);
        let stack = |&distance: &f64| smootherstep(distance, 0.0, 50.0);
        let weight = |&delta: &f64| 1.0 - reverse_lerp(delta, 200.0, ANGLE_WINDOW);
        Self {
            is_far: geometry.lazy_jump.iter().map(far).collect(),
            stack_factor: geometry.lazy_jump.iter().map(stack).collect(),
            angle_weight: timing.adjusted_delta.iter().map(weight).collect(),
            alternation: alternations(&geometry.angle),
        }
    }
}

fn alternations(angles: &[Option<f64>]) -> Vec<f64> {
    let mut differences = vec![PI; angles.len()];
    for (difference, window) in differences.iter_mut().zip(angles.windows(4)) {
        let [Some(a), Some(b), Some(c), Some(d)] = *window else {
            continue;
        };
        let sharp = reverse_lerp(a.min(b).to_degrees(), 20.0, 5.0);
        let wide = reverse_lerp(a.max(b).to_degrees(), 60.0, 120.0);
        let weight = sharp * wide;
        let alternating = (c - a).abs() + (d - b).abs();
        *difference = PI * (1.0 - weight) + 0.1 * alternating * weight;
    }
    differences
}

impl ReadingContext<'_> {
    pub fn evaluate(&self) -> Reading {
        let count = self.timing.start.len();
        let visibility = Visibility::new(self.geometry, self.timing);
        let od_factor = 0.825 + self.overall_difficulty.max(0.0).powf(2.2) / 1125.0;
        let preempt = self.preempt / self.timing.clock_rate;
        let preempt_difficulty = (500.0 - preempt).max(0.0).powf(2.5) / 140_000.0;
        let hidden_preempt = preempt.powf(2.2) * 0.01;

        let mut visible = vec![0.0; count];
        let mut hidden = vec![0.0; count];
        for index in 1..count {
            let delta = self.timing.delta[index];
            let decay = strain_decay(0.8, delta);
            visible[index] = visible[index - 1] * decay;
            hidden[index] = hidden[index - 1] * decay;
            if index == 1 || self.timing.is_spinner(index) {
                continue;
            }

            let adjusted_delta = self.timing.adjusted_delta[index];
            let velocity = (self.geometry.lazy_jump[index] / adjusted_delta).max(1.0);
            let past = self.past_influence(index, preempt, &visibility);
            let density = self.visible_density(index, preempt);
            let exposure = self.angle_nerf(index, &visibility) * velocity;

            let next = visibility.is_far.get(index + 1).copied().unwrap_or(1.0);
            let crowding = past + density.sqrt() * next;
            let crowding = (crowding.powf(1.7) * 0.4 * exposure - 2.5).max(0.0);
            let crowding = if crowding > 0.0 {
                crowding.powf(0.45) * 2.4
            } else {
                0.0
            };
            let speed = preempt_difficulty * exposure;

            let invisible = (density + past).powf(3.3) * 3.0;
            let mut invisible =
                ((hidden_preempt + invisible) * exposure * 0.01).powf(0.4) * HIDDEN_MULTIPLIER;
            if self.is_hidden_stack(index, preempt) {
                invisible += HIDDEN_MULTIPLIER * 2500.0 / adjusted_delta.powf(1.5);
            }

            let bonus = if delta >= adjusted_delta {
                1.0 / (1.0 - decay)
            } else {
                1.0 / (1.0 - strain_decay(0.8, adjusted_delta))
            };
            let gain = bonus * od_factor * (1.0 - decay) * SKILL_MULTIPLIER;
            let seen = speed * speed.sqrt() + crowding * crowding.sqrt();
            visible[index] += seen.cbrt().powi(2) * gain;
            hidden[index] += (seen + invisible * invisible.sqrt()).cbrt().powi(2) * gain;
        }
        Reading { visible, hidden }
    }

    fn opacity(&self, distance: f64) -> f64 {
        let fade_in = 400.0 * (self.preempt / MIN_PREEMPT).min(1.0);
        ((self.preempt - distance) / fade_in).clamp(0.0, 1.0)
    }

    fn past_influence(&self, index: usize, preempt: f64, visibility: &Visibility) -> f64 {
        let Timing { start, time, .. } = self.timing;
        let mut influence = 0.0;
        for past in (1..index).rev() {
            let gap = start[index] - start[past];
            if gap > WINDOW || start[past] < start[index] - preempt {
                break;
            }
            influence +=
                self.opacity(time[index] - time[past]) * visibility.is_far[past] * time_nerf(gap);
        }
        influence
    }

    fn visible_density(&self, index: usize, preempt: f64) -> f64 {
        let Timing { start, time, .. } = self.timing;
        let mut density = 0.0;
        for next in index + 1..start.len() {
            let gap = start[next] - start[index];
            if gap > WINDOW || start[index] < start[next] - preempt {
                break;
            }
            density += self.opacity(time[next] - time[index]) * time_nerf(gap);
        }
        density
    }

    fn angle_nerf(&self, index: usize, visibility: &Visibility) -> f64 {
        const MAX_DIFFERENCE: f64 = PI / 6.0;
        let Some(angle) = self.geometry.angle[index] else {
            return 1.0;
        };
        let start = &self.timing.start;
        let mut repeats = 0.0;
        for past in (1..index).rev() {
            if let Some(past_angle) = self.geometry.angle[past] {
                let mut difference = (angle - past_angle).abs();
                if past + 3 <= index {
                    difference = difference.min(visibility.alternation[past]);
                }
                difference *= visibility.stack_factor[past];
                if difference < MAX_DIFFERENCE {
                    repeats += (3.0 * difference).cos() * visibility.angle_weight[past];
                }
            }
            if start[index] - start[past] >= ANGLE_WINDOW {
                break;
            }
        }
        (2.0 / repeats).clamp(0.2, 1.0)
    }

    fn is_hidden_stack(&self, index: usize, preempt: f64) -> bool {
        let Timing { start, time, .. } = self.timing;
        if self.geometry.lazy_jump[index] > f64::EPSILON
            || start[index - 1] <= start[index] - preempt
        {
            return false;
        }
        let default_fade_in = 400.0 * (self.preempt / MIN_PREEMPT).min(1.0);
        let fade_in = if self.timing.is_slider(index) {
            default_fade_in
        } else {
            self.preempt * 0.4
        };
        let since_appearing = self.preempt - (time[index] - time[index - 1]);
        since_appearing <= 0.0 || since_appearing >= fade_in + self.preempt * 0.3
    }
}

fn time_nerf(gap: f64) -> f64 {
    (2.0 - gap / (WINDOW / 2.0)).clamp(0.0, 1.0)
}

pub fn reduced_strains(strains: &[f64], timing: &Timing) -> Vec<f64> {
    let Some(first) = timing.start.get(1) else {
        return Vec::new();
    };
    let reduced = timing.start[1..].partition_point(|&start| start <= first + REDUCED_DURATION);
    strains[1..]
        .iter()
        .filter(|&&strain| strain > 0.0)
        .enumerate()
        .map(|(index, &strain)| {
            if index < reduced {
                strain * (1.0 + 9.0 * (index as f64 / reduced as f64)).log10()
            } else {
                strain
            }
        })
        .collect()
}
