use super::{
    geometry::Geometry,
    timing::{MIN_DELTA, Pace, Timing},
};
use crate::math::{logistic, reverse_lerp};

const SKILL_MULTIPLIER: f64 = 1.16;
const MIN_BONUS_DELTA: f64 = 75.0;
const HISTORY_TIME: f64 = 5000.0;
const HISTORY_OBJECTS: usize = 32;
const MIN_RHYTHM_DELTA: f64 = 1e-7;

pub struct Speed {
    pub tap: Vec<f64>,
    pub rhythm: Vec<f64>,
}

impl Speed {
    pub fn strains(&self) -> Vec<f64> {
        let strains = self.tap.iter().zip(&self.rhythm);
        strains.map(|(tap, rhythm)| tap * rhythm).collect()
    }
}

pub fn evaluate(geometry: &Geometry, timing: &Timing, pace: &[Pace], hit_window: f64) -> Speed {
    let count = timing.start.len();
    let feasibility: Vec<f64> = (0..count)
        .map(|index| {
            if index == 0 || index + 1 == count {
                0.0
            } else {
                double_tap_feasibility(geometry, timing, hit_window, index, index + 1)
            }
        })
        .collect();

    let mut tap = vec![0.0; count];
    for index in 1..count {
        let Pace {
            speed_decay,
            speed_bonus,
            ..
        } = pace[index];
        tap[index] = tap[index - 1] * speed_decay;
        if !timing.is_spinner(index) {
            let delta = timing.adjusted_delta[index];
            let delta = delta / (delta / hit_window / 0.93).clamp(0.92, 1.0);
            let stream_bonus = if delta < MIN_BONUS_DELTA {
                0.75 * ((MIN_BONUS_DELTA - delta) / 40.0).powi(2)
            } else {
                0.0
            };
            let difficulty = (1.0 + stream_bonus) * 1000.0 / delta * speed_bonus;
            tap[index] +=
                difficulty * (1.0 - feasibility[index]) * (1.0 - speed_decay) * SKILL_MULTIPLIER;
        }
    }
    let rhythm = Rhythm::new(geometry, timing, hit_window, feasibility).evaluate();
    Speed { tap, rhythm }
}

fn double_tap_feasibility(
    geometry: &Geometry,
    timing: &Timing,
    hit_window: f64,
    index: usize,
    next: usize,
) -> f64 {
    let overlap = reverse_lerp(geometry.lazy_jump[index], 100.0, 50.0).powi(2);
    if overlap == 0.0 {
        return 0.0;
    }
    let hit_window = if timing.is_spinner(index) {
        0.0
    } else {
        hit_window
    };
    let delta = timing.delta[index].max(1.0);
    let difference = (timing.delta[next].max(1.0) - delta).abs();
    let speed_ratio = delta / delta.max(difference);
    let window_ratio = (delta / hit_window).min(1.0).powi(5);
    1.0 - speed_ratio.powf(overlap * (1.0 - window_ratio))
}

#[derive(Clone, Copy)]
struct Transition {
    delta: f64,
    last_delta: f64,
    difficulty: f64,
}

#[derive(Clone, Copy)]
struct Island {
    delta: i32,
    size: i32,
    occurrences: i32,
}

impl Island {
    const UNSET: Self = Self {
        delta: i32::MAX,
        size: 1,
        occurrences: 1,
    };

    fn new(delta: f64) -> Self {
        Self {
            delta: (delta as i32).max(MIN_DELTA as i32),
            ..Self::UNSET
        }
    }

    fn has_similar_delta(self, other: Self, epsilon: f64) -> bool {
        f64::from((self.delta - other.delta).abs()) < epsilon
    }

    fn matches(self, other: Self, epsilon: f64) -> bool {
        self.size == other.size && self.has_similar_delta(other, epsilon)
    }

    fn has_same_polarity(self, other: Self, epsilon: f64) -> bool {
        self.size > 1
            && other.size > 1
            && self.size % 2 == other.size % 2
            && self.has_similar_delta(other, epsilon)
    }
}

struct Rhythm<'a> {
    geometry: &'a Geometry,
    timing: &'a Timing<'a>,
    hit_window: f64,
    epsilon: f64,
    feasibility: Vec<f64>,
    transitions: Vec<Transition>,
}

impl<'a> Rhythm<'a> {
    fn new(
        geometry: &'a Geometry,
        timing: &'a Timing,
        hit_window: f64,
        feasibility: Vec<f64>,
    ) -> Self {
        let mut rhythm = Self {
            geometry,
            timing,
            hit_window,
            epsilon: hit_window * 0.3,
            feasibility,
            transitions: Vec::new(),
        };
        rhythm.transitions = (0..timing.start.len())
            .map(|index| rhythm.transition(index.saturating_sub(1), index))
            .collect();
        rhythm
    }

    fn evaluate(&self) -> Vec<f64> {
        let count = self.timing.start.len();
        let mut rhythm = vec![0.0; count];
        let mut islands = Vec::with_capacity(HISTORY_OBJECTS);
        let mut first_recent = 1;
        for index in 1..count {
            let start = &self.timing.start;
            while start[index] - start[first_recent] >= HISTORY_TIME {
                first_recent += 1;
            }
            if !self.timing.is_spinner(index) {
                let complexity = self.complexity(index, first_recent, &mut islands);
                rhythm[index] = (4.0 + complexity * 0.95).sqrt() / 2.0;
            }
        }
        rhythm
    }

    fn transition(&self, last: usize, index: usize) -> Transition {
        let timing = self.timing;
        let delta = timing.delta[index].max(MIN_RHYTHM_DELTA);
        let last_delta = timing.delta[last].max(MIN_RHYTHM_DELTA);
        let ratio = last_delta.max(delta) / last_delta.min(delta);
        let window_penalty = ((last_delta - delta).abs() / self.epsilon - 1.0).clamp(0.0, 1.0);
        let mut difficulty =
            effective_ratio(ratio) * window_penalty * (2.0 - ratio / 8.0).clamp(0.0, 1.0);
        if timing.is_slider(last) {
            for release in [timing.min_jump_time[index], timing.since_last_end[index]] {
                let ratio = release.max(delta) / release.min(delta);
                difficulty = difficulty.min(effective_ratio(ratio));
            }
        }
        Transition {
            delta,
            last_delta,
            difficulty,
        }
    }

    fn complexity(&self, index: usize, first_recent: usize, islands: &mut Vec<Island>) -> f64 {
        let timing = self.timing;
        let epsilon = self.epsilon;
        let history = (index - 1).min(HISTORY_OBJECTS);
        let window = history.saturating_sub(2).min(index - first_recent);
        let Some(first) = (index - 1).checked_sub(window).filter(|&first| first > 1) else {
            return 0.0;
        };

        islands.clear();
        let mut island = Island::UNSET;
        let mut last_island = Island::UNSET;
        let mut sum = 0.0;
        let mut start_difficulty = 0.0;
        let mut counting = false;
        let mut last = first;
        let mut before_last = first - 1;
        for current in first + 1..index {
            if timing.is_spinner(current) {
                continue;
            }
            let transition = if last + 1 == current {
                self.transitions[current]
            } else {
                self.transition(last, current)
            };
            let Transition {
                delta, last_delta, ..
            } = transition;
            let mut difficulty = transition.difficulty;
            let change = (last_delta - delta).abs();
            let speeds_up = last_delta > delta + epsilon;

            if island.delta == i32::MAX {
                island = Island::new(delta);
            }
            if change < epsilon {
                island.size += 1;
            }

            if counting && change > epsilon {
                if timing.is_slider(current) {
                    difficulty *= 0.5;
                }
                if island.has_same_polarity(last_island, epsilon) {
                    difficulty *= 0.5;
                }
                let delta_before_last = timing.delta[before_last].max(MIN_RHYTHM_DELTA);
                if speeds_up && delta_before_last > last_delta + epsilon {
                    difficulty *= 0.125;
                }
                if last_island.size == island.size {
                    difficulty *= 0.5;
                }
                if speeds_up {
                    difficulty *= 0.65;
                }

                match islands
                    .iter_mut()
                    .find(|other| other.matches(island, epsilon))
                {
                    Some(known) => {
                        if last_island.matches(island, epsilon) {
                            known.occurrences += 1;
                        }
                        if known.occurrences > 1 {
                            let occurrences = f64::from(known.occurrences);
                            let power = logistic(f64::from(island.delta), 58.33, 0.24, 2.75);
                            difficulty *= (3.0 / occurrences).min(occurrences.recip().powf(power));
                        }
                    }
                    None => islands.push(island),
                }

                let feasibility = if last + 1 == current {
                    self.feasibility[last]
                } else {
                    double_tap_feasibility(self.geometry, timing, self.hit_window, last, current)
                };
                difficulty *= 1.0 - feasibility * 0.75;

                let age = timing.start[index] - timing.start[current];
                let position = (history + current - index) as f64 / history as f64;
                let recency = position.min((HISTORY_TIME - age) / HISTORY_TIME);
                sum += recency
                    * if island.size > 1 {
                        (difficulty * start_difficulty).sqrt()
                    } else {
                        0.7
                    };

                start_difficulty = difficulty;
                counting = last_delta + epsilon >= delta;
                last_island = island;
                island = Island::new(delta);
            } else if speeds_up {
                counting = true;
                if timing.is_slider(current) {
                    difficulty *= 0.6;
                }
                if timing.is_slider(last) {
                    difficulty *= 0.6;
                }
                start_difficulty = difficulty;
                island = Island::new(delta);
            }
            before_last = last;
            last = current;
        }
        sum * reverse_lerp(f64::from(island.size), 22.0, 3.0)
    }
}

fn effective_ratio(ratio: f64) -> f64 {
    let x = (1.0 - 2.0 * (ratio.fract() - 0.5).abs()).clamp(0.0, 1.0);
    1.0 + 26.0 * (x * x * (3.0 - 2.0 * x)).min(0.5)
}
