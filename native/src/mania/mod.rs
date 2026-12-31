mod events;
mod order;

pub use events::Strains;
use order::legacy_sort;

use crate::{
    aggregate::{DECAY_WEIGHT, SECTION, section_peaks, weighted_sum},
    beatmap::{Beatmap, HitKind},
    curve::Curve,
    math::{logistic, strain_decay},
    settings::Settings,
};

const DIFFICULTY_MULTIPLIER: f64 = 0.018;
const INDIVIDUAL_DECAY: f64 = 0.125;
const OVERALL_DECAY: f64 = 0.3;
const MAX_COLUMNS: f32 = 18.0;

#[derive(Clone, Copy, Debug)]
struct Note {
    start: f64,
    end: f64,
    column: usize,
    sort_time: i32,
}

#[derive(Clone, Debug)]
pub struct Difficulty {
    pub stars: f64,
    multiplier: f64,
}

pub struct Calculator {
    notes: Vec<Note>,
    columns: usize,
    max_combo: u32,
    holds: u32,
}

#[derive(Clone, Copy)]
struct Held {
    start: f64,
    end: f64,
    is_context: bool,
}

struct Step {
    index: usize,
    hold_factor: f64,
    release_bonus: f64,
    column_delta: Option<f64>,
    individual: f64,
    overall: f64,
}

impl Calculator {
    pub fn new(map: &Beatmap) -> Self {
        let columns = map.cs.round_ties_even().clamp(1.0, MAX_COLUMNS);
        let column_width = 512.0 / columns;
        let mut curve = Curve::default();
        let (mut max_combo, mut holds) = (0, 0);
        let mut notes: Vec<Note> = map
            .objects
            .iter()
            .map(|object| {
                let duration = match &object.kind {
                    HitKind::Circle => None,
                    HitKind::Spinner { duration } | HitKind::Hold { duration } => Some(*duration),
                    HitKind::Slider(slider) => {
                        let points = &map.control_points[slider.points.clone()];
                        curve.rebuild(points, slider.length, false);
                        let (slider_velocity, _) = map.velocity_at(object.time);
                        let velocity = 100.0 * map.slider_multiplier * slider_velocity
                            / map.beat_length_at(object.time);
                        Some(f64::from(slider.spans) * curve.length() / velocity)
                    }
                };
                max_combo += 1;
                if let Some(duration) = duration {
                    max_combo += (duration / 100.0) as u32;
                    holds += 1;
                }
                Note {
                    start: object.time,
                    sort_time: object.time.round_ties_even() as i32,
                    end: object.time + duration.unwrap_or(0.0),
                    column: (object.pos.x / column_width).floor().min(columns - 1.0) as usize,
                }
            })
            .collect();
        legacy_sort(&mut notes, |note| note.sort_time);
        Self {
            notes,
            columns: columns as usize,
            max_combo,
            holds,
        }
    }

    pub fn max_combo(&self) -> u32 {
        self.max_combo
    }

    pub fn difficulties(&self, settings: &[Settings]) -> Vec<Difficulty> {
        let mut rated: Vec<(f64, f64)> = Vec::new();
        settings
            .iter()
            .map(|settings| {
                let clock_rate = settings.clock_rate;
                let known = rated.iter().find(|(rate, _)| *rate == clock_rate);
                let stars = known.map(|&(_, stars)| stars).unwrap_or_else(|| {
                    let stars = self.stars(clock_rate);
                    rated.push((clock_rate, stars));
                    stars
                });
                Difficulty {
                    stars,
                    multiplier: if settings.mods.easy() { 0.5 } else { 1.0 },
                }
            })
            .collect()
    }

    pub fn max_performance(&self, difficulty: &Difficulty, lazer: bool) -> f64 {
        let objects = self.notes.len() as u32;
        if objects == 0 {
            return 0.0;
        }
        let hits = f64::from(if lazer { objects + self.holds } else { objects });
        8.0 * (difficulty.stars - 0.15).max(0.05).powf(2.2)
            * (1.0 + 0.1 * (hits / 1500.0).min(1.0))
            * difficulty.multiplier
    }

    pub fn strains(&self, settings: &Settings) -> Strains {
        Strains::new(self, settings.clock_rate)
    }

    fn stars(&self, clock_rate: f64) -> f64 {
        let count = self.notes.len().saturating_sub(1);
        let mut start = Vec::with_capacity(count);
        let mut individual = Vec::with_capacity(count);
        let mut overall = Vec::with_capacity(count);
        self.walk(clock_rate, |step| {
            start.push(self.notes[step.index].start / clock_rate);
            individual.push(step.individual);
            overall.push(step.overall);
        });
        let strains: Vec<f64> = individual
            .iter()
            .zip(&overall)
            .map(|(a, b)| a + b)
            .collect();
        let peaks = section_peaks([&strains], &start, SECTION, |index, elapsed| {
            [individual[index] * strain_decay(INDIVIDUAL_DECAY, elapsed)
                + overall[index] * strain_decay(OVERALL_DECAY, elapsed)]
        });
        weighted_sum(peaks.into_iter().flatten(), DECAY_WEIGHT) * DIFFICULTY_MULTIPLIER
    }

    fn walk(&self, clock_rate: f64, mut visit: impl FnMut(Step)) {
        let mut held: Vec<Option<Held>> = vec![None; self.columns];
        let mut columns = vec![0.0; self.columns];
        let (mut highest, mut overall) = (0.0_f64, 1.0);
        let mut latest_end = f64::NEG_INFINITY;
        let mut last_delta = (0.0, 1.0);
        for (index, note) in self.notes.iter().enumerate() {
            let (start, end) = (note.start / clock_rate, note.end / clock_rate);
            let previous = held[note.column];
            let mut hold_factor = 1.0;
            let mut overlaps = false;
            let mut closest_release = (end - start).abs();
            if latest_end > start + 1.0 {
                for other in held.iter().flatten().filter(|other| other.is_context) {
                    if start > other.start + 1.0 {
                        if other.end > end + 1.0 {
                            hold_factor = 1.25;
                        }
                        overlaps |= other.end > start + 1.0 && end > other.end + 1.0;
                    }
                    closest_release = closest_release.min((end - other.end).abs());
                }
            }
            held[note.column] = Some(Held {
                start,
                end,
                is_context: index > 0,
            });
            if index == 0 {
                continue;
            }
            latest_end = latest_end.max(end);
            let release_bonus = if overlaps {
                logistic(closest_release, 30.0, 0.27, 1.0)
            } else {
                0.0
            };

            let delta = (note.start - self.notes[index - 1].start) / clock_rate;
            if delta != last_delta.0 {
                last_delta = (delta, strain_decay(OVERALL_DECAY, delta));
            }
            let column_delta = previous.map(|previous| start - previous.start);
            let column = &mut columns[note.column];
            if *column > 0.0 {
                *column *= strain_decay(INDIVIDUAL_DECAY, column_delta.unwrap_or(start));
            }
            *column += 2.0 * hold_factor;
            highest = if delta <= 1.0 {
                highest.max(*column)
            } else {
                *column
            };
            overall = overall * last_delta.1 + (1.0 + release_bonus) * hold_factor;
            visit(Step {
                index,
                hold_factor,
                release_bonus,
                column_delta,
                individual: highest,
                overall,
            });
        }
    }
}
