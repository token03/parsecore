mod field;
mod random;

use field::{Fruits, Reach, catch_width, reaches};

use crate::{
    aggregate::{section_peaks, weighted_sum},
    beatmap::Beatmap,
    math::strain_decay,
    settings::{Mods, PREEMPT, Settings},
};

const DIFFICULTY_MULTIPLIER: f64 = 4.59;
const HALF_CATCHER_WIDTH: f32 = 41.0;
const POSITIONING_ERROR: f32 = 16.0;
const FRUIT_RADIUS: f32 = 41.0;
const SECTION: f64 = 750.0;
const DECAY_WEIGHT: f64 = 0.94;
const STRAIN_DECAY: f64 = 0.2;
const MIN_INTERVAL: f64 = 40.0;
const MAX_REPEATS: usize = 10;

#[derive(Clone, Debug)]
pub struct Difficulty {
    pub stars: f64,
    preempt: f64,
    mods: Mods,
}

pub struct Strains {
    pub time: Vec<f64>,
    pub x: Vec<f32>,
    pub movement: Vec<f64>,
    pub distance: Vec<f64>,
    pub anti_flow: Vec<f64>,
    pub dash: Vec<f64>,
}

pub struct Calculator<'a> {
    map: &'a Beatmap,
    fruits: Fruits,
}

#[derive(Clone, Copy)]
struct Step {
    time: f64,
    previous_time: f64,
    object: usize,
    moved: f32,
    distance: f64,
    exact: f32,
    reach: Reach,
}

struct Movement {
    start: Vec<f64>,
    strains: Vec<f64>,
    components: Vec<Components>,
}

#[derive(Clone, Copy)]
struct Components {
    total: f64,
    distance: f64,
    anti_flow: f64,
    dash: f64,
}

impl<'a> Calculator<'a> {
    pub fn new(map: &'a Beatmap) -> Result<Self, String> {
        Ok(Self {
            map,
            fruits: Fruits::new(map)?,
        })
    }

    pub fn max_combo(&self) -> u32 {
        self.fruits.regular.len() as u32
    }

    pub fn difficulties(&self, settings: &[Settings]) -> Vec<Difficulty> {
        let mut results: Vec<Option<Difficulty>> = vec![None; settings.len()];
        for first in 0..settings.len() {
            if results[first].is_some() {
                continue;
            }
            let steps = self.steps(&settings[first]);
            for second in first..settings.len() {
                if results[second].is_some() || !same_field(&settings[first], &settings[second]) {
                    continue;
                }
                let clock_rate = settings[second].clock_rate;
                let stars = stars(&steps, clock_rate);
                for third in second..settings.len() {
                    if results[third].is_none()
                        && same_field(&settings[second], &settings[third])
                        && settings[third].clock_rate == clock_rate
                    {
                        results[third] = Some(Difficulty {
                            stars,
                            preempt: settings[third].ar.map_window(PREEMPT, clock_rate)
                                / clock_rate,
                            mods: settings[third].mods,
                        });
                    }
                }
            }
        }
        results.into_iter().flatten().collect()
    }

    pub fn max_performance(&self, difficulty: &Difficulty) -> f64 {
        if self.max_combo() == 0 {
            return 0.0;
        }
        let combo = f64::from(self.max_combo());
        let ar = if difficulty.preempt > 1200.0 {
            (1800.0 - difficulty.preempt) / 120.0
        } else {
            (1200.0 - difficulty.preempt) / 150.0 + 5.0
        };
        let long_map_bonus = if combo > 2500.0 {
            (combo / 2500.0).log10() * 0.475
        } else {
            0.0
        };
        let length_bonus = 0.95 + 0.3 * (combo / 2500.0).min(1.0) + long_map_bonus;
        let ar_factor = 1.0
            + 0.1 * (ar - 9.0).max(0.0)
            + 0.1 * (ar - 10.0).max(0.0)
            + 0.025 * (8.0 - ar).max(0.0);
        let hidden_factor = if !difficulty.mods.hidden() {
            1.0
        } else if ar <= 10.0 {
            1.05 + 0.075 * (10.0 - ar)
        } else {
            1.01 + 0.04 * (11.0 - ar.min(11.0))
        };
        (5.0 * (difficulty.stars / 0.0049).max(1.0) - 4.0).powi(2) / 100_000.0
            * length_bonus
            * ar_factor
            * hidden_factor
            * if difficulty.mods.flashlight() {
                1.35 * length_bonus
            } else {
                1.0
            }
    }

    pub fn strains(&self, settings: &Settings) -> Strains {
        let steps = self.steps(settings);
        let movement = Movement::new(&steps, settings.clock_rate, true);
        let objects = &self.map.objects;
        let hardest = |value: &dyn Fn(usize) -> f64| {
            let mut values = vec![0.0_f64; objects.len()];
            for (index, step) in steps.iter().enumerate() {
                let hardest = &mut values[step.object];
                *hardest = hardest.max(value(index));
            }
            values
        };
        Strains {
            time: objects.iter().map(|object| object.time).collect(),
            x: objects.iter().map(|object| object.pos.x).collect(),
            movement: hardest(&|index| movement.strains[index]),
            distance: hardest(&|index| movement.components[index].distance),
            anti_flow: hardest(&|index| movement.components[index].anti_flow),
            dash: hardest(&|index| movement.components[index].dash),
        }
    }

    fn steps(&self, settings: &Settings) -> Vec<Step> {
        let fruits = if settings.mods.hard_rock() {
            &self.fruits.hard_rock
        } else {
            &self.fruits.regular
        };
        let cs = settings.cs as f32;
        let half_width = catch_width(settings.cs) * 0.5 * (1.0 - (cs - 5.5).max(0.0) * 0.0625);
        let scale = HALF_CATCHER_WIDTH / half_width;
        let leeway = HALF_CATCHER_WIDTH - POSITIONING_ERROR;
        let mut catcher = None;
        fruits
            .windows(2)
            .zip(reaches(fruits, settings.cs))
            .map(|(pair, reach)| {
                let (last_x, x) = (pair[0].x * scale, pair[1].x * scale);
                let from = catcher.unwrap_or(last_x);
                let to = from.clamp(x - leeway, x + leeway);
                catcher = Some(if reach.needs_hyper_dash { x } else { to });
                Step {
                    time: pair[1].time,
                    previous_time: pair[0].time,
                    object: pair[1].object,
                    moved: to - from,
                    distance: f64::from((to - from).abs()).powf(1.3) / 510.0,
                    exact: x - from,
                    reach,
                }
            })
            .collect()
    }
}

impl Movement {
    fn new(steps: &[Step], clock_rate: f64, with_components: bool) -> Self {
        let interval =
            |step: &Step| ((step.time - step.previous_time) / clock_rate).max(MIN_INTERVAL);
        let intervals: Vec<f64> = steps.iter().map(interval).collect();
        let mut movement = Self {
            start: steps.iter().map(|step| step.time / clock_rate).collect(),
            strains: Vec::with_capacity(steps.len()),
            components: if with_components {
                Vec::with_capacity(steps.len())
            } else {
                Vec::new()
            },
        };
        let mut strain = 0.0;
        for (index, step) in steps.iter().enumerate() {
            let components = Components::new(steps, &intervals, index, clock_rate);
            let delta = (step.time - step.previous_time) / clock_rate;
            strain = strain * strain_decay(STRAIN_DECAY, delta) + components.total;
            movement.strains.push(strain);
            if with_components {
                movement.components.push(components);
            }
        }
        movement
    }
}

impl Components {
    fn new(steps: &[Step], intervals: &[f64], index: usize, clock_rate: f64) -> Self {
        let step = &steps[index];
        let interval = intervals[index];
        let weighted_time = interval + 13.0 + 3.0 / clock_rate;
        let previous = index.checked_sub(1).map(|index| &steps[index]);

        let distance = step.distance;
        let mut anti_flow = 0.0;
        let mut spacing = 0.0;
        if step.moved.abs() > 0.1 {
            let turned_from = previous.filter(|previous| {
                previous.moved.abs() > 0.1 && previous.moved.signum() != step.moved.signum()
            });
            if let Some(previous) = turned_from {
                let bonus = f64::from(step.moved.abs().min(50.0) / 50.0);
                let flow = f64::from(previous.moved.abs().min(70.0) / 70.0).max(0.38);
                anti_flow = 21.0 / (intervals[index - 1] + 16.0).sqrt()
                    * bonus
                    * flow
                    * (1.0 - (weighted_time / 1000.0).powi(3)).max(0.0);
            }
            spacing = 12.5 * f64::from(step.moved.abs().min(FRUIT_RADIUS * 2.0))
                / f64::from(FRUIT_RADIUS * 6.0)
                / weighted_time.sqrt();
        }

        let repetition = 0.7_f64.powi(repeated_spacings(steps, intervals, index));
        let mut total = (distance + anti_flow + spacing) * repetition;
        let mut dash = 0.0;
        let reach = step.reach;
        if reach.needs_hyper_dash {
            dash = f64::from(step.exact.abs()) / weighted_time;
        } else if reach.distance_to_hyper_dash <= 20.0 {
            let edge = f64::from((20.0 - reach.distance_to_hyper_dash) / 20.0);
            let edge_bonus = 5.7 * edge * ((interval * clock_rate).min(265.0) / 265.0).powf(1.5);
            dash = total * edge_bonus;
            total *= 1.0 + edge_bonus;
        }
        if alternates_in_place(steps, intervals, index) {
            total = 0.0;
        }
        Self {
            total: total / weighted_time,
            distance: distance * repetition / weighted_time,
            anti_flow: anti_flow * repetition / weighted_time,
            dash: dash / weighted_time,
        }
    }
}

fn repeated_spacings(steps: &[Step], intervals: &[f64], index: usize) -> i32 {
    let moved = steps[index].moved;
    if moved == 0.0 {
        return 0;
    }
    let spacing = f64::from(moved) / intervals[index];
    (0..index)
        .rev()
        .take(MAX_REPEATS)
        .take_while(|&past| {
            let past_moved = steps[past].moved;
            let past_spacing = f64::from(past_moved) / intervals[past];
            past_moved != 0.0
                && past_moved.signum() == moved.signum()
                && (spacing / past_spacing - 1.0).abs() <= 0.05
        })
        .count() as i32
}

fn alternates_in_place(steps: &[Step], intervals: &[f64], index: usize) -> bool {
    let Some(first) = index.checked_sub(2) else {
        return false;
    };
    steps[index].exact.abs() <= HALF_CATCHER_WIDTH * 2.0
        && steps[first..=index]
            .windows(2)
            .all(|pair| (pair[0].exact + pair[1].exact).abs() < f32::EPSILON)
        && intervals[first..=index]
            .windows(2)
            .all(|pair| (pair[0] - pair[1]).abs() < f64::EPSILON)
}

fn stars(steps: &[Step], clock_rate: f64) -> f64 {
    let Movement { start, strains, .. } = Movement::new(steps, clock_rate, false);
    let peaks = section_peaks([&strains], &start, SECTION, |index, elapsed| {
        [strains[index] * strain_decay(STRAIN_DECAY, elapsed)]
    });
    weighted_sum(peaks.into_iter().flatten(), DECAY_WEIGHT).sqrt() * DIFFICULTY_MULTIPLIER
}

fn same_field(a: &Settings, b: &Settings) -> bool {
    a.cs == b.cs && a.mods.hard_rock() == b.mods.hard_rock()
}
