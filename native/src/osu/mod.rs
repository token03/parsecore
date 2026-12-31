mod aim;
mod flashlight;
mod geometry;
mod reading;
mod speed;
mod timing;

use aim::{Aim, AimContext};
use geometry::{Geometry, Objects};
use reading::{Reading, ReadingContext, reduced_strains};
use speed::Speed;
use timing::{Pace, Timing};

use crate::{
    aggregate::{aim_difficulty, harmonic_sum, isolated_peak_sum},
    beatmap::Beatmap,
    math::{erf, erf_inv, norm},
    pos::Pos,
    settings::{DifficultyRange, Settings},
};

const GREAT: DifficultyRange = DifficultyRange(80.0, 50.0, 20.0);
const OK: DifficultyRange = DifficultyRange(140.0, 100.0, 60.0);
const NORM_EXPONENT: f64 = 1.1;
const PERFORMANCE_MULTIPLIER: f64 = 1.12;
const SPEED_HARMONIC_SCALE: f64 = 20.0;

#[derive(Clone, Debug)]
pub struct Difficulty {
    pub stars: f64,
    pub aim: f64,
    pub speed: f64,
    pub reading: f64,
    pub flashlight: Option<f64>,
    pub speed_notes: f64,
    pub overall_difficulty: f64,
    cognition: f64,
    great_window: f64,
    ok_window: f64,
}

pub struct Factors {
    pub stars: f64,
    pub aim: f64,
    pub speed: f64,
    pub slider: f64,
    pub snap: f64,
    pub agility: f64,
    pub flow: f64,
    pub tap: f64,
    pub rhythm: f64,
}

pub struct Strains {
    pub time: Vec<f64>,
    pub pos: Vec<Pos>,
    pub aim: Aim,
    pub speed: Speed,
    pub reading: Vec<f64>,
}

pub struct Calculator {
    objects: Objects,
}

struct Shared<'a> {
    settings: Settings,
    timing: Timing<'a>,
    pace: Vec<Pace>,
    great_window: f64,
    overall_difficulty: f64,
}

impl<'a> Shared<'a> {
    fn new(objects: &'a Objects, settings: Settings) -> Self {
        let timing = Timing::new(&objects.list, settings.clock_rate);
        let great_window = settings.od.hit_window(GREAT, settings.clock_rate);
        Self {
            settings,
            pace: Pace::sequence(&timing.adjusted_delta),
            timing,
            great_window,
            overall_difficulty: (79.5 - great_window) / 6.0,
        }
    }

    fn aim(&self, geometry: &Geometry, with_components: bool) -> Aim {
        AimContext {
            geometry,
            timing: &self.timing,
            pace: &self.pace,
            overall_difficulty: self.overall_difficulty,
        }
        .evaluate(with_components)
    }

    fn speed(&self, geometry: &Geometry) -> Speed {
        speed::evaluate(geometry, &self.timing, &self.pace, 2.0 * self.great_window)
    }

    fn reading(&self, geometry: &Geometry) -> Reading {
        ReadingContext {
            geometry,
            timing: &self.timing,
            preempt: self.settings.preempt(),
            overall_difficulty: self.overall_difficulty,
        }
        .evaluate()
    }

    fn difficulty(
        &self,
        aim: f64,
        speed: &SpeedRating,
        reading: f64,
        flashlight: Option<f64>,
    ) -> Difficulty {
        let cognition = cognition_performance(reading, flashlight);
        Difficulty {
            stars: star_rating([performance(aim), performance(speed.rating), cognition]),
            aim,
            speed: speed.rating,
            reading,
            flashlight,
            cognition,
            speed_notes: speed.notes,
            overall_difficulty: self.overall_difficulty,
            great_window: self.great_window,
            ok_window: self.settings.od.hit_window(OK, self.settings.clock_rate),
        }
    }
}

struct SpeedRating {
    rating: f64,
    notes: f64,
}

impl SpeedRating {
    fn new(speed: &Speed) -> Self {
        let mut strains = speed.strains();
        if !strains.is_empty() {
            strains.remove(0);
        }
        let hardest = strains.iter().copied().fold(0.0, f64::max);
        let notes = if hardest > 0.0 {
            strains
                .iter()
                .map(|strain| 1.0 / (1.0 + (6.0 - strain / hardest * 12.0).exp()))
                .sum()
        } else {
            0.0
        };
        Self {
            rating: strain_rating(harmonic_sum(strains, SPEED_HARMONIC_SCALE)),
            notes,
        }
    }
}

impl Calculator {
    pub fn new(map: &Beatmap) -> Result<Self, String> {
        Ok(Self {
            objects: Objects::new(map)?,
        })
    }

    pub fn max_combo(&self) -> u32 {
        self.objects.max_combo
    }

    pub fn difficulties(&mut self, settings: &[Settings]) -> Vec<Difficulty> {
        let mut results: Vec<Option<Difficulty>> = vec![None; settings.len()];
        for first in 0..settings.len() {
            if results[first].is_some() {
                continue;
            }
            let with_flashlight = settings[first..]
                .iter()
                .any(|s| s.mods.flashlight() && same_geometry(s, &settings[first]));
            let geometry = Geometry::new(&mut self.objects, &settings[first], with_flashlight);
            for second in first..settings.len() {
                if results[second].is_some() || !same_geometry(&settings[first], &settings[second])
                {
                    continue;
                }
                let shared = Shared::new(&self.objects, settings[second]);
                let times = shared.timing.start.get(1..).unwrap_or_default();
                let strains = shared.aim(&geometry, false).total;
                let aim = aim_rating(aim_difficulty(strains.get(1..).unwrap_or_default(), times));
                let speed = SpeedRating::new(&shared.speed(&geometry));
                let reading = shared.reading(&geometry);
                let mut reading_ratings = [None; 2];
                let mut flashlight_ratings = None;
                for third in second..settings.len() {
                    if results[third].is_none()
                        && same_geometry(&settings[second], &settings[third])
                        && settings[second].clock_rate == settings[third].clock_rate
                        && settings[second].od == settings[third].od
                    {
                        let mods = settings[third].mods;
                        let index = usize::from(mods.hidden());
                        let reading = *reading_ratings[index].get_or_insert_with(|| {
                            let strains = [&reading.visible, &reading.hidden][index];
                            let reduced = reduced_strains(strains, &shared.timing);
                            strain_rating(harmonic_sum(reduced, 1.0))
                        });
                        let fl = mods.flashlight().then(|| {
                            let ratings = flashlight_ratings
                                .get_or_insert_with(|| flashlight::ratings(&shared, &geometry));
                            ratings[index]
                        });
                        results[third] = Some(shared.difficulty(aim, &speed, reading, fl));
                    }
                }
            }
        }
        results.into_iter().flatten().collect()
    }

    pub fn max_performance(&self, difficulty: &Difficulty, lazer: bool) -> f64 {
        let Objects {
            circles,
            sliders,
            spinners,
            ..
        } = self.objects;
        let judged = if lazer { circles + sliders } else { circles };
        difficulty.max_performance(f64::from(circles + sliders + spinners), f64::from(judged))
    }

    pub fn strains(&mut self, settings: Settings) -> Strains {
        let geometry = Geometry::new(&mut self.objects, &settings, false);
        let shared = Shared::new(&self.objects, settings);
        let Reading { visible, hidden } = shared.reading(&geometry);
        Strains {
            pos: self.objects.list.iter().map(|object| object.pos).collect(),
            aim: shared.aim(&geometry, true),
            speed: shared.speed(&geometry),
            reading: if settings.mods.hidden() {
                hidden
            } else {
                visible
            },
            time: shared.timing.time,
        }
    }

    pub fn factors(&mut self, settings: Settings) -> Factors {
        let geometry = Geometry::new(&mut self.objects, &settings, false);
        let shared = Shared::new(&self.objects, settings);
        let aim = shared.aim(&geometry, true);
        let speed = shared.speed(&geometry);
        let start = &shared.timing.start;
        let aim_of = |strains: &[f64]| {
            let after_first = strains.get(1..).unwrap_or_default();
            aim_rating(aim_difficulty(
                after_first,
                start.get(1..).unwrap_or_default(),
            ))
        };
        let peaks_of = |strains: &[f64]| isolated_peak_sum(strains, &shared.timing.time);
        let aim_total = aim_of(&aim.total);
        let speed_sum = harmonic_sum(speed.strains(), SPEED_HARMONIC_SCALE);
        let snap = peaks_of(&aim.snap);
        let agility = peaks_of(&aim.agility);
        let flow = peaks_of(&aim.flow);
        let tap = harmonic_sum(speed.tap, SPEED_HARMONIC_SCALE);
        Factors {
            stars: star_rating([aim_total, strain_rating(speed_sum)].map(performance)),
            aim: aim_total,
            speed: strain_rating(speed_sum),
            slider: (aim_total - aim_of(&aim.without_sliders)).max(0.0),
            snap,
            agility,
            flow,
            tap,
            rhythm: if tap > 0.0 { speed_sum / tap } else { 1.0 },
        }
    }
}

fn same_geometry(a: &Settings, b: &Settings) -> bool {
    a.cs == b.cs && a.preempt() == b.preempt() && a.mods.hard_rock() == b.mods.hard_rock()
}

fn aim_rating(difficulty: f64) -> f64 {
    difficulty.powf(0.63) * 0.02275
}

fn strain_rating(difficulty: f64) -> f64 {
    difficulty.sqrt() * 0.0675
}

fn performance(rating: f64) -> f64 {
    4.0 * rating.powi(3)
}

fn cognition_performance(reading: f64, flashlight: Option<f64>) -> f64 {
    let reading = performance(reading);
    let Some(rating) = flashlight else {
        return reading;
    };
    let flashlight = 25.0 * rating.powi(2);
    if reading <= 0.0 {
        return flashlight;
    }
    if flashlight <= 0.0 {
        return reading;
    }
    norm(
        NORM_EXPONENT,
        [
            reading,
            flashlight * (flashlight / reading).clamp(0.25, 1.0),
        ],
    )
}

fn star_rating<const N: usize>(components: [f64; N]) -> f64 {
    (norm(NORM_EXPONENT, components) * PERFORMANCE_MULTIPLIER).cbrt()
}

impl Difficulty {
    fn max_performance(&self, objects: f64, judged: f64) -> f64 {
        if objects == 0.0 {
            return 0.0;
        }
        let long_map_bonus = if objects > 2000.0 {
            (objects / 2000.0).log10() * 0.5
        } else {
            0.0
        };
        let length_bonus = 0.95 + 0.35 * (objects / 2000.0).min(1.0) + long_map_bonus;
        let aim = performance(self.aim) * length_bonus;
        let accuracy = if judged > 0.0 {
            let exponent = if judged < 1000.0 { 0.3 } else { 0.1 };
            1.52163_f64.powf(self.overall_difficulty) * 2.83 * (judged / 1000.0).powf(exponent)
        } else {
            0.0
        };
        let components = [
            aim,
            self.max_speed_performance(objects),
            accuracy,
            self.cognition,
        ];
        norm(NORM_EXPONENT, components) * PERFORMANCE_MULTIPLIER
    }

    fn max_speed_performance(&self, objects: f64) -> f64 {
        if self.speed <= 0.0 {
            return 0.0;
        }
        let notes = self.speed_notes + (objects - self.speed_notes) * 0.1;
        let deviation = self.best_deviation(notes);
        let speed = performance(self.speed);
        let window = 20.0 * (4.0 / self.speed).powf(0.35);
        speed * high_deviation_nerf(speed, deviation) * erf(window / deviation).powi(2)
    }

    fn best_deviation(&self, notes: f64) -> f64 {
        const Z: f64 = 2.32634787404;
        let count = notes.max(1.0);
        let great = notes / count;
        let lower_bound = (count * great + Z * Z / 2.0) / (count + Z * Z)
            - Z / (count + Z * Z) * (count * great * (1.0 - great) + Z * Z / 4.0).sqrt();
        let lower_bound = lower_bound.min(great);
        if lower_bound <= 0.01 {
            return self.ok_window / 3_f64.sqrt();
        }
        let deviation = self.great_window / (2_f64.sqrt() * erf_inv(lower_bound));
        let ratio = self.ok_window / deviation;
        let tail = (2.0 / std::f64::consts::PI).sqrt() * ratio * (-0.5 * ratio * ratio).exp()
            / erf(ratio / 2_f64.sqrt());
        deviation * (1.0 - tail).sqrt()
    }
}

fn high_deviation_nerf(speed: f64, deviation: f64) -> f64 {
    const SCALE: f64 = 50.0;
    let cutoff = 100.0 + 220.0 * (22.0 / deviation).powf(6.5);
    if speed <= cutoff {
        return 1.0;
    }
    let nerfed = SCALE * (((speed - cutoff) / SCALE + 1.0).ln() + cutoff / SCALE);
    let nerf = ((deviation - 22.0) / 5.0).clamp(0.0, 1.0);
    (nerfed * nerf + speed * (1.0 - nerf)) / speed
}
