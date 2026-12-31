mod notes;
mod rhythm;

use notes::Notes;
use rhythm::{Rhythm, closest_ratio};

use crate::{
    aggregate::{DECAY_WEIGHT, SECTION, section_peaks, weighted_sum},
    beatmap::Beatmap,
    math::{erf, erf_inv, logistic, reverse_lerp, strain_decay},
    settings::{DifficultyRange, Mods, Settings},
};

const GREAT: DifficultyRange = DifficultyRange(50.0, 35.0, 20.0);
const DIFFICULTY_MULTIPLIER: f64 = 0.084375;
const RHYTHM_MULTIPLIER: f64 = 0.770 * DIFFICULTY_MULTIPLIER;
const READING_MULTIPLIER: f64 = 0.100 * DIFFICULTY_MULTIPLIER;
const COLOUR_MULTIPLIER: f64 = 0.375 * DIFFICULTY_MULTIPLIER;
const STAMINA_MULTIPLIER: f64 = 0.445 * DIFFICULTY_MULTIPLIER;
const STRAIN_DECAY: f64 = 0.4;
const COLOUR_DECAY: f64 = 0.8;

#[derive(Clone, Debug, Default)]
pub struct Difficulty {
    pub stars: f64,
    pub rhythm: f64,
    pub reading: f64,
    pub colour: f64,
    pub stamina: f64,
    pub mono_stamina_factor: f64,
    consistency: f64,
    great_window: f64,
    mods: Mods,
}

pub struct Strains {
    pub time: Vec<f64>,
    pub rhythm: Vec<f64>,
    pub reading: Vec<f64>,
    pub colour: Vec<f64>,
    pub stamina: Vec<f64>,
    pub mono_stamina: Vec<f64>,
}

pub struct Calculator<'a> {
    map: &'a Beatmap,
    notes: Notes,
}

struct Tempo {
    clock_rate: f64,
    start: Vec<f64>,
    delta: Vec<f64>,
    decay: Vec<f64>,
    rhythm: Rhythm,
    colour: Vec<f64>,
    stamina: Stamina,
    mechanical: std::cell::OnceCell<Mechanical>,
}

struct Stamina {
    base: Vec<f64>,
    strains: Vec<f64>,
    mono_strains: Vec<f64>,
}

impl Tempo {
    fn new(notes: &Notes, clock_rate: f64) -> Self {
        let start: Vec<f64> = notes
            .list
            .iter()
            .map(|note| note.time / clock_rate)
            .collect();
        let mut previous_time = notes.context_time;
        let delta: Vec<f64> = notes
            .list
            .iter()
            .map(|note| {
                let delta = (note.time - previous_time) / clock_rate;
                previous_time = note.time;
                delta
            })
            .collect();
        let decay = decays(&delta, STRAIN_DECAY);
        let of_hits =
            |values: &[f64]| -> Vec<f64> { notes.hits.iter().map(|&hit| values[hit]).collect() };
        Self {
            clock_rate,
            rhythm: Rhythm::new(&of_hits(&start), &of_hits(&delta)),
            colour: colour_strains(notes, &delta),
            mechanical: Default::default(),
            stamina: Stamina::new(notes, &start, &decay),
            start,
            delta,
            decay,
        }
    }

    fn rhythm_strains(&self, notes: &Notes, hit_window: f64) -> Vec<f64> {
        let mut difficulty = vec![0.0; notes.list.len()];
        for (hit, change) in self.rhythm.changes(hit_window) {
            let note = notes.hits[hit];
            let stamina = self.stamina.base[note] - 0.5;
            difficulty[note] = change * logistic(stamina, 1.0 / 15.0, 50.0, 1.0);
        }
        accumulate(&self.decay, difficulty.into_iter())
    }

    fn reading_strains(&self, notes: &Notes, map: &Beatmap, scroll_multiplier: f64) -> Vec<f64> {
        let mut recent = 0.0;
        let mut last = (f64::NAN, f64::NAN, 0.0);
        let difficulty = notes.list.iter().enumerate().map(|(index, note)| {
            if !note.is_hit {
                return 0.0;
            }
            let time = self.start[index] * self.clock_rate;
            let scroll_speed = scroll_multiplier * map.scroll_speed_at(time) * self.clock_rate;
            let bpm = 60_000.0 / map.beat_length_at(time) * scroll_speed;
            let delta = self.delta[index];
            if (last.0, last.1) != (bpm, delta) {
                last = (bpm, delta, reading_difficulty(bpm, delta));
            }
            let familiarity = logistic(note.index_in_streak as f64, 4.0, -1.0 / 25.0, 0.5) + 0.5;
            recent = recent * familiarity * STRAIN_DECAY + last.2;
            recent
        });
        accumulate(&self.decay, difficulty)
    }
}

impl Stamina {
    fn new(notes: &Notes, start: &[f64], decay: &[f64]) -> Self {
        const MULTIPLIER: f64 = 1.1;
        let count = notes.list.len();
        let mut stamina = Self {
            base: Vec::with_capacity(count),
            strains: Vec::with_capacity(count),
            mono_strains: Vec::with_capacity(count),
        };
        let (mut strain, mut mono_strain) = (0.0, 0.0);
        for (index, note) in notes.list.iter().enumerate() {
            let near = |change: Option<usize>| {
                change.is_some_and(|change| (start[index] - start[change]).abs() < 300.0)
            };
            let same_finger = if near(note.previous_change) || near(note.next_change) {
                note.same_colour_2_back
            } else {
                note.same_colour_8_back
            };
            let speed = |earlier: usize| 20.0 / (start[index] - start[earlier]).max(1.0);
            let base = match same_finger {
                _ if !note.is_hit => 0.0,
                Some(same_finger) => 0.5 + speed(same_finger) + 0.5 * speed(index - 2),
                None => 0.5,
            };
            let streak = note.index_in_streak as f64;
            let mono_bonus = 1.0 + 0.5 * reverse_lerp(streak, 5.0, 20.0);
            strain = strain * decay[index] + base * MULTIPLIER * mono_bonus;
            mono_strain = mono_strain * decay[index] + base * MULTIPLIER;
            stamina.base.push(base);
            stamina.strains.push(strain);
            stamina
                .mono_strains
                .push(logistic(streak, 10.0, 0.5, mono_strain));
        }
        stamina
    }
}

impl<'a> Calculator<'a> {
    pub fn new(map: &'a Beatmap) -> Self {
        Self {
            map,
            notes: Notes::new(map),
        }
    }

    pub fn max_combo(&self) -> u32 {
        self.notes.hit_count
    }

    pub fn difficulties(&self, settings: &[Settings]) -> Vec<Difficulty> {
        let mut results: Vec<Option<Difficulty>> = vec![None; settings.len()];
        for first in 0..settings.len() {
            if results[first].is_some() {
                continue;
            }
            let tempo = Tempo::new(&self.notes, settings[first].clock_rate);
            for second in first..settings.len() {
                if results[second].is_some()
                    || settings[second].clock_rate != settings[first].clock_rate
                {
                    continue;
                }
                let difficulty = self.difficulty(&tempo, &settings[second]);
                for third in second..settings.len() {
                    if results[third].is_none() && same_strains(&settings[second], &settings[third])
                    {
                        results[third] = Some(Difficulty {
                            mods: settings[third].mods,
                            ..difficulty.clone()
                        });
                    }
                }
            }
        }
        results.into_iter().flatten().collect()
    }

    pub fn max_performance(&self, difficulty: &Difficulty, lazer: bool) -> f64 {
        difficulty.max_performance(f64::from(self.notes.hit_count), lazer)
    }

    pub fn strains(&self, settings: &Settings) -> Strains {
        let tempo = Tempo::new(&self.notes, settings.clock_rate);
        let after_context = |strains: Vec<f64>| -> Vec<f64> {
            let context = self.map.objects.len() - strains.len();
            std::iter::repeat_n(0.0, context).chain(strains).collect()
        };
        Strains {
            time: self.map.objects.iter().map(|object| object.time).collect(),
            rhythm: after_context(tempo.rhythm_strains(&self.notes, rhythm_window(settings))),
            reading: after_context(self.reading_strains(&tempo, settings.mods)),
            colour: after_context(tempo.colour),
            stamina: after_context(tempo.stamina.strains),
            mono_stamina: after_context(tempo.stamina.mono_strains),
        }
    }

    fn reading_strains(&self, tempo: &Tempo, mods: Mods) -> Vec<f64> {
        let mod_multiplier = if mods.hard_rock() {
            1.4 * 4.0 / 3.0
        } else if mods.easy() {
            0.8
        } else {
            1.0
        };
        let scroll_multiplier = self.map.slider_multiplier * mod_multiplier;
        tempo.reading_strains(&self.notes, self.map, scroll_multiplier)
    }

    fn difficulty(&self, tempo: &Tempo, settings: &Settings) -> Difficulty {
        let great_window = settings.od.hit_window(GREAT, settings.clock_rate);
        let unplayable = Difficulty {
            great_window,
            ..Difficulty::default()
        };
        if self.notes.list.is_empty() {
            return unplayable;
        }

        let rhythm = tempo.rhythm_strains(&self.notes, rhythm_window(settings));
        let reading = self.reading_strains(tempo, settings.mods);
        let strains = [&rhythm, &reading, &tempo.colour, &tempo.stamina.strains];
        let strains = strains.map(Vec::as_slice);
        let peaks = section_peaks(strains, &tempo.start, SECTION, |index, elapsed| {
            let decay = strain_decay(STRAIN_DECAY, elapsed);
            let colour_decay = strain_decay(COLOUR_DECAY, elapsed);
            let decays = [decay, decay, colour_decay, decay];
            std::array::from_fn(|skill| strains[skill][index] * decays[skill])
        });
        let skill = |i: usize| weighted_sum(peaks.iter().map(|peak| peak[i]), DECAY_WEIGHT);
        let rhythm_skill = skill(0) * RHYTHM_MULTIPLIER;
        let reading_skill = skill(1) * READING_MULTIPLIER;
        let mechanical = tempo
            .mechanical
            .get_or_init(|| Mechanical::new(tempo, skill(2), skill(3)));
        let colour_skill = mechanical.colour;
        let stamina_skill = mechanical.stamina;
        let rhythm_multiplier = RHYTHM_MULTIPLIER * (stamina_skill * colour_skill).powf(0.1);
        let combine = |rhythm: f64, reading: f64, movement: f64| {
            let rhythm = rhythm * rhythm_multiplier;
            let reading = reading * READING_MULTIPLIER;
            (movement + rhythm * rhythm + reading * reading).sqrt()
        };
        let combined_rating = weighted_sum(
            peaks
                .iter()
                .map(|&[r, v, c, s]| combine(r, v, mechanical_strain(c, s, mechanical.multiplier))),
            DECAY_WEIGHT,
        );
        let combined: Vec<f64> = rhythm
            .iter()
            .zip(&reading)
            .zip(&mechanical.strains)
            .map(|((&r, &v), &movement)| combine(r, v, movement))
            .filter(|&strain| strain > 0.0)
            .collect();
        if combined.is_empty() || combined_rating == 0.0 {
            return unplayable;
        }

        let stars = 10.43 * (combined_rating * 1.4 / 8.0 + 1.0).ln();
        let share = stars / (rhythm_skill + reading_skill + colour_skill + stamina_skill);
        Difficulty {
            stars,
            rhythm: rhythm_skill * share,
            reading: reading_skill * share,
            colour: colour_skill * share,
            stamina: stamina_skill * share,
            mono_stamina_factor: if stamina_skill >= f64::EPSILON {
                (mechanical.mono / stamina_skill).powi(5)
            } else {
                1.0
            },
            consistency: consistency(combined),
            ..unplayable
        }
    }
}

impl Difficulty {
    fn max_performance(&self, hits: f64, lazer: bool) -> f64 {
        if hits == 0.0 || self.great_window <= 0.0 {
            return 0.0;
        }
        let unstable_rate = self.unstable_rate(hits, 1.0);
        let difficult_hits = hits * self.consistency;
        self.difficulty_performance(hits, difficult_hits, unstable_rate, lazer) * 1.08
            + self.accuracy_performance(hits, difficult_hits, unstable_rate) * 1.1
    }

    fn difficulty_performance(
        &self,
        hits: f64,
        difficult_hits: f64,
        unstable_rate: f64,
        lazer: bool,
    ) -> f64 {
        if difficult_hits == 0.0 {
            return 0.0;
        }
        let loose_unstable_rate = self.unstable_rate(hits, 0.8);
        let rhythm_factor = reverse_lerp(self.rhythm / self.stars, 0.15, 0.4);
        let rhythm_penalty = 1.0
            - logistic(
                unstable_rate,
                (unstable_rate + loose_unstable_rate) / 2.0,
                10.0 / (loose_unstable_rate - unstable_rate),
                0.25 * rhythm_factor.powi(3),
            );
        let base = 5.0 * (self.stars * rhythm_penalty / 0.11).max(1.0) - 4.0;
        let hidden_bonus = match (self.mods.hidden(), lazer) {
            (false, _) => 0.0,
            (true, _) if self.mods.flashlight() => 0.1,
            (true, true) => 0.1 * 0.2,
            (true, false) if self.mods.easy() => 0.1 * 0.5,
            (true, false) => 0.1,
        };
        let length_bonus = 1.0 + 0.25 * difficult_hits / (difficult_hits + 4000.0);
        let flashlight_bonus = if self.mods.flashlight() {
            (1.05 - (self.mono_stamina_factor / 50.0).min(1.0) * length_bonus).max(1.0)
        } else {
            1.0
        };
        let mono_exponent = 2.0 + self.mono_stamina_factor;
        let mono_shift = 500.0 - 100.0 * (self.mono_stamina_factor * 3.0);
        (base.powi(3) / 69052.51).min(base.powf(2.25) / 1250.0)
            * (1.0 + 0.10 * (self.stars - 10.0).max(0.0))
            * length_bonus
            * (1.0 + hidden_bonus)
            * flashlight_bonus
            * erf(mono_shift / (2_f64.sqrt() * unstable_rate)).powf(mono_exponent)
    }

    fn accuracy_performance(&self, hits: f64, difficult_hits: f64, unstable_rate: f64) -> f64 {
        let hidden_bonus = if self.mods.hidden() { 1.075 } else { 1.0 };
        let memory_bonus = if self.mods.hidden() && self.mods.flashlight() {
            (1.05 * (hits / 1500.0).powf(0.3).min(1.15)).max(1.0)
        } else {
            1.0
        };
        470.0
            * 0.9885_f64.powf(unstable_rate)
            * (1.0 + (50.0 / unstable_rate).powi(2) * self.stars.powf(2.8) / 600.0)
            * hidden_bonus
            * (1.0 + 0.3 * difficult_hits / (difficult_hits + 4000.0))
            * memory_bonus
    }

    fn unstable_rate(&self, hits: f64, accuracy: f64) -> f64 {
        const Z: f64 = 2.32634787404;
        let lower_bound = (hits * accuracy + Z * Z / 2.0) / (hits + Z * Z)
            - Z / (hits + Z * Z) * (hits * accuracy * (1.0 - accuracy) + Z * Z / 4.0).sqrt();
        10.0 * self.great_window / (2_f64.sqrt() * erf_inv(lower_bound))
    }
}

fn rhythm_window(settings: &Settings) -> f64 {
    2.0 * settings.od.hit_window(GREAT, settings.clock_rate)
}

fn same_strains(a: &Settings, b: &Settings) -> bool {
    a.clock_rate == b.clock_rate
        && a.od == b.od
        && a.mods.hard_rock() == b.mods.hard_rock()
        && a.mods.easy() == b.mods.easy()
}

fn decays(delta: &[f64], base: f64) -> Vec<f64> {
    let mut last = (0.0, 1.0);
    delta
        .iter()
        .map(|&delta| {
            if delta != last.0 {
                last = (delta, strain_decay(base, delta));
            }
            last.1
        })
        .collect()
}

fn accumulate(decay: &[f64], difficulty: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut strain = 0.0;
    decay
        .iter()
        .zip(difficulty)
        .map(|(decay, difficulty)| {
            strain = strain * decay + difficulty;
            strain
        })
        .collect()
}

fn colour_strains(notes: &Notes, delta: &[f64]) -> Vec<f64> {
    const MULTIPLIER: f64 = 0.12;
    let ratio = |index: usize| {
        if index == 0 {
            1.0
        } else {
            closest_ratio(delta[index], delta[index - 1])
        }
    };
    let difficulty = notes.list.iter().enumerate().map(|(index, note)| {
        if note.colour_change == 0.0 || index < 2 {
            return note.colour_change * MULTIPLIER;
        }
        let (current, earlier) = (ratio(index), ratio(index - 2));
        let penalty = if (1.0 - current / earlier).abs() <= 0.01 {
            1.0 - current * 0.4
        } else if index > 3 {
            1.0 - earlier * 0.4
        } else {
            1.0
        };
        note.colour_change * penalty * MULTIPLIER
    });
    accumulate(&decays(delta, COLOUR_DECAY), difficulty)
}

fn reading_difficulty(bpm: f64, delta: f64) -> f64 {
    let bpm = bpm.max(1.0);
    let density = 21_000.0 / bpm / delta.max(1.0);
    let density_penalty = logistic(density, 0.925, 15.0, 1.0);
    let medium_velocity = 0.5 * logistic(bpm, 420.0, 1.0 / 12.0, 1.0);
    let high_velocity = logistic(
        bpm,
        560.0 + 8.0 * density_penalty,
        (1.0 + 0.5 * density_penalty) / 16.0,
        1.0,
    );
    medium_velocity + (1.0 - 0.33 * density_penalty) * high_velocity
}

fn stamina_length_bonus(strains: &[f64], difficulty: f64) -> f64 {
    const MAX_WEIGHT: f64 = 1.1;
    const MIN_COUNT: f64 = 1000.0;
    if strains.len() as f64 * MAX_WEIGHT <= MIN_COUNT {
        return 1.0;
    }
    let consistent_strain = difficulty * 0.1;
    let count = if consistent_strain == 0.0 {
        strains.len() as f64
    } else {
        strains
            .iter()
            .map(|strain| logistic(strain / consistent_strain, 0.88, 10.0, MAX_WEIGHT))
            .sum()
    };
    1.0 + 0.15 * reverse_lerp(count, MIN_COUNT, 1555.0)
}

struct Mechanical {
    colour: f64,
    stamina: f64,
    mono: f64,
    multiplier: f64,
    strains: Vec<f64>,
}

impl Mechanical {
    fn new(tempo: &Tempo, colour: f64, stamina: f64) -> Self {
        let mono = section_peaks(
            [&tempo.stamina.mono_strains],
            &tempo.start,
            SECTION,
            |_, _| [0.0],
        );
        let multiplier = STAMINA_MULTIPLIER * stamina_length_bonus(&tempo.stamina.strains, stamina);
        let strains = tempo
            .colour
            .iter()
            .zip(&tempo.stamina.strains)
            .map(|(&c, &s)| mechanical_strain(c, s, multiplier))
            .collect();
        Self {
            colour: colour * COLOUR_MULTIPLIER,
            stamina: stamina * STAMINA_MULTIPLIER,
            mono: weighted_sum(mono.into_iter().flatten(), DECAY_WEIGHT) * STAMINA_MULTIPLIER,
            multiplier,
            strains,
        }
    }
}

fn mechanical_strain(colour: f64, stamina: f64, multiplier: f64) -> f64 {
    let colour = colour * COLOUR_MULTIPLIER;
    let stamina = stamina * multiplier;
    let mechanical = colour * colour.sqrt() + stamina * stamina.sqrt();
    mechanical * mechanical.cbrt()
}

fn consistency(mut strains: Vec<f64>) -> f64 {
    let count = strains.len();
    let hardest = 1 + count / 20;
    let hardest = hardest.min(count);
    let total: f64 = strains.iter().sum();
    strains.select_nth_unstable_by(hardest - 1, |a, b| b.total_cmp(a));
    let hardest_average = strains[..hardest].iter().sum::<f64>() / hardest as f64;
    total / (hardest_average * count as f64)
}
