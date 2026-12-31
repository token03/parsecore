use crate::beatmap::{Beatmap, Mode};

const EASY: u32 = 1 << 1;
const HIDDEN: u32 = 1 << 3;
const HARD_ROCK: u32 = 1 << 4;
const DOUBLE_TIME: u32 = 1 << 6;
const HALF_TIME: u32 = 1 << 8;
const NIGHTCORE: u32 = 1 << 9;
const FLASHLIGHT: u32 = 1 << 10;
const SUPPORTED: u32 = EASY | HIDDEN | HARD_ROCK | DOUBLE_TIME | HALF_TIME | NIGHTCORE | FLASHLIGHT;

pub const PREEMPT: DifficultyRange = DifficultyRange(1800.0, 1200.0, 450.0);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mods(u32);

impl Mods {
    pub fn new(bits: u32) -> Option<Self> {
        let conflicting = bits & (EASY | HARD_ROCK) == EASY | HARD_ROCK
            || bits & (DOUBLE_TIME | HALF_TIME) == DOUBLE_TIME | HALF_TIME;
        (bits & !SUPPORTED == 0 && !conflicting).then_some(Self(bits))
    }

    pub fn easy(self) -> bool {
        self.0 & EASY != 0
    }

    pub fn hidden(self) -> bool {
        self.0 & HIDDEN != 0
    }

    pub fn flashlight(self) -> bool {
        self.0 & FLASHLIGHT != 0
    }

    pub fn hard_rock(self) -> bool {
        self.0 & HARD_ROCK != 0
    }

    pub fn clock_rate(self) -> f64 {
        if self.0 & (DOUBLE_TIME | NIGHTCORE) != 0 {
            1.5
        } else if self.0 & HALF_TIME != 0 {
            0.75
        } else {
            1.0
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Overrides {
    pub ar: Option<f32>,
    pub cs: Option<f32>,
    pub od: Option<f32>,
}

#[derive(Clone, Copy, Debug)]
pub struct DifficultyRange(pub f64, pub f64, pub f64);

impl DifficultyRange {
    pub fn at(self, difficulty: f64) -> f64 {
        let Self(easy, middle, hard) = self;
        let offset = (difficulty - 5.0) / 5.0;
        if offset > 0.0 {
            middle + (hard - middle) * offset
        } else {
            middle + (middle - easy) * offset
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stat {
    Map(f64),
    Pinned(f64),
}

impl Stat {
    fn new(value: f32, pinned: Option<f32>, mods: Mods, hard_rock: f32) -> Self {
        if let Some(pinned) = pinned {
            return Self::Pinned(f64::from(pinned));
        }
        let value = if mods.easy() {
            value * 0.5
        } else if mods.hard_rock() {
            (value * hard_rock).min(10.0)
        } else {
            value
        };
        Self::Map(f64::from(value))
    }

    fn raw(self) -> f64 {
        match self {
            Self::Map(value) | Self::Pinned(value) => value,
        }
    }

    pub fn map_window(self, range: DifficultyRange, clock_rate: f64) -> f64 {
        match self {
            Self::Map(value) => range.at(value),
            Self::Pinned(value) => range.at(value) * clock_rate,
        }
    }

    pub fn hit_window(self, range: DifficultyRange, clock_rate: f64) -> f64 {
        (self.map_window(range, clock_rate).floor() - 0.5) / clock_rate
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub mods: Mods,
    pub clock_rate: f64,
    pub ar: Stat,
    pub cs: f64,
    pub od: Stat,
}

impl Settings {
    pub fn new(map: &Beatmap, mods: Mods, overrides: Overrides) -> Self {
        let stat_mods = if map.mode == Mode::Mania {
            Mods::default()
        } else {
            mods
        };
        Self {
            mods,
            clock_rate: mods.clock_rate(),
            ar: Stat::new(map.ar, overrides.ar, stat_mods, 1.4),
            cs: Stat::new(map.cs, overrides.cs, stat_mods, 1.3).raw(),
            od: Stat::new(map.od, overrides.od, stat_mods, 1.4),
        }
    }

    pub fn preempt(&self) -> f64 {
        self.ar.map_window(PREEMPT, self.clock_rate).trunc()
    }
}
