use super::geometry::{Kind, Object};
use crate::math::strain_decay;

pub const MIN_DELTA: f64 = 25.0;

pub struct Timing<'a> {
    pub objects: &'a [Object],
    pub clock_rate: f64,
    pub time: Vec<f64>,
    pub start: Vec<f64>,
    pub delta: Vec<f64>,
    pub adjusted_delta: Vec<f64>,
    pub since_last_end: Vec<f64>,
    pub min_jump_time: Vec<f64>,
    pub travel_time: Vec<f64>,
}

impl<'a> Timing<'a> {
    pub fn new(objects: &'a [Object], clock_rate: f64) -> Self {
        let count = objects.len();
        let time: Vec<f64> = objects.iter().map(|object| object.time).collect();
        let start = time.iter().map(|time| time / clock_rate).collect();
        let mut timing = Self {
            objects,
            clock_rate,
            time,
            start,
            delta: vec![0.0; count],
            adjusted_delta: vec![MIN_DELTA; count],
            since_last_end: vec![MIN_DELTA; count],
            min_jump_time: vec![MIN_DELTA; count],
            travel_time: vec![0.0; count],
        };
        for index in 1..count {
            timing.set_delta(index);
        }
        timing
    }

    pub fn is_slider(&self, index: usize) -> bool {
        self.objects[index].is_slider()
    }

    pub fn is_spinner(&self, index: usize) -> bool {
        self.objects[index].is_spinner()
    }

    fn set_delta(&mut self, index: usize) {
        let clock_rate = self.clock_rate;
        let (current, last) = (&self.objects[index], &self.objects[index - 1]);
        let delta = (current.time - last.time) / clock_rate;
        let adjusted = delta.max(MIN_DELTA);
        self.delta[index] = delta;
        self.adjusted_delta[index] = adjusted;
        self.min_jump_time[index] = adjusted;
        self.since_last_end[index] = adjusted;
        if let Kind::Slider(slider) = &current.kind {
            self.travel_time[index] = (slider.lazy_travel_time / clock_rate).max(MIN_DELTA);
        }
        if index > 1 {
            self.since_last_end[index] =
                (self.start[index] - last.end_time / clock_rate).max(MIN_DELTA);
            if last.is_slider() && !current.is_spinner() {
                self.min_jump_time[index] = (adjusted - self.travel_time[index - 1]).max(MIN_DELTA);
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct Pace {
    delta: f64,
    pub aim_decay: f64,
    pub speed_decay: f64,
    pub agility_bonus: f64,
    pub speed_bonus: f64,
    pub snap_bonus: f64,
    pub wide_angle_time: f64,
}

impl Pace {
    fn new(delta: f64) -> Self {
        let aim_decay = strain_decay(0.2, delta);
        let speed_decay = strain_decay(0.3, delta);
        let snap_decay = 0.03_f64.powf((delta / 1000.0).powf(0.65));
        Self {
            delta,
            aim_decay,
            speed_decay,
            agility_bonus: 1.0 / (1.0 - aim_decay),
            speed_bonus: 1.0 / (1.0 - speed_decay),
            snap_bonus: 1.0 / (1.0 - snap_decay),
            wide_angle_time: delta.powf(1.45),
        }
    }

    pub fn sequence(deltas: &[f64]) -> Vec<Self> {
        const SLOTS: usize = 64;
        let mut cache = [Self::new(MIN_DELTA); SLOTS];
        deltas
            .iter()
            .map(|&delta| {
                let slot = &mut cache[(delta * 2.0) as usize % SLOTS];
                if slot.delta != delta {
                    *slot = Self::new(delta);
                }
                *slot
            })
            .collect()
    }
}
