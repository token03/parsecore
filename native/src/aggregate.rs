use std::{ops::Add, sync::LazyLock};

use crate::math::{sort_descending, strain_decay};

pub const DECAY_WEIGHT: f64 = 0.9;
pub const SECTION: f64 = 400.0;
const MAX_STORED_TIME: f64 = 44_000.0;
const REDUCED_TIME: usize = 4000;
const REDUCED_BASELINE: f64 = 0.727;
const REDUCED_CHUNK: usize = 20;

static RANK_POWERS: LazyLock<Vec<f64>> =
    LazyLock::new(|| (0..8192).map(|rank| f64::from(rank).powf(0.9)).collect());

static REDUCTION: LazyLock<Vec<f64>> = LazyLock::new(|| {
    (0..REDUCED_TIME)
        .map(|time| {
            let scale = (1.0 + 9.0 * time as f64 / REDUCED_TIME as f64).log10();
            REDUCED_BASELINE + (1.0 - REDUCED_BASELINE) * scale
        })
        .collect()
});

pub fn harmonic_sum(mut values: Vec<f64>, scale: f64) -> f64 {
    values.retain(|&value| value > 0.0);
    sort_descending(&mut values);
    let powers = &RANK_POWERS;
    values
        .iter()
        .enumerate()
        .map(|(rank, value)| {
            let power = powers
                .get(rank)
                .copied()
                .unwrap_or_else(|| (rank as f64).powf(0.9));
            let bonus = scale / (rank + 1) as f64;
            value * (1.0 + bonus) / (power + 1.0 + bonus)
        })
        .fold(0.0, Add::add)
}

pub fn weighted_sum(peaks: impl Iterator<Item = f64>, decay_weight: f64) -> f64 {
    let mut peaks: Vec<f64> = peaks.filter(|&peak| peak > 0.0).collect();
    sort_descending(&mut peaks);
    let mut weight = 1.0;
    peaks
        .iter()
        .map(|peak| {
            let weighted = peak * weight;
            weight *= decay_weight;
            weighted
        })
        .fold(0.0, Add::add)
}

pub fn section_peaks<const N: usize>(
    strains: [&[f64]; N],
    start: &[f64],
    section: f64,
    carry: impl Fn(usize, f64) -> [f64; N],
) -> Vec<[f64; N]> {
    let Some(&first) = start.first() else {
        return Vec::new();
    };
    let mut section_end = (first / section).ceil() * section;
    let mut peaks = Vec::new();
    let mut peak = [0.0; N];
    for (index, &time) in start.iter().enumerate() {
        while time > section_end {
            peaks.push(peak);
            peak = carry(index - 1, section_end - start[index - 1]);
            if peak == [0.0; N] {
                section_end += ((time - section_end) / section).ceil().max(1.0) * section;
            } else {
                section_end += section;
            }
        }
        for (peak, strains) in peak.iter_mut().zip(strains) {
            *peak = strains[index].max(*peak);
        }
    }
    peaks.push(peak);
    peaks
}

pub fn isolated_peak_sum(strains: &[f64], start: &[f64]) -> f64 {
    const REDUCED_PEAKS: usize = 10;
    let mut peaks = section_peaks([strains], start, SECTION, |_, _| [0.0]).concat();
    peaks.retain(|&peak| peak > 0.0);
    sort_descending(&mut peaks);
    let mut weight = 1.0;
    peaks
        .iter()
        .enumerate()
        .map(|(rank, peak)| {
            let time = rank * REDUCED_TIME / REDUCED_PEAKS;
            let value = peak * REDUCTION.get(time).copied().unwrap_or(1.0) * weight;
            weight *= DECAY_WEIGHT;
            value
        })
        .sum()
}

#[derive(Clone, Copy)]
struct Peak {
    value: f64,
    length: usize,
}

#[derive(Default)]
struct StoredPeaks {
    peaks: Vec<Peak>,
    total_time: f64,
}

impl StoredPeaks {
    fn insert(&mut self, value: f64, length: f64) {
        let index = self.peaks.partition_point(|peak| peak.value >= value);
        let peak = Peak {
            value,
            length: length.round_ties_even() as usize,
        };
        self.peaks.insert(index, peak);
    }

    fn save(&mut self, value: f64, length: f64) {
        self.insert(value, length);
        self.total_time += length;
        while self.total_time > MAX_STORED_TIME {
            let Some(peak) = self.peaks.pop() else {
                break;
            };
            self.total_time -= peak.length as f64;
        }
    }
}

pub fn aim_difficulty(strains: &[f64], start: &[f64]) -> f64 {
    let (Some(&first_strain), Some(&first_start)) = (strains.first(), start.first()) else {
        return 0.0;
    };
    let mut stored = StoredPeaks::default();
    let mut queue: Vec<(f64, f64)> = Vec::new();
    let mut queue_start = 0;
    let mut section_begin = first_start;
    let mut section_end = section_begin + SECTION;
    let mut peak = first_strain;

    for index in 1..strains.len() {
        let time = start[index];
        while time > section_end {
            stored.save(peak, section_end - section_begin);
            section_begin = section_end;
            peak = strains[index - 1] * strain_decay(0.2, section_begin - start[index - 1]);
            if let Some(&(strain, queued_time)) = queue.get(queue_start) {
                queue_start += 1;
                section_end = queued_time + SECTION;
                peak = peak.max(strain);
            } else {
                section_end = section_begin + SECTION;
                if peak == 0.0
                    && stored.total_time + SECTION > MAX_STORED_TIME
                    && stored.total_time + SECTION - SECTION == stored.total_time
                {
                    while time > section_end && section_end - section_begin == SECTION {
                        section_begin = section_end;
                        section_end += SECTION;
                    }
                }
            }
        }
        let strain = strains[index];
        if strain > peak {
            queue.clear();
            queue_start = 0;
            stored.save(peak, time - section_begin);
            section_begin = time;
            section_end = time + SECTION;
            peak = strain;
        } else {
            while queue.len() > queue_start && queue[queue.len() - 1].0 < strain {
                queue.pop();
            }
            queue.push((strain, time));
        }
    }
    stored.insert(peak, section_end - section_begin);
    reduced_peak_sum(&stored.peaks)
}

fn reduced_peak_sum(peaks: &[Peak]) -> f64 {
    let mut reduced = Vec::with_capacity(peaks.len() + REDUCED_TIME / REDUCED_CHUNK + 1);
    reduced.extend(peaks.iter().filter(|peak| peak.value > 0.0));
    let mut time = 0;
    let mut hardest = 0;
    while time < REDUCED_TIME && hardest < reduced.len() {
        let Peak { value, length } = reduced[hardest];
        for offset in (0..length).step_by(REDUCED_CHUNK) {
            let reduction = REDUCTION.get(time + offset).copied().unwrap_or(1.0);
            reduced.push(Peak {
                value: value * reduction,
                length: REDUCED_CHUNK.min(length - offset),
            });
        }
        time += length;
        hardest += 1;
    }
    let reduced = &mut reduced[hardest..];
    reduced.sort_unstable_by(|a, b| b.value.total_cmp(&a.value));

    let section_decay = DECAY_WEIGHT.ln() / SECTION;
    let mut weight = 1.0;
    let mut difficulty = 0.0;
    for peak in reduced {
        let next_weight = weight * (section_decay * peak.length as f64).exp();
        difficulty += peak.value * (weight - next_weight);
        weight = next_weight;
    }
    difficulty / (1.0 - DECAY_WEIGHT)
}
