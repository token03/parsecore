use std::{
    f64::consts::{E, PI},
    ops::Range,
};

use crate::math::{logistic, reverse_lerp};

const MARGIN: f64 = 5.0;
const COMMON_RATIOS: [f64; 9] = [
    1.0,
    2.0,
    1.0 / 2.0,
    3.0,
    1.0 / 3.0,
    3.0 / 2.0,
    2.0 / 3.0,
    5.0 / 4.0,
    4.0 / 5.0,
];

struct Group {
    hits: Range<usize>,
    duration: f64,
    lead_in: f64,
    hit_interval: Option<f64>,
    hit_interval_ratio: f64,
    interval: f64,
    pattern_ratio: Option<f64>,
}

pub struct Rhythm {
    groups: Vec<Group>,
}

impl Rhythm {
    pub fn new(start: &[f64], delta: &[f64]) -> Self {
        let mut groups: Vec<Group> = Vec::new();
        for hits in group_by_interval(delta) {
            let previous = groups.last();
            let previous_hit_interval = previous.and_then(|group| group.hit_interval);
            let group_start = start[hits.start];
            let hit_interval = (hits.len() > 1).then(|| {
                let typical = typical_interval(&delta[hits.clone()], delta[hits.start + 1]);
                previous_hit_interval
                    .filter(|previous| (typical - previous).abs() <= MARGIN)
                    .unwrap_or(typical)
            });
            groups.push(Group {
                duration: start[hits.end - 1] - group_start,
                lead_in: delta[hits.start],
                hit_interval,
                hit_interval_ratio: hit_interval
                    .zip(previous_hit_interval)
                    .map_or(1.0, |(current, previous)| current / previous),
                interval: previous.map_or(f64::INFINITY, |previous| {
                    let interval = group_start - start[previous.hits.start];
                    if interval.abs() <= MARGIN {
                        0.0
                    } else {
                        interval
                    }
                }),
                pattern_ratio: None,
                hits,
            });
        }

        let intervals: Vec<f64> = groups.iter().map(|group| group.interval).collect();
        let mut previous_interval = None;
        for pattern in group_by_interval(&intervals) {
            let representative = if pattern.len() > 1 {
                pattern.start + 1
            } else {
                pattern.start
            };
            let interval = intervals[representative];
            groups[pattern.start].pattern_ratio =
                Some(previous_interval.map_or(1.0, |previous| interval / previous));
            previous_interval = Some(interval);
        }
        Self { groups }
    }

    pub fn changes(&self, hit_window: f64) -> impl Iterator<Item = (usize, f64)> {
        self.groups.iter().enumerate().map(move |(index, group)| {
            let penalty = self.repetition_penalty(index, hit_window);
            let previous = index.checked_sub(1).map(|index| &self.groups[index]);

            let mut change = ratio_difficulty(group.hit_interval_ratio) * penalty;
            let previous_interval = previous.and_then(|previous| previous.hit_interval);
            if let Some(previous) = previous_interval.filter(|_| group.hits.len() > 1) {
                let lengthening = group.duration - previous * group.hits.len() as f64;
                if lengthening > 0.0 {
                    change *= logistic(lengthening / hit_window, 0.35, 2.0, 1.0);
                }
            }
            change *= logistic(group.duration / hit_window, 0.3, 2.0, 1.0);

            let pattern = group.pattern_ratio.map_or(0.0, ratio_difficulty);
            let difficulty = (10.0 * change.powf(0.75)).max(1.15 * pattern);
            let gap_penalty = previous.map_or(1.0, long_gap_penalty);
            (group.hits.start, difficulty * penalty * gap_penalty)
        })
    }

    fn repetition_penalty(&self, index: usize, hit_window: f64) -> f64 {
        let longest = if self.groups[index].hits.len() < 6 {
            4
        } else {
            3
        };
        let repeats = (3..=longest).any(|count| self.repeats_interval(index, count));
        let duration_penalty = (1.0 - self.groups[index].duration * 2.0 / hit_window).max(0.5);
        if repeats {
            0.8 * duration_penalty
        } else {
            duration_penalty
        }
    }

    fn repeats_interval(&self, index: usize, count: usize) -> bool {
        let Some(first) = (index + 1).checked_sub(count) else {
            return false;
        };
        let groups = &self.groups[first..=index];
        if groups.iter().any(|group| group.hit_interval.is_none()) {
            return false;
        }
        let mut later = groups.iter().rev().filter_map(|group| group.hit_interval);
        while let Some(interval) = later.next() {
            if later
                .clone()
                .any(|earlier| (1.0 - interval / earlier).abs() <= 0.1)
            {
                return true;
            }
        }
        false
    }
}

pub fn closest_ratio(delta: f64, previous_delta: f64) -> f64 {
    let ratio = delta / previous_delta;
    let mut closest = COMMON_RATIOS[0];
    for candidate in COMMON_RATIOS {
        if (candidate - ratio).abs() < (closest - ratio).abs() {
            closest = candidate;
        }
    }
    closest
}

fn group_by_interval(intervals: &[f64]) -> Vec<Range<usize>> {
    let close = |a: usize, b: usize| (intervals[a] - intervals[b]).abs() <= MARGIN;
    let count = intervals.len();
    let mut groups = Vec::new();
    let mut start = 0;
    while start < count {
        let mut end = start + 1;
        while end + 1 < count && close(end, end + 1) {
            end += 1;
        }
        let includes_end = if end + 1 < count {
            intervals[end + 1] > intervals[end] + MARGIN
        } else {
            end < count && count > 2 && close(end, end - 1)
        };
        if includes_end {
            end += 1;
        }
        groups.push(start..end);
        start = end;
    }
    groups
}

fn typical_interval(intervals: &[f64], interval: f64) -> f64 {
    if intervals.iter().all(|&other| other == interval) {
        return interval.round_ties_even();
    }
    let mut distinct = intervals.to_vec();
    distinct.sort_unstable_by(f64::total_cmp);
    distinct.dedup();
    let mut cluster = &distinct[..0];
    let mut later = &distinct[..];
    while cluster.last().is_none_or(|&last| last < interval) {
        let first = later[0];
        let end = later.partition_point(|value| value - first <= MARGIN);
        (cluster, later) = later.split_at(end);
    }
    let middle = cluster.len() / 2;
    let median = if cluster.len() % 2 == 1 {
        cluster[middle]
    } else {
        (cluster[middle - 1] + cluster[middle]) / 2.0
    };
    median.round_ties_even()
}

fn long_gap_penalty(previous: &Group) -> f64 {
    let gap = previous.lead_in;
    let interval = previous.hit_interval.unwrap_or(gap);
    let gap_factor = logistic(gap / interval.max(1.0), 1.75, 20.0, 1.0);
    let length_factor = reverse_lerp(previous.hits.len() as f64, 8.0, 2.0);
    1.0 - 0.75 * gap_factor * length_factor
}

fn ratio_difficulty(ratio: f64) -> f64 {
    const TERMS: i32 = 8;
    let ratio = if ratio.is_normal() { ratio } else { 0.0 };
    let penalties: f64 = (1..=TERMS)
        .map(|term| (f64::from(term) * PI * ratio).cos().powi(4))
        .sum();
    let bell = |width: f64| (-E * (ratio - 1.0).powi(2) / (width * width)).exp();
    let difficulty = f64::from(TERMS) / (1.0 + ratio) - penalties + bell(0.5) - bell(0.3);
    difficulty.max(0.0) / 8_f64.sqrt()
}
