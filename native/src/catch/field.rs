use super::random::Random;
use crate::{
    beatmap::{Beatmap, HitKind, HitObject, Slider},
    curve::Curve,
    slider::{Nested, NestedKind, SliderTiming},
};

const WIDTH: f32 = 512.0;
const RNG_SEED: u32 = 1337;
const ALLOWED_CATCH_RANGE: f32 = 0.8;
const CATCHER_SIZE: f32 = 106.75;

#[derive(Clone, Copy, Debug)]
pub struct Fruit {
    pub x: f32,
    pub time: f64,
    pub object: usize,
}

pub struct Fruits {
    pub regular: Vec<Fruit>,
    pub hard_rock: Vec<Fruit>,
}

impl Fruits {
    pub fn new(map: &Beatmap) -> Result<Self, String> {
        let mut regular = Vec::with_capacity(map.objects.len());
        let mut hard_rock = Vec::with_capacity(map.objects.len());
        let mut offsets = HardRockOffsets::default();
        let mut curve = Curve::default();
        let mut nested = Vec::new();
        for (index, object) in map.objects.iter().enumerate() {
            let fruit = |x: f32, time: f64| Fruit {
                x: x.clamp(0.0, WIDTH),
                time,
                object: index,
            };
            match &object.kind {
                HitKind::Circle => {
                    let x = offsets.apply(object.pos.x, object.time);
                    regular.push(fruit(object.pos.x, object.time));
                    hard_rock.push(fruit(x, object.time));
                }
                HitKind::Slider(slider) => {
                    let points = &map.control_points[slider.points.clone()];
                    curve.rebuild(points, slider.length, false);
                    let timing = SliderTiming::new(map, object, slider, curve.length());
                    nested.clear();
                    timing.append_nested(object.time, &mut nested)?;

                    let start_x = object.pos.x.clamp(0.0, WIDTH);
                    let stream = regular.len();
                    regular.push(fruit(start_x + curve.position_at(0.0).x, object.time));
                    regular.extend(nested.iter().map(|event| {
                        fruit(start_x + curve.position_at(event.progress).x, event.time)
                    }));
                    hard_rock.extend_from_slice(&regular[stream..]);

                    let last_tick = timing.last_tick_time(object.time);
                    offsets.skip_droplets(droplet_count(object, &nested, last_tick));
                    offsets.last = Some(slider_end(map, object, slider));
                }
                HitKind::Spinner { duration } | HitKind::Hold { duration } => {
                    offsets.skip_bananas(banana_count(object.time, object.time + duration));
                }
            }
        }
        for fruits in [&mut regular, &mut hard_rock] {
            fruits.sort_by(|a, b| a.time.total_cmp(&b.time));
        }
        Ok(Self { regular, hard_rock })
    }
}

fn slider_end(map: &Beatmap, object: &HitObject, slider: &Slider) -> (f32, f64) {
    let last_point = map.control_points[slider.points.clone()].last();
    let offset = last_point.map_or(0.0, |point| point.pos.x);
    (object.pos.x + offset, object.time)
}

fn droplet_count(object: &HitObject, nested: &[Nested], last_tick_time: f64) -> usize {
    let droplets = nested
        .iter()
        .filter(|event| event.kind == NestedKind::Tick)
        .count();
    let tail = nested.len() - 1;
    let mut times = Vec::with_capacity(nested.len() + 2);
    times.push(object.time as i32);
    times.extend(nested[..tail].iter().map(|event| event.time as i32));
    times.push(last_tick_time as i32);
    times.push(nested[tail].time as i32);
    let tiny_droplets: usize = times
        .windows(2)
        .map(|pair| tiny_droplet_count(f64::from(pair[1]) - f64::from(pair[0])))
        .sum();
    droplets + tiny_droplets
}

fn tiny_droplet_count(gap: f64) -> usize {
    if gap <= 80.0 {
        return 0;
    }
    let mut spacing = gap;
    let mut intervals = 1;
    while spacing > 100.0 {
        spacing /= 2.0;
        intervals *= 2;
    }
    intervals - 1
}

fn banana_count(start: f64, end: f64) -> usize {
    let (start, end) = (start as i32, end as i32);
    let mut spacing = end.wrapping_sub(start) as f32;
    while spacing > 100.0 {
        spacing /= 2.0;
    }
    if spacing <= 0.0 {
        return 0;
    }
    let mut time = start as f32;
    let mut count = 0;
    while time <= end as f32 && time + spacing > time {
        time += spacing;
        count += 1;
    }
    count
}

struct HardRockOffsets {
    random: Random,
    last: Option<(f32, f64)>,
}

impl Default for HardRockOffsets {
    fn default() -> Self {
        Self {
            random: Random::new(RNG_SEED),
            last: None,
        }
    }
}

impl HardRockOffsets {
    fn skip_droplets(&mut self, count: usize) {
        for _ in 0..count {
            self.random.next();
        }
    }

    fn skip_bananas(&mut self, count: usize) {
        for _ in 0..count * 4 {
            self.random.next();
        }
    }

    fn apply(&mut self, x: f32, time: f64) -> f32 {
        let Some((last_x, last_time)) = self.last.filter(|(x, _)| x.abs() >= f32::EPSILON) else {
            self.last = Some((x, time));
            return x;
        };
        let distance = x - last_x;
        let elapsed = (time - last_time) as i32;
        if elapsed > 1000 {
            self.last = Some((x, time));
            return x;
        }
        if distance.abs() < f32::EPSILON {
            return self.shift_randomly(x, f64::from(elapsed) / 4.0);
        }

        let shifted = x + distance;
        let is_close = distance.abs() < (elapsed / 3) as f32;
        let x = if is_close && shifted > 0.0 && shifted < WIDTH {
            shifted
        } else {
            x
        };
        self.last = Some((x, time));
        x
    }

    fn shift_randomly(&mut self, x: f32, max_shift: f64) -> f32 {
        let rightwards = self.random.next_bool();
        let shift = f64::from(self.random.next_below(max_shift.max(0.0))).min(20.0) as f32;
        let (preferred, opposite) = if rightwards {
            (x + shift, x - shift)
        } else {
            (x - shift, x + shift)
        };
        if (0.0..=WIDTH).contains(&preferred) {
            preferred
        } else {
            opposite
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Reach {
    pub needs_hyper_dash: bool,
    pub distance_to_hyper_dash: f32,
}

pub fn catch_width(cs: f64) -> f32 {
    let scale = (1.0 - f64::from(0.7_f32) * ((cs - 5.0) / 5.0)) as f32;
    CATCHER_SIZE * scale.abs() * ALLOWED_CATCH_RANGE
}

pub fn reaches(fruits: &[Fruit], cs: f64) -> Vec<Reach> {
    const QUARTER_FRAME: f32 = 1000.0 / 60.0 / 4.0;
    let half_width = f64::from(catch_width(cs) / 2.0) / f64::from(ALLOWED_CATCH_RANGE);
    let mut last_rightwards = None;
    let mut last_excess = half_width;
    fruits
        .windows(2)
        .map(|pair| {
            let (current, next) = (&pair[0], &pair[1]);
            let rightwards = next.x > current.x;
            let elapsed = (next.time as i32).wrapping_sub(current.time as i32);
            let elapsed = f64::from(elapsed as f32 - QUARTER_FRAME);
            let leeway = if last_rightwards == Some(rightwards) {
                last_excess
            } else {
                half_width
            };
            let distance = f64::from((next.x - current.x).abs()) - leeway;
            let excess = (elapsed - distance) as f32;
            let needs_hyper_dash = excess < 0.0;
            last_rightwards = Some(rightwards);
            last_excess = if needs_hyper_dash {
                half_width
            } else {
                f64::from(excess).clamp(0.0, half_width)
            };
            Reach {
                needs_hyper_dash,
                distance_to_hyper_dash: excess.max(0.0),
            }
        })
        .collect()
}
