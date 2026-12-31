use super::{Geometry, Shared, geometry::Kind, strain_rating, timing::Timing};
use crate::{
    aggregate::{SECTION, section_peaks},
    math::strain_decay,
};

pub fn ratings(shared: &Shared<'_>, geometry: &Geometry) -> [f64; 2] {
    let timing = &shared.timing;
    let count = timing.time.len();
    if count < 2 {
        return [0.0; 2];
    }
    let scale = 52.0 / geometry.radius;
    let preempt = shared.settings.preempt();
    let fade_in = 400.0 * (preempt / 450.0).min(1.0);
    let multiplier = (0.985 + shared.overall_difficulty.max(0.0).powi(2) / 4000.0) * 0.058;
    let mut visible = Vec::with_capacity(count - 1);
    let mut hidden = Vec::with_capacity(count - 1);
    let mut strain = [0.0; 2];
    for index in 1..count {
        let decay = strain_decay(0.15, timing.delta[index]);
        strain[0] *= decay;
        strain[1] *= decay;
        if !timing.is_spinner(index) {
            let [jump, hidden_jump] =
                object_difficulty(timing, geometry, index, scale, preempt, fade_in);
            strain[0] += jump * multiplier;
            strain[1] += hidden_jump * multiplier;
        }
        visible.push(strain[0]);
        hidden.push(strain[1]);
    }
    let peaks = section_peaks(
        [&visible, &hidden],
        &timing.start[1..],
        SECTION,
        |i, gap| {
            let decay = strain_decay(0.15, gap);
            [visible[i] * decay, hidden[i] * decay]
        },
    );
    let length = count as f64 / 200.0;
    let bonus = 0.7 + 0.1 * length.min(1.0) + 0.2 * (length - 1.0).clamp(0.0, 1.0);
    std::array::from_fn(|i| strain_rating(peaks.iter().map(|peak| peak[i]).sum::<f64>() * bonus))
}

fn object_difficulty(
    timing: &Timing<'_>,
    geometry: &Geometry,
    index: usize,
    scale: f64,
    preempt: f64,
    fade_in: f64,
) -> [f64; 2] {
    let fade_start = timing.time[index] - preempt;
    let fade_out = fade_start
        + if timing.is_slider(index) {
            fade_in
        } else {
            preempt * 0.4
        };
    let mut elapsed = 0.0;
    let mut proximity = 1.0;
    let mut repeats = 0.0;
    let mut jump = 0.0;
    let mut hidden_jump = 0.0;
    for past in (index.saturating_sub(10).max(1)..index).rev() {
        elapsed += timing.adjusted_delta[past + 1];
        if timing.is_spinner(past) {
            continue;
        }
        let distance = f64::from(geometry.stacked[index].distance(geometry.stacked_end[past]));
        if past + 1 == index {
            proximity = (distance / 75.0).min(1.0);
        }
        let stack = (geometry.lazy_jump[past] / scale / 25.0).min(1.0);
        let weight = stack * scale * distance / elapsed;
        let time = timing.time[past];
        let opacity = ((time - fade_start) / fade_in).clamp(0.0, 1.0);
        let remaining = 1.0 - ((time - fade_out) / (preempt * 0.3)).clamp(0.0, 1.0);
        jump += weight * (1.0 + 0.4 * (1.0 - opacity));
        hidden_jump += weight * (1.0 + 0.4 * (1.0 - opacity.min(remaining)));
        if let (Some(a), Some(b)) = (geometry.angle[index], geometry.angle[past])
            && (a - b).abs() < 0.02
        {
            repeats += 1.0 - 0.1 * (index - past - 1) as f64;
        }
    }
    let angle = 0.2 + 0.8 / (1.0 + repeats);
    let slider = if let Kind::Slider(path) = &timing.objects[index].kind {
        let travel = geometry.lazy_travel[index] / scale;
        (travel / timing.travel_time[index] - 0.5).max(0.0).sqrt() * travel
            / (1.0 + f64::from(path.repeats))
            * 1.3
    } else {
        0.0
    };
    [
        (proximity * jump).powi(2) * angle + slider,
        (proximity * hidden_jump).powi(2) * 1.2 * angle + slider,
    ]
}
