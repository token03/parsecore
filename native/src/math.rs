pub fn reverse_lerp(value: f64, start: f64, end: f64) -> f64 {
    ((value - start) / (end - start)).clamp(0.0, 1.0)
}

pub fn lerp(start: f64, end: f64, amount: f64) -> f64 {
    start + (end - start) * amount
}

pub fn smoothstep(value: f64, start: f64, end: f64) -> f64 {
    let x = reverse_lerp(value, start, end);
    x * x * (3.0 - 2.0 * x)
}

pub fn smootherstep(value: f64, start: f64, end: f64) -> f64 {
    let x = reverse_lerp(value, start, end);
    x * x * x * (x * (6.0 * x - 15.0) + 10.0)
}

pub fn logistic(value: f64, midpoint: f64, multiplier: f64, max: f64) -> f64 {
    max / (1.0 + (multiplier * (midpoint - value)).exp())
}

pub fn norm<const N: usize>(exponent: f64, values: [f64; N]) -> f64 {
    let sum: f64 = values
        .into_iter()
        .filter(|&value| value > 0.0)
        .map(|value| value.powf(exponent))
        .sum();
    sum.powf(1.0 / exponent)
}

pub fn strain_decay(base: f64, milliseconds: f64) -> f64 {
    (base.ln() * (milliseconds / 1000.0)).exp()
}

pub fn erf(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let t = 1.0 / (1.0 + 0.3275911 * x.abs());
    let tau = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf = if x.is_infinite() {
        1.0
    } else {
        1.0 - tau * (-x * x).exp()
    };
    erf.copysign(x)
}

pub fn erf_inv(x: f64) -> f64 {
    const A: f64 = 0.147;
    if x.abs() >= 1.0 {
        return f64::INFINITY.copysign(x);
    }
    if x == 0.0 {
        return 0.0;
    }
    let magnitude = x.abs();
    let ln = (1.0 - magnitude * magnitude).ln();
    let t1 = 2.0 / (std::f64::consts::PI * A) + ln / 2.0;
    let base = (t1 * t1 - ln / A).sqrt() - t1;
    let correction = if magnitude >= 0.85 {
        ((magnitude - 0.85) / 0.293).powi(8)
    } else {
        0.0
    };
    (base.sqrt() + correction).copysign(x)
}

pub fn sort_descending(values: &mut [f64]) {
    if values.iter().any(|value| value.is_sign_negative()) {
        values.sort_unstable_by(|a, b| b.total_cmp(a));
    } else {
        values.sort_unstable_by_key(|value| std::cmp::Reverse(value.to_bits()));
    }
}
