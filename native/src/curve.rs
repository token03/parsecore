use std::f64::consts::TAU;

use crate::pos::Pos;

const BEZIER_TOLERANCE: f32 = 0.25;
const CATMULL_DETAIL: usize = 50;
const CIRCULAR_ARC_TOLERANCE: f32 = 0.1;
const MAX_ARC_POINTS: usize = 1000;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PathKind {
    Bezier,
    Catmull,
    Linear,
    PerfectCurve,
}

#[derive(Clone, Copy, Debug)]
pub struct ControlPoint {
    pub pos: Pos,
    pub kind: Option<PathKind>,
}

#[derive(Default)]
pub struct Curve {
    path: Vec<Pos>,
    lengths: Vec<f64>,
    vertices: Vec<Pos>,
    bezier: BezierBuffers,
}

#[derive(Default)]
struct BezierBuffers {
    stack: Vec<Pos>,
    parent: Vec<Pos>,
    left: Vec<Pos>,
    right: Vec<Pos>,
    midpoints: Vec<Pos>,
}

impl Curve {
    pub fn rebuild(&mut self, points: &[ControlPoint], expected: Option<f64>, simplify: bool) {
        self.path.clear();
        self.vertices.clear();
        self.vertices.extend(points.iter().map(|point| point.pos));

        let mut removed_length = 0.0;
        let mut start = 0;
        for index in 0..points.len() {
            if points[index].kind.is_none() && index + 1 < points.len() {
                continue;
            }
            let previous_len = self.path.len();
            if index == start {
                self.path.push(self.vertices[index]);
            } else {
                let kind = points[start].kind.unwrap_or(PathKind::Linear);
                removed_length += self.append_segment(start, index, kind, simplify);
                if previous_len > 0 && self.path[previous_len - 1] == self.path[previous_len] {
                    self.path.remove(previous_len);
                }
            }
            start = index;
        }
        self.measure(expected, removed_length);
    }

    pub fn length(&self) -> f64 {
        self.lengths.last().copied().unwrap_or(0.0)
    }

    pub fn position_at(&self, progress: f64) -> Pos {
        let distance = progress.clamp(0.0, 1.0) * self.length();
        let index = self.lengths.partition_point(|&length| length < distance);
        let Some(&last) = self.path.last() else {
            return Pos::default();
        };
        if index == 0 {
            return self.path[0];
        }
        let Some(&end) = self.path.get(index) else {
            return last;
        };
        let start = self.path[index - 1];
        let (before, after) = (self.lengths[index - 1], self.lengths[index]);
        if (before - after).abs() <= f64::EPSILON {
            return start;
        }
        start + (end - start) * ((distance - before) / (after - before)) as f32
    }

    fn append_segment(&mut self, start: usize, end: usize, kind: PathKind, simplify: bool) -> f64 {
        let points = &self.vertices[start..=end];
        match (kind, points) {
            (PathKind::Linear, _) => self.path.extend_from_slice(points),
            (PathKind::PerfectCurve, &[a, b, c]) if append_arc(&mut self.path, a, b, c) => {}
            (PathKind::Catmull, _) => {
                let first = self.path.len();
                append_catmull(&mut self.path, points);
                if simplify {
                    return simplify_catmull(&mut self.path, first);
                }
            }
            _ => self.bezier.append(&mut self.path, points),
        }
        0.0
    }

    fn measure(&mut self, expected: Option<f64>, removed_length: f64) {
        let Self { path, lengths, .. } = self;
        lengths.clear();
        lengths.push(0.0);
        let mut total = removed_length;
        lengths.extend(path.windows(2).map(|pair| {
            total += f64::from(pair[0].distance(pair[1]));
            total
        }));

        let Some(expected) = expected.filter(|length| (total - length).abs() >= f64::EPSILON)
        else {
            return;
        };
        if matches!(path[..], [.., a, b] if a == b) && expected > total {
            lengths.push(total);
            return;
        }
        if lengths.len() == 1 {
            return;
        }

        lengths.pop();
        let valid = lengths
            .iter()
            .rposition(|&length| length < expected)
            .map_or(0, |index| index + 1);
        if valid < lengths.len() {
            lengths.truncate(valid);
            path.truncate(valid + 1);
            if lengths.is_empty() {
                lengths.push(0.0);
                return;
            }
        }
        let end = lengths.len();
        let direction = (path[end] - path[end - 1]).normalize();
        path[end] = path[end - 1] + direction * (expected - lengths[end - 1]) as f32;
        lengths.push(expected);
    }
}

impl BezierBuffers {
    fn append(&mut self, path: &mut Vec<Pos>, points: &[Pos]) {
        let count = points.len();
        for buffer in [
            &mut self.parent,
            &mut self.left,
            &mut self.right,
            &mut self.midpoints,
        ] {
            buffer.clear();
            buffer.resize(count, Pos::default());
        }
        self.stack.clear();
        self.stack.extend_from_slice(points);

        while !self.stack.is_empty() {
            let parent_start = self.stack.len() - count;
            self.parent.copy_from_slice(&self.stack[parent_start..]);
            self.stack.truncate(parent_start);

            self.subdivide();
            if is_flat(&self.parent) {
                self.append_flat(path);
            } else {
                self.stack.extend_from_slice(&self.right);
                self.stack.extend_from_slice(&self.left);
            }
        }
        path.push(points[count - 1]);
    }

    fn subdivide(&mut self) {
        let count = self.parent.len();
        self.midpoints.copy_from_slice(&self.parent);
        for index in (0..count).rev() {
            self.left[count - 1 - index] = self.midpoints[0];
            self.right[index] = self.midpoints[index];
            for inner in 0..index {
                self.midpoints[inner] = (self.midpoints[inner] + self.midpoints[inner + 1]) * 0.5;
            }
        }
    }

    fn append_flat(&self, path: &mut Vec<Pos>) {
        let count = self.parent.len();
        let at = |index: usize| {
            if index < count {
                self.left[index]
            } else {
                self.right[index - count + 1]
            }
        };
        path.push(self.parent[0]);
        path.extend((1..count - 1).map(|index| {
            let middle = 2 * index;
            (at(middle - 1) + at(middle) * 2.0 + at(middle + 1)) * 0.25
        }));
    }
}

fn is_flat(points: &[Pos]) -> bool {
    const LIMIT: f32 = BEZIER_TOLERANCE * BEZIER_TOLERANCE * 4.0;
    points.windows(3).all(|window| {
        let bend = window[0] - window[1] * 2.0 + window[2];
        bend.dot(bend) <= LIMIT
    })
}

fn append_arc(path: &mut Vec<Pos>, a: Pos, b: Pos, c: Pos) -> bool {
    if ((b.y - a.y) * (c.x - a.x) - (b.x - a.x) * (c.y - a.y)).abs() <= f32::EPSILON {
        return false;
    }
    let divisor = 2.0 * (a.x * (b - c).y + b.x * (c - a).y + c.x * (a - b).y);
    let (a_squared, b_squared, c_squared) = (a.dot(a), b.dot(b), c.dot(c));
    let centre = Pos::new(
        (a_squared * (b - c).y + b_squared * (c - a).y + c_squared * (a - b).y) / divisor,
        (a_squared * (c - b).x + b_squared * (a - c).x + c_squared * (b - a).x) / divisor,
    );
    let (from_a, from_c) = (a - centre, c - centre);
    let radius = from_a.length();
    let start = f64::from(from_a.y).atan2(f64::from(from_a.x));
    let mut end = f64::from(from_c.y).atan2(f64::from(from_c.x));
    while end < start {
        end += TAU;
    }
    let mut range = end - start;
    let mut direction = 1.0;
    let chord = c - a;
    if Pos::new(chord.y, -chord.x).dot(b - a) < 0.0 {
        direction = -1.0;
        range = TAU - range;
    }

    let step = 2.0 * (1.0 - CIRCULAR_ARC_TOLERANCE / radius).acos();
    let count = if 2.0 * radius <= CIRCULAR_ARC_TOLERANCE || step.abs() <= f32::EPSILON {
        2
    } else {
        ((range / f64::from(step)).ceil() as usize).max(2)
    };
    if count >= MAX_ARC_POINTS {
        return false;
    }
    path.extend((0..count).map(|index| {
        let theta = start + index as f64 / (count - 1) as f64 * (direction * range);
        let (sin, cos) = theta.sin_cos();
        centre + Pos::new(cos as f32, sin as f32) * radius
    }));
    true
}

fn append_catmull(path: &mut Vec<Pos>, points: &[Pos]) {
    for index in 0..points.len() - 1 {
        let v2 = points[index];
        let v1 = if index > 0 { points[index - 1] } else { v2 };
        let v3 = points[index + 1];
        let v4 = points.get(index + 2).copied().unwrap_or(v3 * 2.0 - v2);
        let linear = v3 - v1;
        let quadratic = v1 * 2.0 - v2 * 5.0 + v3 * 4.0 - v4;
        let cubic = (v2 - v3) * 3.0 - v1 + v4;
        let at = |step: usize| {
            let t = step as f32 / CATMULL_DETAIL as f32;
            (v2 * 2.0 + linear * t + quadratic * (t * t) + cubic * (t * t * t)) * 0.5
        };
        path.extend((0..CATMULL_DETAIL).flat_map(|step| [at(step), at(step + 1)]));
    }
}

fn simplify_catmull(path: &mut Vec<Pos>, first: usize) -> f64 {
    const MAX_GAP: f64 = 6.0;
    let segment = path.split_off(first);
    let mut start = None;
    let mut skipped = 0.0;
    let mut removed_length = 0.0;
    for (index, &point) in segment.iter().enumerate() {
        let Some(origin) = start else {
            path.push(point);
            start = Some(point);
            continue;
        };
        let direct = f64::from(point.distance(origin));
        skipped += f64::from(segment[index - 1].distance(point));
        let ends_knot = (index + 1).is_multiple_of(CATMULL_DETAIL * 2);
        if direct > MAX_GAP || ends_knot || index + 1 == segment.len() {
            path.push(point);
            removed_length += skipped - direct;
            start = None;
            skipped = 0.0;
        }
    }
    removed_length
}
