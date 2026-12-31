use std::ops::Range;

use crate::{
    curve::{ControlPoint, PathKind},
    pos::Pos,
};

const LATEST_VERSION: i32 = 14;
const FIRST_LAZER_VERSION: i32 = 128;
const MAX_VALUE: f64 = i32::MAX as f64;
const MAX_COORDINATE: f64 = 131_072.0;
const MAX_REPEATS: i32 = 9000;
const DEFAULT_BEAT_LENGTH: f64 = 1000.0;
const SECTIONS: [&[u8]; 11] = [
    b"General",
    b"Editor",
    b"Metadata",
    b"Difficulty",
    b"Events",
    b"TimingPoints",
    b"Colours",
    b"HitObjects",
    b"Variables",
    b"CatchTheBeat",
    b"Mania",
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Osu,
    Taiko,
    Catch,
    Mania,
}

#[derive(Clone, Debug)]
pub enum HitKind {
    Circle,
    Slider(Slider),
    Spinner { duration: f64 },
    Hold { duration: f64 },
}

#[derive(Clone, Debug)]
pub struct Slider {
    pub spans: i32,
    pub length: Option<f64>,
    pub points: Range<usize>,
}

#[derive(Clone, Debug)]
pub struct HitObject {
    pub pos: Pos,
    pub time: f64,
    pub sound: u8,
    pub kind: HitKind,
}

#[derive(Clone, Copy, Debug)]
pub struct TimingPoint {
    pub time: f64,
    pub beat_length: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct VelocityPoint {
    pub time: f64,
    pub velocity: f64,
    pub generates_ticks: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct EffectPoint {
    pub time: f64,
    pub kiai: bool,
    pub scroll_speed: f64,
}

#[derive(Debug)]
pub struct Beatmap {
    pub mode: Mode,
    pub version: i32,
    pub stack_leniency: f32,
    pub ar: f32,
    pub cs: f32,
    pub hp: f32,
    pub od: f32,
    pub slider_multiplier: f64,
    pub slider_tick_rate: f64,
    pub objects: Vec<HitObject>,
    pub control_points: Vec<ControlPoint>,
    pub objects_pruned: bool,
    timing: Vec<TimingPoint>,
    velocities: Vec<VelocityPoint>,
    effects: Vec<EffectPoint>,
}

impl Beatmap {
    pub fn parse(data: &[u8], max_objects: Option<usize>) -> Self {
        Parser::new(max_objects.unwrap_or(usize::MAX)).parse(data)
    }

    pub fn beat_length_at(&self, time: f64) -> f64 {
        let index = self.timing.partition_point(|point| point.time <= time);
        self.timing
            .get(index.saturating_sub(1))
            .map_or(DEFAULT_BEAT_LENGTH, |point| point.beat_length)
    }

    pub fn velocity_at(&self, time: f64) -> (f64, bool) {
        let index = self.velocities.partition_point(|point| point.time <= time);
        index.checked_sub(1).map_or((1.0, true), |index| {
            let point = self.velocities[index];
            (point.velocity, point.generates_ticks)
        })
    }

    pub fn scroll_speed_at(&self, time: f64) -> f64 {
        let index = self.effects.partition_point(|point| point.time <= time);
        index
            .checked_sub(1)
            .map_or(1.0, |index| self.effects[index].scroll_speed)
    }
}

trait Timed: Copy {
    fn time(&self) -> f64;
    fn repeats(&self, active: Option<&Self>) -> bool;
}

impl Timed for TimingPoint {
    fn time(&self) -> f64 {
        self.time
    }

    fn repeats(&self, _: Option<&Self>) -> bool {
        false
    }
}

impl Timed for VelocityPoint {
    fn time(&self) -> f64 {
        self.time
    }

    fn repeats(&self, active: Option<&Self>) -> bool {
        let (velocity, ticks) =
            active.map_or((1.0, true), |point| (point.velocity, point.generates_ticks));
        self.generates_ticks == ticks && (self.velocity - velocity).abs() <= f64::EPSILON
    }
}

impl Timed for EffectPoint {
    fn time(&self) -> f64 {
        self.time
    }

    fn repeats(&self, active: Option<&Self>) -> bool {
        let (kiai, speed) = active.map_or((false, 1.0), |point| (point.kiai, point.scroll_speed));
        self.kiai == kiai && (self.scroll_speed - speed).abs() <= f64::EPSILON
    }
}

struct Timeline<T> {
    pending: Option<T>,
    points: Vec<T>,
}

impl<T> Default for Timeline<T> {
    fn default() -> Self {
        Self {
            pending: None,
            points: Vec::new(),
        }
    }
}

impl<T: Timed> Timeline<T> {
    fn push(&mut self, point: T, timing_change: bool) {
        if !timing_change || self.pending.is_none() {
            self.pending = Some(point);
        }
    }

    fn flush(&mut self) {
        let Some(point) = self.pending.take() else {
            return;
        };
        let index = self
            .points
            .partition_point(|other| other.time() <= point.time());
        let active = index.checked_sub(1).map(|index| self.points[index]);
        if point.repeats(active.as_ref()) {
            return;
        }
        if active.is_some_and(|active| active.time() == point.time()) {
            self.points[index - 1] = point;
        } else {
            self.points.insert(index, point);
        }
    }

    fn finish(mut self) -> Vec<T> {
        self.flush();
        self.points
    }
}

struct Parser {
    map: Beatmap,
    max_objects: usize,
    has_ar: bool,
    pending_time: f64,
    timing: Timeline<TimingPoint>,
    velocities: Timeline<VelocityPoint>,
    effects: Timeline<EffectPoint>,
    vertices: Vec<Pos>,
}

impl Parser {
    fn new(max_objects: usize) -> Self {
        Self {
            map: Beatmap {
                mode: Mode::Osu,
                version: LATEST_VERSION,
                stack_leniency: 0.7,
                ar: 5.0,
                cs: 5.0,
                hp: 5.0,
                od: 5.0,
                slider_multiplier: 1.4,
                slider_tick_rate: 1.0,
                objects: Vec::new(),
                control_points: Vec::new(),
                objects_pruned: false,
                timing: Vec::new(),
                velocities: Vec::new(),
                effects: Vec::new(),
            },
            max_objects,
            has_ar: false,
            pending_time: 0.0,
            timing: Timeline::default(),
            velocities: Timeline::default(),
            effects: Timeline::default(),
            vertices: Vec::new(),
        }
    }

    fn parse(mut self, data: &[u8]) -> Beatmap {
        let data = data.strip_prefix(b"\xef\xbb\xbf").unwrap_or(data);
        let mut section: &[u8] = b"";
        for line in data.split(|&byte| byte == b'\n') {
            let line = line.trim_ascii_end();
            if line.is_empty() || line.trim_ascii_start().starts_with(b"//") {
                continue;
            }
            if let Some(name) = section_name(line) {
                section = name;
                continue;
            }
            match section {
                b"" => self.parse_version(line),
                b"General" => self.parse_general(line),
                b"Difficulty" => self.parse_difficulty(line),
                b"TimingPoints" => self.parse_timing(line),
                b"HitObjects" => self.parse_object(line),
                _ => None,
            };
        }
        self.finish()
    }

    fn finish(self) -> Beatmap {
        let mut map = self.map;
        map.timing = self.timing.finish();
        map.velocities = self.velocities.finish();
        map.effects = self.effects.finish();
        map.ar = map.ar.clamp(0.0, 10.0);
        map.hp = map.hp.clamp(0.0, 10.0);
        map.od = map.od.clamp(0.0, 10.0);
        map.cs = if map.mode == Mode::Mania {
            map.cs.clamp(1.0, 18.0)
        } else {
            map.cs.clamp(0.0, 10.0)
        };
        map.slider_multiplier = map.slider_multiplier.clamp(0.4, 3.6);
        map.slider_tick_rate = map.slider_tick_rate.clamp(0.5, 8.0);
        if !map.objects.is_sorted_by_key(|object| object.time) {
            map.objects.sort_by(|a, b| a.time.total_cmp(&b.time));
        }
        map
    }

    fn parse_version(&mut self, line: &[u8]) -> Option<()> {
        let version = line.strip_prefix(b"osu file format v")?;
        self.map.version = integer(version)?;
        Some(())
    }

    fn parse_general(&mut self, line: &[u8]) -> Option<()> {
        let (key, value) = key_value(line)?;
        match key {
            b"StackLeniency" => self.map.stack_leniency = number(value)? as f32,
            b"Mode" => {
                self.map.mode = match value {
                    b"0" => Mode::Osu,
                    b"1" => Mode::Taiko,
                    b"2" => Mode::Catch,
                    b"3" => Mode::Mania,
                    _ => return None,
                }
            }
            _ => {}
        }
        Some(())
    }

    fn parse_difficulty(&mut self, line: &[u8]) -> Option<()> {
        let (key, value) = key_value(line)?;
        let map = &mut self.map;
        match key {
            b"HPDrainRate" => map.hp = number(value)? as f32,
            b"CircleSize" => map.cs = number(value)? as f32,
            b"OverallDifficulty" => {
                map.od = number(value)? as f32;
                if !self.has_ar {
                    map.ar = map.od;
                }
            }
            b"ApproachRate" => {
                map.ar = number(value)? as f32;
                self.has_ar = true;
            }
            b"SliderMultiplier" => map.slider_multiplier = number(value)?,
            b"SliderTickRate" => map.slider_tick_rate = number(value)?,
            _ => {}
        }
        Some(())
    }

    fn parse_timing(&mut self, line: &[u8]) -> Option<()> {
        let mut fields = uncommented(line).split(|&byte| byte == b',');
        let time = number(fields.next()?)?;
        let beat_length = any_number(fields.next()?)?;
        if beat_length.abs() > MAX_VALUE {
            return None;
        }
        if let Some(signature) = fields.next()
            && integer(signature)? < 1
        {
            return None;
        }
        let timing_change = fields
            .nth(3)
            .is_none_or(|field| field.first() == Some(&b'1'));
        let kiai = match fields.next() {
            Some(flags) => integer(flags)? & 1 != 0,
            None => false,
        };
        if timing_change && beat_length.is_nan() {
            return None;
        }

        if (time - self.pending_time).abs() >= f64::EPSILON {
            self.timing.flush();
            self.velocities.flush();
            self.effects.flush();
        }
        self.pending_time = time;
        let speed = if beat_length < 0.0 {
            100.0 / -beat_length
        } else {
            1.0
        };
        if timing_change {
            let point = TimingPoint {
                time,
                beat_length: beat_length.clamp(6.0, 60_000.0),
            };
            self.timing.push(point, timing_change);
        }
        let velocity = VelocityPoint {
            time,
            velocity: speed.clamp(0.1, 10.0),
            generates_ticks: !beat_length.is_nan(),
        };
        self.velocities.push(velocity, timing_change);
        let scrolls = matches!(self.map.mode, Mode::Taiko | Mode::Mania);
        let effect = EffectPoint {
            time,
            kiai,
            scroll_speed: if scrolls {
                speed.clamp(0.01, 10.0)
            } else {
                1.0
            },
        };
        self.effects.push(effect, timing_change);
        Some(())
    }

    fn parse_object(&mut self, line: &[u8]) -> Option<()> {
        if self.map.objects.len() >= self.max_objects {
            self.map.objects_pruned = true;
            return None;
        }
        let line = uncommented(line);
        let (pos, time, flags, sound, rest) = self.object_header(line)?;
        let mut fields = rest.split(|&byte| byte == b',');

        let kind = if flags & 1 != 0 {
            check_samples(fields.next())?;
            HitKind::Circle
        } else if flags & 2 != 0 {
            let path = fields.next()?;
            let spans = integer(fields.next()?)?;
            if spans > MAX_REPEATS {
                return None;
            }
            let length = match fields.next() {
                Some(field) => limited(field, MAX_COORDINATE)?.max(0.0),
                None => 0.0,
            };
            check_samples(fields.nth(2))?;
            HitKind::Slider(Slider {
                spans: spans.max(1),
                length: (length.abs() >= f64::EPSILON).then_some(length),
                points: self.parse_path(path, pos)?,
            })
        } else if flags & 8 != 0 {
            let end = number(fields.next()?)?;
            check_samples(fields.next())?;
            HitKind::Spinner {
                duration: (end - time).max(0.0),
            }
        } else if flags & 128 != 0 {
            let end = match fields.next().filter(|field| !field.is_empty()) {
                Some(field) => {
                    let split = field.iter().position(|&byte| byte == b':');
                    let (end, samples) =
                        split.map_or((field, None), |at| (&field[..at], Some(&field[at + 1..])));
                    check_samples(samples)?;
                    number(end)?.max(time)
                }
                None => time,
            };
            HitKind::Hold {
                duration: end - time,
            }
        } else {
            return None;
        };
        self.map.objects.push(HitObject {
            pos,
            time,
            sound,
            kind,
        });
        Some(())
    }

    fn object_header<'a>(&self, line: &'a [u8]) -> Option<(Pos, f64, i32, u8, &'a [u8])> {
        if let Some(([x, y, time, flags, sound], rest)) = unsigned_header(line)
            && x <= MAX_COORDINATE as i32
            && y <= MAX_COORDINATE as i32
        {
            return Some((
                Pos::new(x as f32, y as f32),
                f64::from(time),
                flags,
                sound as u8,
                rest,
            ));
        }
        let mut fields = line.splitn(6, |&byte| byte == b',');
        let pos = self.position(fields.next()?, fields.next()?)?;
        let time = number(fields.next()?)?;
        let flags = integer(fields.next()?)?;
        let sound = integer(fields.next()?)? as u8;
        Some((pos, time, flags, sound, fields.next().unwrap_or_default()))
    }

    fn position(&self, x: &[u8], y: &[u8]) -> Option<Pos> {
        let (x, y) = (limited(x, MAX_COORDINATE)?, limited(y, MAX_COORDINATE)?);
        Some(if self.map.version >= FIRST_LAZER_VERSION {
            Pos::new(x as f32, y as f32)
        } else {
            Pos::new(x as i32 as f32, y as i32 as f32)
        })
    }

    fn parse_path(&mut self, path: &[u8], origin: Pos) -> Option<Range<usize>> {
        let start = self.map.control_points.len();
        let parsed = self.parse_segments(path, origin);
        if parsed.is_none() {
            self.map.control_points.truncate(start);
        }
        parsed.map(|()| start..self.map.control_points.len())
    }

    fn parse_segments(&mut self, path: &[u8], origin: Pos) -> Option<()> {
        let mut tokens = path.split(|&byte| byte == b'|').peekable();
        let mut kind = path_kind(tokens.next()?);
        self.vertices.clear();
        self.vertices.push(Pos::default());
        while let Some(&token) = tokens.peek() {
            if !token.first()?.is_ascii_alphabetic() {
                self.vertices.push(self.path_point(token, origin)?);
                tokens.next();
                continue;
            }
            tokens.next();
            let shared_end = match tokens.peek() {
                Some(&token) => Some(self.path_point(token, origin)?),
                None => None,
            };
            self.append_segment(kind, shared_end);
            self.vertices.clear();
            kind = path_kind(token);
        }
        self.append_segment(kind, None);
        Some(())
    }

    fn path_point(&self, token: &[u8], origin: Pos) -> Option<Pos> {
        let mut coordinates = token.split(|&byte| byte == b':');
        Some(self.position(coordinates.next()?, coordinates.next()?)? - origin)
    }

    fn append_segment(&mut self, mut kind: PathKind, shared_end: Option<Pos>) {
        self.vertices.extend(shared_end);
        let vertices = &self.vertices;
        if kind == PathKind::PerfectCurve {
            kind = match vertices[..] {
                [a, b, c] if (b.y - a.y) * (c.x - a.x) == (b.x - a.x) * (c.y - a.y) => {
                    PathKind::Linear
                }
                [_, _, _] => PathKind::PerfectCurve,
                _ => PathKind::Bezier,
            };
        }
        let count = vertices.len() - usize::from(shared_end.is_some());
        let points = &mut self.map.control_points;
        let first = points.len();
        for index in 0..count {
            let repeated = index > 0
                && vertices[index] == vertices[index - 1]
                && !(kind == PathKind::Catmull && index > 1)
                && index + 1 != count;
            if repeated {
                if let Some(previous) = points[first..].last_mut() {
                    previous.kind = Some(kind);
                }
                continue;
            }
            points.push(ControlPoint {
                pos: vertices[index],
                kind: (index == 0).then_some(kind),
            });
        }
    }
}

fn section_name(line: &[u8]) -> Option<&'static [u8]> {
    let name = line.strip_prefix(b"[")?.strip_suffix(b"]")?;
    SECTIONS.into_iter().find(|&section| section == name)
}

fn path_kind(token: &[u8]) -> PathKind {
    match token.first() {
        Some(b'B') => PathKind::Bezier,
        Some(b'L') => PathKind::Linear,
        Some(b'P') => PathKind::PerfectCurve,
        _ => PathKind::Catmull,
    }
}

fn key_value(line: &[u8]) -> Option<(&[u8], &[u8])> {
    let line = uncommented(line);
    let split = line.iter().position(|&byte| byte == b':')?;
    Some((line[..split].trim_ascii(), line[split + 1..].trim_ascii()))
}

fn uncommented(line: &[u8]) -> &[u8] {
    if !line.contains(&b'/') {
        return line;
    }
    let comment = line.windows(2).position(|pair| pair == b"//");
    &line[..comment.unwrap_or(line.len())]
}

fn unsigned_header(mut line: &[u8]) -> Option<([i32; 5], &[u8])> {
    let mut fields = [0; 5];
    for field in &mut fields {
        let mut digits = 0;
        while let Some(&byte @ b'0'..=b'9') = line.get(digits) {
            if digits == 9 {
                return None;
            }
            *field = *field * 10 + i32::from(byte - b'0');
            digits += 1;
        }
        if digits == 0 {
            return None;
        }
        line = line[digits..].strip_prefix(b",")?;
    }
    Some((fields, line))
}

fn check_samples(samples: Option<&[u8]>) -> Option<()> {
    let samples = samples.unwrap_or_default();
    if samples.is_empty() || samples.starts_with(b"0:0:0:0:") {
        return Some(());
    }
    samples
        .split(|&byte| byte == b':')
        .take(4)
        .try_for_each(|field| integer(field).map(drop))
}

fn number(field: &[u8]) -> Option<f64> {
    limited(field, MAX_VALUE)
}

fn limited(field: &[u8], limit: f64) -> Option<f64> {
    any_number(field).filter(|value| value.abs() <= limit)
}

fn any_number(field: &[u8]) -> Option<f64> {
    exact_decimal(field).or_else(|| std::str::from_utf8(field).ok()?.trim().parse().ok())
}

fn integer(field: &[u8]) -> Option<i32> {
    let digits = field.strip_prefix(b"-").unwrap_or(field);
    if digits.is_empty() || digits.len() > 9 || !digits.iter().all(u8::is_ascii_digit) {
        return std::str::from_utf8(field).ok()?.trim().parse().ok();
    }
    let value = digits
        .iter()
        .fold(0, |value, &digit| value * 10 + i32::from(digit - b'0'));
    Some(if digits.len() < field.len() {
        -value
    } else {
        value
    })
}

fn exact_decimal(field: &[u8]) -> Option<f64> {
    const MAX_EXACT_DIGITS: usize = 15;
    const SCALES: [f64; MAX_EXACT_DIGITS + 1] = [
        1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
    ];
    let digits = field.strip_prefix(b"-").unwrap_or(field);
    if digits.len() > MAX_EXACT_DIGITS {
        return None;
    }
    let mut mantissa = 0_u64;
    let mut fraction_start = None;
    for (index, &byte) in digits.iter().enumerate() {
        match byte {
            b'0'..=b'9' => mantissa = mantissa * 10 + u64::from(byte - b'0'),
            b'.' if fraction_start.is_none() => fraction_start = Some(index + 1),
            _ => return None,
        }
    }
    let point = usize::from(fraction_start.is_some());
    if digits.len() == point {
        return None;
    }
    let scale = fraction_start.map_or(0, |start| digits.len() - start);
    let value = mantissa as f64 / SCALES[scale];
    Some(if digits.len() < field.len() {
        -value
    } else {
        value
    })
}
