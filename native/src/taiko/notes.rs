use std::{f64::consts::E, ops::Range};

use crate::{
    beatmap::{Beatmap, HitKind},
    math::logistic,
};

const WHISTLE_OR_CLAP: u8 = 2 | 8;
const MAX_REPETITION_INTERVAL: usize = 16;

pub const CONTEXT: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Colour {
    Centre,
    Rim,
    Other,
}

#[derive(Clone, Debug)]
pub struct Note {
    pub time: f64,
    pub is_hit: bool,
    pub index_in_streak: usize,
    pub previous_change: Option<usize>,
    pub next_change: Option<usize>,
    pub same_colour_2_back: Option<usize>,
    pub same_colour_8_back: Option<usize>,
    pub colour_change: f64,
}

pub struct Notes {
    pub list: Vec<Note>,
    pub hits: Vec<usize>,
    pub context_time: f64,
    pub hit_count: u32,
}

impl Notes {
    pub fn new(map: &Beatmap) -> Self {
        let colours: Vec<Colour> = map
            .objects
            .iter()
            .map(|object| match object.kind {
                HitKind::Circle if object.sound & WHISTLE_OR_CLAP != 0 => Colour::Rim,
                HitKind::Circle => Colour::Centre,
                _ => Colour::Other,
            })
            .collect();
        let hit_count = colours
            .iter()
            .filter(|&&colour| colour != Colour::Other)
            .count() as u32;
        if colours.len() <= CONTEXT {
            return Self {
                list: Vec::new(),
                hits: Vec::new(),
                context_time: 0.0,
                hit_count,
            };
        }

        let colours = &colours[CONTEXT..];
        let (mut centres, mut rims, mut hits) = (Vec::new(), Vec::new(), Vec::new());
        let mut list: Vec<Note> = Vec::with_capacity(colours.len());
        for (index, (&colour, object)) in colours.iter().zip(&map.objects[CONTEXT..]).enumerate() {
            let same_colour = match colour {
                Colour::Centre => Some(&mut centres),
                Colour::Rim => Some(&mut rims),
                Colour::Other => None,
            };
            let mut note = Note {
                time: object.time,
                is_hit: same_colour.is_some(),
                index_in_streak: 0,
                previous_change: None,
                next_change: None,
                same_colour_2_back: None,
                same_colour_8_back: None,
                colour_change: 0.0,
            };
            if let Some(same_colour) = same_colour {
                let back = |count: usize| Some(same_colour[same_colour.len().checked_sub(count)?]);
                note.same_colour_2_back = back(2);
                note.same_colour_8_back = back(8);
                same_colour.push(index);
                hits.push(index);
            }
            list.push(note);
        }

        let mut notes = Self {
            list,
            hits,
            context_time: map.objects[CONTEXT - 1].time,
            hit_count,
        };
        notes.find_streaks(colours);
        notes
    }

    fn find_streaks(&mut self, colours: &[Colour]) {
        let mut streaks: Vec<Streak> = Vec::new();
        let mut last_hit = None;
        for (index, &colour) in colours.iter().enumerate() {
            let continues = colour != Colour::Other && last_hit == Some(colour);
            match streaks.last_mut() {
                Some(streak) if continues => streak.notes.end = index + 1,
                _ => streaks.push(Streak {
                    notes: index..index + 1,
                    colour,
                }),
            }
            if colour != Colour::Other {
                last_hit = Some(colour);
            }
        }

        let mut hits_before = 0_usize;
        for streak in &streaks {
            let hits_after = self.hits.partition_point(|&hit| hit < streak.notes.end);
            let starts_with_hit = colours[streak.notes.start] != Colour::Other;
            let previous_change = hits_before
                .checked_sub(1)
                .filter(|_| starts_with_hit)
                .map(|hit| self.hits[hit]);
            let next_change = self.hits.get(hits_after).copied();
            for (index_in_streak, note) in self.list[streak.notes.clone()].iter_mut().enumerate() {
                note.index_in_streak = index_in_streak;
                note.previous_change = previous_change;
                note.next_change = next_change;
            }
            hits_before = hits_after;
        }
        for (note, difficulty) in colour_changes(&streaks) {
            self.list[note].colour_change += difficulty;
        }
    }
}

struct Streak {
    notes: Range<usize>,
    colour: Colour,
}

struct Alternation {
    streaks: Range<usize>,
    streak_len: usize,
    colour: Colour,
}

impl Alternation {
    fn repeats(&self, other: &Self) -> bool {
        self.streak_len == other.streak_len
            && self.streaks.len() == other.streaks.len()
            && self.colour == other.colour
    }
}

fn colour_changes(streaks: &[Streak]) -> Vec<(usize, f64)> {
    let mut alternations: Vec<Alternation> = Vec::new();
    for (index, streak) in streaks.iter().enumerate() {
        match alternations.last_mut() {
            Some(last) if last.streak_len == streak.notes.len() => last.streaks.end = index + 1,
            _ => alternations.push(Alternation {
                streaks: index..index + 1,
                streak_len: streak.notes.len(),
                colour: streak.colour,
            }),
        }
    }

    let phrases = repeating_phrases(&alternations);
    let novelty = |index: usize| logistic(2.0, index as f64, E, 1.0);
    let mut changes = Vec::with_capacity(streaks.len() * 2);
    for (index, phrase) in phrases.iter().enumerate() {
        let interval = repetition_interval(&phrases, index, &alternations);
        let phrase_difficulty = 2.0 * (1.0 - novelty(interval));
        for (position, alternation) in alternations[phrase.clone()].iter().enumerate() {
            let alternation_difficulty = novelty(position) * phrase_difficulty;
            for (position, streak) in streaks[alternation.streaks.clone()].iter().enumerate() {
                let streak_difficulty = novelty(position) * alternation_difficulty * 0.5;
                changes.push((streak.notes.start, streak_difficulty));
            }
            let first_note = streaks[alternation.streaks.start].notes.start;
            changes.push((first_note, alternation_difficulty));
        }
        let first_streak = alternations[phrase.start].streaks.start;
        changes.push((streaks[first_streak].notes.start, phrase_difficulty));
    }
    changes
}

fn repeating_phrases(alternations: &[Alternation]) -> Vec<Range<usize>> {
    let mut phrases = Vec::new();
    let mut start = 0;
    while start < alternations.len() {
        let mut end = start;
        while end + 2 < alternations.len() && alternations[end].repeats(&alternations[end + 2]) {
            end += 1;
        }
        end += if end > start { 2 } else { 1 };
        phrases.push(start..end);
        start = end;
    }
    phrases
}

fn repetition_interval(
    phrases: &[Range<usize>],
    index: usize,
    alternations: &[Alternation],
) -> usize {
    let phrase = &alternations[phrases[index].clone()];
    phrases[..index]
        .iter()
        .rev()
        .take(MAX_REPETITION_INTERVAL - 1)
        .position(|earlier| {
            let earlier = &alternations[earlier.clone()];
            phrase.len() == earlier.len()
                && phrase
                    .iter()
                    .zip(earlier)
                    .take(2)
                    .all(|(a, b)| a.streak_len == b.streak_len)
        })
        .map_or(MAX_REPETITION_INTERVAL + 1, |distance| distance + 1)
}
