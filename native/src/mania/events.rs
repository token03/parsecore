use super::{Calculator, INDIVIDUAL_DECAY, OVERALL_DECAY};
use crate::math::strain_decay;

const MIN_INTERVAL: f64 = 20.0;

#[derive(Default)]
pub struct Strains {
    pub time: Vec<f64>,
    pub individual: Vec<f64>,
    pub overall: Vec<f64>,
    pub ln_overlap: Vec<f64>,
    pub jack: Vec<f64>,
    pub stream: Vec<f64>,
    pub chord: Vec<f64>,
    pub ln_density: Vec<f64>,
    pub hand_imbalance: Vec<f64>,
}

#[derive(Clone, Default)]
struct Event {
    time: f64,
    columns: u32,
    notes: u32,
    left: u32,
    right: u32,
    holds: u32,
    releases: u32,
    individual: f64,
    overall: f64,
    ln_overlap: f64,
    jack: f64,
}

impl Strains {
    pub(super) fn new(calculator: &Calculator, clock_rate: f64) -> Self {
        let events = events(calculator, clock_rate);
        let columns = calculator.columns as f64;
        let mut strains = Self::default();
        let Some(first) = events.first() else {
            return strains;
        };

        let (mut individual, mut overall, mut ln_overlap, mut jack) = (0.0, 0.0, 0.0, 0.0);
        let (mut stream, mut chord, mut ln_density, mut hand_imbalance) = (0.0, 0.0, 0.0, 0.0);
        let mut held = 0;
        let mut previous_time = first.time;
        let mut previous_notes: Option<(f64, u32)> = None;
        for event in &events {
            let elapsed = (event.time - previous_time) / clock_rate;
            previous_time = event.time;
            let decay = strain_decay(OVERALL_DECAY, elapsed);
            stream *= decay;
            if event.notes > 0 {
                individual = event.individual;
                overall = event.overall;
                ln_overlap = event.ln_overlap;
                jack = event.jack;
                if let Some((time, columns)) = previous_notes {
                    let interval = (event.time - time) / clock_rate;
                    if interval > 1.0 && event.columns & !columns != 0 {
                        stream += 1000.0 / interval.max(MIN_INTERVAL);
                    }
                }
                previous_notes = Some((event.time, event.columns));
            } else {
                let individual_decay = strain_decay(INDIVIDUAL_DECAY, elapsed);
                individual *= individual_decay;
                jack *= individual_decay;
                overall *= decay;
                ln_overlap *= decay;
            }

            held = held + event.holds - event.releases;
            let hold_load = f64::from(held) + 1.5 * f64::from(event.releases);
            chord = chord * decay + f64::from(event.notes) / columns;
            ln_density = ln_density * decay + hold_load / columns;
            hand_imbalance *= decay;
            if event.notes > 0 {
                hand_imbalance +=
                    f64::from(event.left.abs_diff(event.right)) / f64::from(event.notes);
            }

            strains.time.push(event.time);
            strains.individual.push(individual);
            strains.overall.push(overall);
            strains.ln_overlap.push(ln_overlap);
            strains.jack.push(jack);
            strains.stream.push(stream);
            strains.chord.push(chord);
            strains.ln_density.push(ln_density);
            strains.hand_imbalance.push(hand_imbalance);
        }
        strains
    }
}

fn events(calculator: &Calculator, clock_rate: f64) -> Vec<Event> {
    let Calculator { notes, columns, .. } = calculator;
    let releases = notes.iter().filter(|note| note.end > note.start);
    let mut times: Vec<f64> = notes
        .iter()
        .map(|note| note.start)
        .chain(releases.map(|note| note.end))
        .collect();
    times.sort_unstable_by(f64::total_cmp);
    times.dedup();
    let event_at = |time: f64| times.partition_point(|&earlier| earlier < time);
    let mut events: Vec<Event> = times
        .iter()
        .map(|&time| Event {
            time,
            ..Event::default()
        })
        .collect();

    let hand = columns / 2;
    for note in notes {
        let event = &mut events[event_at(note.start)];
        event.notes += 1;
        event.columns |= 1 << note.column;
        event.left += u32::from(note.column < hand);
        event.right += u32::from(note.column >= columns - hand);
        if note.end > note.start {
            event.holds += 1;
            events[event_at(note.end)].releases += 1;
        }
    }

    let mut jacks = vec![0.0; *columns];
    let mut ln_overlap = 0.0;
    calculator.walk(clock_rate, |step| {
        let note = &notes[step.index];
        let jack = &mut jacks[note.column];
        if let Some(interval) = step.column_delta {
            *jack = *jack * strain_decay(INDIVIDUAL_DECAY, interval)
                + 1000.0 / interval.max(MIN_INTERVAL);
        }
        let elapsed = (note.start - notes[step.index - 1].start) / clock_rate;
        ln_overlap = ln_overlap * strain_decay(OVERALL_DECAY, elapsed)
            + (step.hold_factor - 1.0) * 4.0
            + step.release_bonus;

        let event = &mut events[event_at(note.start)];
        event.individual = event.individual.max(step.individual);
        event.overall = event.overall.max(step.overall);
        event.ln_overlap = event.ln_overlap.max(ln_overlap);
        event.jack = event.jack.max(*jack);
    });
    events
}
