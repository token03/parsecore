use crate::{
    beatmap::{Beatmap, Mode},
    catch, mania, osu,
    settings::Settings,
    taiko,
};

#[derive(Clone, Debug)]
pub struct Difficulty {
    pub stars: f64,
    pub max_pp: f64,
    pub max_pp_classic: f64,
    pub skills: Named<f64>,
}

pub type Named<T> = Vec<(&'static str, T)>;

pub struct Evaluation {
    pub max_combo: u32,
    pub difficulties: Vec<Difficulty>,
}

pub fn difficulties(map: &Beatmap, settings: &[Settings]) -> Result<Evaluation, String> {
    let (max_combo, difficulties) = match map.mode {
        Mode::Osu => {
            let mut calculator = osu::Calculator::new(map)?;
            let difficulties = calculator.difficulties(settings);
            let rate = |difficulty: &osu::Difficulty| {
                let mut skills =
                    Vec::with_capacity(3 + usize::from(difficulty.flashlight.is_some()));
                skills.extend([
                    ("aim", difficulty.aim),
                    ("speed", difficulty.speed),
                    ("reading", difficulty.reading),
                ]);
                if let Some(rating) = difficulty.flashlight {
                    skills.push(("flashlight", rating));
                }
                Difficulty {
                    stars: difficulty.stars,
                    max_pp: calculator.max_performance(difficulty, true),
                    max_pp_classic: calculator.max_performance(difficulty, false),
                    skills,
                }
            };
            (
                calculator.max_combo(),
                difficulties.iter().map(rate).collect(),
            )
        }
        Mode::Taiko => {
            let calculator = taiko::Calculator::new(map);
            let rate = |difficulty: &taiko::Difficulty| Difficulty {
                stars: difficulty.stars,
                max_pp: calculator.max_performance(difficulty, true),
                max_pp_classic: calculator.max_performance(difficulty, false),
                skills: vec![
                    ("rhythm", difficulty.rhythm),
                    ("reading", difficulty.reading),
                    ("color", difficulty.colour),
                    ("stamina", difficulty.stamina),
                    ("mono_stamina_factor", difficulty.mono_stamina_factor),
                ],
            };
            let difficulties = calculator.difficulties(settings);
            (
                calculator.max_combo(),
                difficulties.iter().map(rate).collect(),
            )
        }
        Mode::Catch => {
            let calculator = catch::Calculator::new(map)?;
            let rate = |difficulty: &catch::Difficulty| {
                let max_pp = calculator.max_performance(difficulty);
                Difficulty {
                    stars: difficulty.stars,
                    max_pp,
                    max_pp_classic: max_pp,
                    skills: Vec::new(),
                }
            };
            let difficulties = calculator.difficulties(settings);
            (
                calculator.max_combo(),
                difficulties.iter().map(rate).collect(),
            )
        }
        Mode::Mania => {
            let calculator = mania::Calculator::new(map);
            let rate = |difficulty: &mania::Difficulty| Difficulty {
                stars: difficulty.stars,
                max_pp: calculator.max_performance(difficulty, true),
                max_pp_classic: calculator.max_performance(difficulty, false),
                skills: Vec::new(),
            };
            let difficulties = calculator.difficulties(settings);
            (
                calculator.max_combo(),
                difficulties.iter().map(rate).collect(),
            )
        }
    };
    Ok(Evaluation {
        max_combo,
        difficulties,
    })
}

pub fn factors(map: &Beatmap, settings: Settings) -> Result<Named<f64>, String> {
    if map.mode != Mode::Osu {
        return Err("factors are only defined for osu! maps".into());
    }
    let factors = osu::Calculator::new(map)?.factors(settings);
    Ok(vec![
        ("stars", factors.stars),
        ("aim", factors.aim),
        ("speed", factors.speed),
        ("slider", factors.slider),
        ("snap", factors.snap),
        ("agility", factors.agility),
        ("flow", factors.flow),
        ("tap", factors.tap),
        ("rhythm", factors.rhythm),
    ])
}

pub fn strains(map: &Beatmap, settings: Settings) -> Result<Named<Vec<f64>>, String> {
    Ok(match map.mode {
        Mode::Osu => {
            let strains = osu::Calculator::new(map)?.strains(settings);
            let speed = strains.speed.strains();
            vec![
                ("time", strains.time),
                ("x", strains.pos.iter().map(|pos| pos.x.into()).collect()),
                ("y", strains.pos.iter().map(|pos| pos.y.into()).collect()),
                ("aim", strains.aim.total),
                ("aim_no_slider", strains.aim.without_sliders),
                ("snap", strains.aim.snap),
                ("agility", strains.aim.agility),
                ("flow", strains.aim.flow),
                ("tap", strains.speed.tap),
                ("rhythm", strains.speed.rhythm),
                ("speed", speed),
                ("reading", strains.reading),
            ]
        }
        Mode::Taiko => {
            let strains = taiko::Calculator::new(map).strains(&settings);
            vec![
                ("time", strains.time),
                ("rhythm", strains.rhythm),
                ("reading", strains.reading),
                ("color", strains.colour),
                ("stamina", strains.stamina),
                ("mono_stamina", strains.mono_stamina),
            ]
        }
        Mode::Catch => {
            let strains = catch::Calculator::new(map)?.strains(&settings);
            vec![
                ("time", strains.time),
                ("x", strains.x.into_iter().map(f64::from).collect()),
                ("movement", strains.movement),
                ("distance", strains.distance),
                ("anti_flow", strains.anti_flow),
                ("dash", strains.dash),
            ]
        }
        Mode::Mania => {
            let strains = mania::Calculator::new(map).strains(&settings);
            vec![
                ("time", strains.time),
                ("individual", strains.individual),
                ("overall", strains.overall),
                ("ln_overlap", strains.ln_overlap),
                ("jack", strains.jack),
                ("stream", strains.stream),
                ("chord", strains.chord),
                ("ln_density", strains.ln_density),
                ("hand_imbalance", strains.hand_imbalance),
            ]
        }
    })
}
