//! The game's sound: what the simulation's steps sound like, and the clips
//! they play.

use realistic_physics as rp;
use rp::scenarios::{run, scenario, Gesture, Play, Scenario, SCENARIO_WIDTH};
use rp::sound::{Cue, CueKind, Foley, Heard, Mixdown, SoundBank};

/// Everything a tuned scenario sounded like, step by step.
fn hear_scenario(name: &str) -> Vec<Heard> {
    let scenario = scenario(name).unwrap_or_else(|| panic!("no scenario `{name}`"));
    hear(&scenario).0
}

/// What a scenario sounded like, step by step, and the body it left.
fn hear(scenario: &Scenario) -> (Vec<Heard>, rp::World) {
    let mut foley = Foley::new();
    let mut heard = Vec::new();
    let (world, _) = run(scenario, |_, _, world| heard.push(foley.hear(world)));
    (heard, world)
}

fn cues(heard: &[Heard], kind: CueKind) -> Vec<Cue> {
    heard
        .iter()
        .flat_map(|step| step.cues.iter().copied())
        .filter(|cue| cue.kind == kind)
        .collect()
}

fn strongest(heard: &[Heard], kind: CueKind) -> f32 {
    cues(heard, kind)
        .iter()
        .map(|cue| cue.strength)
        .fold(0.0, f32::max)
}

#[test]
fn resting_body_makes_no_sound() {
    let mut world = rp::create_lone_boxer(rp::Materials::default());
    let mut foley = Foley::new();
    let dt = world.materials().fixed_dt;
    for _ in 0..120 {
        world.step(dt, &rp::InputState::default(), 1280.0);
        let heard = foley.hear(&world);
        assert_eq!(heard, Heard::default(), "a body at rest made a sound");
    }
}

#[test]
fn blows_sound_as_hard_as_they_land() {
    let slow = strongest(
        &hear_scenario("boxer_hammer_pushed_into_the_belly"),
        CueKind::Thud,
    );
    let moderate = strongest(&hear_scenario("boxer_hammer_on_the_belly"), CueKind::Thud);
    let firm = strongest(&hear_scenario("boxer_hammer_on_the_thigh"), CueKind::Thud);
    assert!(
        slow > 0.0 && slow < 0.15,
        "a slow push should land with a faint thud, got {slow:.2}"
    );
    assert!(
        slow < moderate && moderate < firm,
        "thuds should grow with the swing: slow {slow:.2}, moderate {moderate:.2}, firm {firm:.2}"
    );
}

#[test]
fn a_full_hammer_blow_thuds_cracks_and_whooshes() {
    let heard = hear_scenario("boxer_hammer_through_the_guard");
    assert!(
        strongest(&heard, CueKind::Thud) > 0.8,
        "a full blow should thud hard"
    );
    assert!(
        !cues(&heard, CueKind::Crack).is_empty(),
        "the blow breaks bone but made no crack"
    );
    assert!(
        heard
            .iter()
            .any(|step| step.beds.rush > 0.5 && !step.beds.sharp),
        "the swing should rush through the air before it lands"
    );
}

#[test]
fn knife_slices_without_thuds() {
    let heard = hear_scenario("boxer_knife_across_the_side");
    assert!(
        cues(&heard, CueKind::Thud).is_empty(),
        "a knife cut should not thud"
    );
    assert!(
        heard.iter().any(|step| step.beds.slice > 0.5),
        "the knife cut flesh without a slicing sound"
    );
}

#[test]
fn a_knife_cut_wells_blood_without_spatter_unless_it_opens_an_artery() {
    // Down the front of the thigh, through the skin and into the muscle: the
    // cut's blood wells onto the skin and runs down it; none flies off to land.
    let slash = "knife:0.60,0.60:wait=60:0.22,0.50/20:down:0.115,0.68/20:up:0.6,0.68/10:wait=60";
    let slash = Scenario::custom(Play::Gesture(Gesture::parse(slash).unwrap()));
    let (heard, cut) = hear(&slash);
    let stats = cut.stats();
    assert!(
        stats.broken_skin > 5 && stats.vessel_lacerations == 0,
        "the slash should cut skin and no artery: this test shows nothing"
    );
    assert!(
        cues(&heard, CueKind::Spatter).is_empty(),
        "a knife cut's welling blood should not spatter: {:?}",
        cues(&heard, CueKind::Spatter)
    );
    // An artery in the belly spurts.
    let spurts = hear_scenario("boxer_knife_across_the_side");
    assert!(!cues(&spurts, CueKind::Spatter).is_empty());
}

/// How hard a fist landing at `speed` m/s should sound: from a punch that only
/// just reaches (3 m/s) to an elite straight punch (9.5).
fn punch_strength(speed: f64) -> f32 {
    ((speed - 3.0) / 6.5).clamp(0.0, 1.0) as f32
}

/// Two side-view fighters `spacing` body heights apart, played for `steps`
/// steps with `script`'s moves (step, the body moving, the move), each step
/// heard; also each step's landed punches, whether the right fighter was
/// down, and how high its lowest part was over the floor, its shins and feet
/// left out, in body heights.
fn hear_fight(
    materials: rp::Materials,
    spacing: f64,
    steps: usize,
    script: &[(usize, usize, rp::Move)],
) -> (Vec<Heard>, Vec<Vec<rp::LandedPunch>>, Vec<bool>, Vec<f64>) {
    let mut world = rp::create_side_fighters_at(materials, spacing);
    let dt = world.materials().fixed_dt;
    let mut foley = Foley::new();
    let (mut heard, mut landed, mut down) = (Vec::new(), Vec::new(), Vec::new());
    let mut low = Vec::new();
    let height = rp::world_frame().height;
    for step in 0..steps {
        let mut input = rp::InputState::default();
        for (slot, &(_, body, made)) in script.iter().filter(|(at, ..)| *at == step).enumerate() {
            input.moves[slot] = Some((body, made));
        }
        world.step(dt, &input, SCENARIO_WIDTH);
        heard.push(foley.hear(&world));
        landed.push(world.landed_punches().to_vec());
        down.push(world.fighter_fallen(1));
        let lowest = world.fighter_low_point(1).expect("a fighter");
        low.push((world.floor_y() - lowest) / height);
    }
    (heard, landed, down, low)
}

fn punch_cues(step: &Heard) -> Vec<Cue> {
    step.cues
        .iter()
        .copied()
        .filter(|cue| {
            let kinds = [CueKind::PunchHead, CueKind::PunchBody, CueKind::PunchArm];
            kinds.contains(&cue.kind)
        })
        .collect()
}

#[test]
fn a_fighters_punch_sounds_as_hard_as_it_lands_on_what_it_struck() {
    // The left fighter steps in and throws a cross and a jab at the right
    // one, which stands in its guard, and whom neither knocks out: at one who
    // lies on the floor it would throw the jab once it has walked up to him.
    let script = [
        (70, 0, rp::Move::StepIn),
        (127, 0, rp::Move::Cross),
        (190, 0, rp::Move::Jab),
    ];
    let nobody_out = rp::Materials {
        knockout_turn: f64::INFINITY,
        ..rp::Materials::default()
    };
    let (heard, landed, ..) = hear_fight(nobody_out, rp::SIDE_FIGHTER_SPACING, 280, &script);
    let mut punches = 0;
    for (step, punches_landed) in landed.iter().enumerate() {
        let mut expected: Vec<(CueKind, f32)> = punches_landed
            .iter()
            .map(|punch| {
                let kind = match punch.struck {
                    rp::Struck::Head => CueKind::PunchHead,
                    rp::Struck::Body | rp::Struck::Low | rp::Struck::Leg => CueKind::PunchBody,
                    rp::Struck::Arm => CueKind::PunchArm,
                };
                (kind, punch_strength(punch.speed))
            })
            .collect();
        let mut got: Vec<(CueKind, f32)> = punch_cues(&heard[step])
            .iter()
            .map(|cue| (cue.kind, cue.strength))
            .collect();
        expected.sort_by(|a, b| a.1.total_cmp(&b.1));
        got.sort_by(|a, b| a.1.total_cmp(&b.1));
        assert_eq!(
            got, expected,
            "step {step}: the punches landed and the punches heard differ"
        );
        punches += got.len();
    }
    assert!(punches > 0, "no punch landed: {landed:?}");
    assert!(
        heard
            .iter()
            .all(|step| step.cues.iter().all(|cue| cue.kind != CueKind::Thud)),
        "a fight has no tool, so nothing should thud as one"
    );
    let whooshes = heard
        .iter()
        .flat_map(|step| step.cues.iter())
        .filter(|cue| cue.kind == CueKind::Whoosh)
        .count();
    assert_eq!(
        whooshes, 2,
        "each of the two punches should whoosh as it sets off, once"
    );
}

#[test]
fn a_fallen_fighter_thuds_once_when_its_body_reaches_the_floor() {
    // Knocked out by a cross (the knockout limit lowered under what a cross
    // landed well gives, as the engine's own tests lower it) and shoved over
    // backward, harder and harder: either way the body takes a moment to fall,
    // and thuds as it lands, not as it goes down. It thuds again only for a
    // fall of its own: one that was getting up again, its lowest part up off
    // the floor (2026-12-23; one shove alone was judged before, and any change
    // to the body made it a fall the fighter rose from or not). They stand nearer
    // each other than a fight begins, with room behind the one shoved: from there
    // the world's side caught him on his feet (2026-12-26).
    let knockout = rp::Materials {
        knockout_turn: 10.0,
        ..rp::Materials::default()
    };
    let mut plays = vec![(
        "knocked out".to_string(),
        knockout,
        0.54,
        [(70, 0, rp::Move::Cross)],
    )];
    for newton_seconds in [220, 240, 260, 280] {
        plays.push((
            format!("shoved over with {newton_seconds} N s"),
            rp::Materials::default(),
            0.4,
            [(70, 1, rp::Move::Shoved(newton_seconds))],
        ));
    }
    for (how, materials, spacing, script) in plays {
        let (heard, _, down, low) = hear_fight(materials, spacing, 200, &script);
        let falls: Vec<usize> = (0..heard.len())
            .filter(|&step| heard[step].cues.iter().any(|cue| cue.kind == CueKind::Fall))
            .collect();
        let went_down = down.iter().position(|&down| down);
        assert!(went_down.is_some(), "{how}: the fighter never went down");
        assert!(!falls.is_empty(), "{how}: no fall was heard");
        for pair in falls.windows(2) {
            let rose = low[pair[0]..pair[1]].iter().copied().fold(0.0, f64::max);
            assert!(
                rose > 0.2,
                "{how}: one fall heard twice, on steps {pair:?}, its lowest part {rose:.2} body heights up at the most between"
            );
        }
        assert!(
            falls[0] > 70 + 9,
            "{how}: the body thudded on step {}, as it went down rather than as it landed",
            falls[0]
        );
    }
}

#[test]
fn fighters_moving_without_falling_make_no_fall_sound() {
    // Steps in and out, by both.
    let script = [
        (70, 0, rp::Move::StepIn),
        (110, 1, rp::Move::StepOut),
        (150, 1, rp::Move::StepIn),
        (190, 0, rp::Move::StepOut),
        (250, 0, rp::Move::StepOut),
    ];
    let (heard, _, down, _) = hear_fight(
        rp::Materials::default(),
        rp::SIDE_FIGHTER_SPACING,
        330,
        &script,
    );
    assert!(!down.iter().any(|&down| down), "a fighter fell");
    let sounds: Vec<(usize, CueKind)> = heard
        .iter()
        .enumerate()
        .flat_map(|(step, heard)| heard.cues.iter().map(move |cue| (step, cue.kind)))
        .collect();
    assert!(
        sounds.is_empty(),
        "moves with no punch and no fall sounded: {sounds:?}"
    );
}

#[test]
fn the_sandboxs_bare_fist_lands_as_a_punch() {
    for (name, kind) in [
        ("boxer_fist_on_the_head", CueKind::PunchHead),
        ("boxer_fist_on_the_body", CueKind::PunchBody),
    ] {
        let heard = hear_scenario(name);
        assert!(
            cues(&heard, CueKind::Thud).is_empty(),
            "{name}: a bare fist thudded as a hammer"
        );
        let strongest = strongest(&heard, kind);
        // The scenarios' punch lands at about 8 m/s.
        assert!(
            strongest > 0.5 && strongest < 0.95,
            "{name}: should land as a hard {} punch, got {strongest:.2}",
            kind.name()
        );
    }
}

#[test]
fn a_new_body_is_heard_silently() {
    // A reset swaps a hurt body for a fresh one; its counts start again.
    let scenario = scenario("boxer_hammer_through_the_guard").expect("scenario");
    let (hurt, _) = run(&scenario, |_, _, _| {});
    assert!(hurt.stats().fractured_bones > 0);
    let mut foley = Foley::new();
    foley.hear(&hurt);
    let mut fresh = rp::create_lone_boxer(rp::Materials::default());
    let dt = fresh.materials().fixed_dt;
    fresh.step(dt, &rp::InputState::default(), 1280.0);
    assert_eq!(foley.hear(&fresh), Heard::default());
}

#[test]
fn sound_bank_clips_are_clean_and_loop_seamlessly() {
    let bank = SoundBank::render();
    for clip in &bank.clips {
        let peak = clip.samples.iter().fold(0.0f32, |top, s| top.max(s.abs()));
        assert!(
            clip.samples.iter().all(|s| s.is_finite()) && (0.99..=1.0001).contains(&peak),
            "{} should be finite and peak at 1, got {peak}",
            clip.name
        );
        let last = *clip.samples.last().expect("empty clip");
        if clip.looped {
            // Wrapping round is no bigger a step than the clip takes anyway.
            let largest_step = clip
                .samples
                .windows(2)
                .map(|pair| (pair[1] - pair[0]).abs())
                .fold(0.0f32, f32::max);
            let seam = (clip.samples[0] - last).abs();
            assert!(
                seam <= largest_step,
                "{} jumps {seam} where it loops",
                clip.name
            );
        } else {
            assert!(last.abs() < 1.0e-3, "{} ends in a click", clip.name);
        }
    }
}

#[test]
fn mixdown_lands_each_sound_on_its_step_without_clipping() {
    let bank = SoundBank::render();
    let mut mix = Mixdown::new(&bank, 1.0 / 60.0);
    let mut heard = vec![Heard::default(); 30];
    // A full blow that breaks bone and tears flesh at once, on step 10.
    heard[10].cues = vec![
        Cue {
            kind: CueKind::Thud,
            strength: 1.0,
        },
        Cue {
            kind: CueKind::Crack,
            strength: 1.0,
        },
        Cue {
            kind: CueKind::Tear,
            strength: 1.0,
        },
    ];
    for step in &heard {
        mix.step(step);
    }
    let samples = mix.finish();
    let start = (10.0 / 60.0 * rp::sound::SAMPLE_RATE as f64).round() as usize;
    assert!(
        samples[..start].iter().all(|&s| s == 0.0),
        "sound before the blow"
    );
    let peak = samples.iter().fold(0.0f32, |top, s| top.max(s.abs()));
    assert!(
        peak > 0.5 && peak < 1.0,
        "the blow should be loud but not clip, got {peak}"
    );
}

#[test]
fn soft_clip_leaves_quiet_samples_alone_and_bends_loud_ones_under_full_scale() {
    for sample in [-0.8f32, -0.3, 0.0, 0.5, 0.8] {
        assert_eq!(rp::sound::soft_clip(sample), sample);
    }
    let mut last = 0.8;
    for step in 1..200 {
        let sample = 0.8 + step as f32 * 0.02;
        let bent = rp::sound::soft_clip(sample);
        assert!(bent >= last && bent <= 1.0, "soft clip of {sample}: {bent}");
        if sample <= 1.2 {
            assert!(
                bent < 0.995,
                "soft clip of {sample} should stay under full scale"
            );
        }
        assert_eq!(rp::sound::soft_clip(-sample), -bent);
        last = bent;
    }
}

#[test]
fn wav_bytes_are_16_bit_mono_pcm() {
    let wav = rp::sound::wav_bytes(&[0.0, 1.0, -1.0, 0.5]);
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(u32::from_le_bytes(wav[4..8].try_into().unwrap()), 36 + 8);
    assert_eq!(&wav[8..16], b"WAVEfmt ");
    assert_eq!(u16::from_le_bytes([wav[20], wav[21]]), 1, "PCM");
    assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 1, "mono");
    assert_eq!(
        u32::from_le_bytes(wav[24..28].try_into().unwrap()),
        rp::sound::SAMPLE_RATE
    );
    assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 16, "bits");
    assert_eq!(&wav[36..40], b"data");
    assert_eq!(wav.len(), 44 + 8);
    assert_eq!(i16::from_le_bytes([wav[46], wav[47]]), i16::MAX);
    assert_eq!(i16::from_le_bytes([wav[48], wav[49]]), -i16::MAX);
}
