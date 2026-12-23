//! What the app's capture mode saves (`--capture`), checked on its pictures.
#![cfg(windows)]

use std::path::{Path, PathBuf};
use std::process::Command;

use macroquad::texture::Image;

const APP: &str = env!("CARGO_BIN_EXE_realistic_physics");

/// The first and the last step filmed: a jab on its way out. Its key goes down
/// on step 60, once the AI has the fighter (`SETTLE_STEPS`), so its arm is the
/// fastest thing a film has to follow.
const FILMED: (usize, usize) = (64, 66);

/// Films a side-view fighter's jab over the `FILMED` steps, with the options
/// given besides, and gives back the world's digest and the pictures' names.
fn film(folder: &Path, more: &[&str]) -> (String, Vec<String>) {
    std::fs::create_dir_all(folder).expect("a folder for the pictures");
    let out = Command::new(APP)
        .arg("--capture")
        .arg(folder.join("f.png"))
        .args(["--size", "640x360", "--side", "--every", "1"])
        .args(["--from", &FILMED.0.to_string()])
        .args(["--frames", &FILMED.1.to_string()])
        .args(["--gesture", "hammer:-1.6,0.95:wait=60:jab:wait=20"])
        .args(["--no-ui", "--no-label", "--no-tool"])
        .args(more)
        .output()
        .expect("the app starts");
    assert!(out.status.success(), "the capture failed: {}", out.status);
    let told = String::from_utf8_lossy(&out.stdout);
    let digest = told
        .lines()
        .find(|line| line.starts_with("world digest"))
        .expect("the capture prints the world's digest");
    let mut names: Vec<String> = std::fs::read_dir(folder)
        .expect("the folder")
        .map(|file| file.expect("a file").file_name().into_string().unwrap())
        .collect();
    names.sort();
    (digest.to_string(), names)
}

/// How far two pictures are apart: the difference of their colours, summed.
fn apart(a: &[u8], b: &[u8]) -> u64 {
    let colours = |png: &[u8]| {
        Image::from_file_with_format(png, None)
            .expect("a picture")
            .bytes
    };
    colours(a)
        .iter()
        .zip(&colours(b))
        .map(|(a, b)| u64::from(a.abs_diff(*b)))
        .sum()
}

fn scratch(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("rp-capture-test-{}-{name}", std::process::id()))
}

/// `--between N` saves N pictures of each step: the last is the picture the
/// step has without it, those before it lead there from the step before, each
/// a little nearer (they once began from where the whole play had begun, so an
/// arm sprang back between any two steps), and the world plays on as if none
/// had been saved.
#[test]
fn pictures_between_steps_lead_to_the_steps_own_and_change_nothing() {
    let (plain, between) = (scratch("plain"), scratch("between"));
    let (digest, names) = film(&plain, &[]);
    let (digest_between, names_between) = film(&between, &["--between", "3"]);
    assert_eq!(digest, digest_between, "saving pictures changed the play");
    let (first, last) = FILMED;
    let numbered = |pictures: std::ops::RangeInclusive<usize>| -> Vec<String> {
        pictures.map(|n| format!("f-{n:04}.png")).collect()
    };
    assert_eq!(names, numbered(first..=last));
    assert_eq!(names_between, numbered(first * 3 - 2..=last * 3));
    let picture = |folder: &Path, n: usize| {
        std::fs::read(folder.join(format!("f-{n:04}.png"))).expect("a picture")
    };
    for step in first..=last {
        let ends = picture(&between, step * 3);
        assert!(
            ends == picture(&plain, step),
            "step {step} does not end on its own picture"
        );
        if step == first {
            continue; // the step before it has no picture
        }
        let begins = picture(&plain, step - 1);
        let whole = apart(&begins, &ends);
        let mut left = whole;
        for n in step * 3 - 2..step * 3 {
            let on_the_way = picture(&between, n);
            let (gone, still) = (apart(&begins, &on_the_way), apart(&on_the_way, &ends));
            assert!(
                0 < still && still < left && gone < whole,
                "picture {n} is not on the way from step {} to {step}: {gone} from the one, \
                 {still} from the other, which are {whole} apart",
                step - 1
            );
            left = still;
        }
    }
    for folder in [plain, between] {
        let _ = std::fs::remove_dir_all(folder);
    }
}
