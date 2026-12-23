//! What the app's capture mode saves (`--capture`), checked on its pictures.
#![cfg(windows)]

use std::path::{Path, PathBuf};
use std::process::Command;

use macroquad::texture::Image;

const APP: &str = env!("CARGO_BIN_EXE_realistic_physics");

/// Films steps 10 to 12 of a side-view fighter stepping in, with the options
/// given besides, and gives back the world's digest and the pictures' names.
fn film(folder: &Path, more: &[&str]) -> (String, Vec<String>) {
    std::fs::create_dir_all(folder).expect("a folder for the pictures");
    let out = Command::new(APP)
        .arg("--capture")
        .arg(folder.join("f.png"))
        .args(["--size", "640x360", "--side", "--every", "1"])
        .args(["--from", "10", "--frames", "12"])
        .args(["--gesture", "hammer:-1.6,0.92:step=in:wait=20"])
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
    assert_eq!(names, ["f-0010.png", "f-0011.png", "f-0012.png"]);
    let numbered: Vec<String> = (28..=36).map(|n| format!("f-{n:04}.png")).collect();
    assert_eq!(names_between, numbered);
    let picture = |folder: &Path, n: usize| {
        std::fs::read(folder.join(format!("f-{n:04}.png"))).expect("a picture")
    };
    for step in 10..=12 {
        let ends = picture(&between, step * 3);
        assert!(
            ends == picture(&plain, step),
            "step {step} does not end on its own picture"
        );
        if step == 10 {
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
