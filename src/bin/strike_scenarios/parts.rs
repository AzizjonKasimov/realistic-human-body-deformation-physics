//! A long set's runs shared out among several computers: each plays every
//! Nth of them (`--part K/N`) and writes what they did, a run to a line
//! (`rp::words`), and any one of them reads the parts (`--join FOLDER`, one
//! each) and reports them as if it had played every run itself, writing the
//! same files to the last byte but for how long it took. Every Nth, so that
//! each part takes about as long: runs that lie together, such as one
//! scenario's, last alike.

use super::*;
use rp::words::{from_line, to_line, Words};

/// The file a part's runs are written to.
pub(crate) const PART_FILE: &str = "part.txt";

/// How the runs of a set are shared out.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Share {
    /// All played here.
    All,
    /// The Kth of N parts played here, K counted from 1.
    Part(usize, usize),
    /// Played before, in parts, one in each of these folders.
    Join(Vec<PathBuf>),
}

impl Share {
    /// This, with `--part K/N` given.
    pub(crate) fn and_part(self, part: usize, parts: usize) -> Result<Share, String> {
        match self {
            Share::All => Ok(Share::Part(part, parts)),
            _ => Err("give one --part, and no --join with it".to_string()),
        }
    }

    /// This, with `--join FOLDER` given.
    pub(crate) fn and_join(self, folder: PathBuf) -> Result<Share, String> {
        match self {
            Share::All => Ok(Share::Join(vec![folder])),
            Share::Join(mut folders) => {
                folders.push(folder);
                Ok(Share::Join(folders))
            }
            Share::Part(..) => {
                Err("--join reads parts played before; leave out --part".to_string())
            }
        }
    }

    /// What `play` makes of each of `jobs`, in their order: played now on
    /// all cores, or read from the parts. Nothing when only a part is played
    /// here, which is written to [`PART_FILE`] in `output_dir` instead.
    /// `set` says in words what is played: parts of another set, or played
    /// with other settings, are refused.
    pub(crate) fn results<J: Sync, R: Send + Words>(
        &self,
        set: &str,
        jobs: &[J],
        output_dir: &Path,
        play: impl Fn(&J) -> R + Sync,
    ) -> Option<Vec<R>> {
        let set = format!(
            "{set}; settings: {}; trying: {}",
            rp::scenarios::settings_used().join(" "),
            env::var("RP_TRY").unwrap_or_default()
        );
        match self {
            Share::All => Some(on_all_cores(jobs, play)),
            Share::Part(part, parts) => {
                let started = Instant::now();
                let mine = part_of(jobs.len(), *part, *parts);
                let results = on_all_cores(&mine, |&index| play(&jobs[index]));
                let path = output_dir.join(PART_FILE);
                let text = part_text(&head::<R>(&set, jobs.len()), &mine, &results);
                fs::write(&path, text).expect("write the part");
                println!(
                    "part {part} of {parts} of {set}: {} of {} runs in {:.0} s, wrote {}",
                    mine.len(),
                    jobs.len(),
                    started.elapsed().as_secs_f64(),
                    path.display()
                );
                None
            }
            Share::Join(folders) => match joined(&set, jobs.len(), folders) {
                Ok(results) => Some(results),
                Err(message) => {
                    eprintln!("{message}");
                    process::exit(2);
                }
            },
        }
    }
}

/// Which of `count` runs part `part` of `parts` plays.
fn part_of(count: usize, part: usize, parts: usize) -> Vec<usize> {
    (part - 1..count).step_by(parts).collect()
}

/// A part's first line: how many runs its set has, what is kept of each (a
/// hash of its names, FNV-1a, so that parts another build wrote are told
/// apart), and what the set is.
fn head<R: Words>(set: &str, count: usize) -> String {
    let kept = R::shape()
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        });
    format!("of {count} runs, each kept as {kept:016x}: {set}")
}

/// A part as it is written: `head`, and each run played, its place in the
/// set first.
fn part_text<R: Words>(head: &str, mine: &[usize], results: &[R]) -> String {
    let mut text = format!("{head}\n");
    for (index, result) in mine.iter().zip(results) {
        text.push_str(&format!("{index}\t{}\n", to_line(result)));
    }
    text
}

/// The results of all `count` runs of `set`, from the parts in `folders`,
/// which must hold every run once.
fn joined<R: Words>(set: &str, count: usize, folders: &[PathBuf]) -> Result<Vec<R>, String> {
    let mut results: Vec<Option<R>> = (0..count).map(|_| None).collect();
    for folder in folders {
        let path = folder.join(PART_FILE);
        let wrong = |what: String| format!("{}: {what}", path.display());
        let text = fs::read_to_string(&path).map_err(|error| wrong(error.to_string()))?;
        let mut lines = text.lines();
        let (found, asked) = (lines.next().unwrap_or_default(), head::<R>(set, count));
        if found != asked {
            return Err(wrong(format!(
                "it holds a part `{found}`, and `{asked}` is to be joined"
            )));
        }
        for line in lines {
            let (index, result) = line
                .split_once('\t')
                .ok_or_else(|| wrong("a line with no run".to_string()))?;
            let place = index
                .parse::<usize>()
                .ok()
                .and_then(|index| results.get_mut(index))
                .ok_or_else(|| wrong(format!("no run {index} in the set")))?;
            if place.is_some() {
                return Err(wrong(format!("run {index} is in two parts")));
            }
            *place =
                Some(from_line(result).map_err(|error| wrong(format!("run {index}: {error}")))?);
        }
    }
    let missing = results.iter().filter(|result| result.is_none()).count();
    results
        .into_iter()
        .collect::<Option<Vec<R>>>()
        .ok_or(format!(
            "{missing} of {count} runs are in none of the {} parts: give a --join for each part",
            folders.len()
        ))
}

/// The scenarios in words, for a set's name: all of them, or each by name.
pub(crate) fn named(selected: &[Scenario]) -> String {
    let names: Vec<&str> = selected.iter().map(|scenario| scenario.name).collect();
    match selected {
        [one] if one.name == "custom" => one.play.to_string(),
        _ => names.join(", "),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_parts_play_every_run_once_and_as_many_each() {
        for count in [1, 7, 39, 100] {
            for parts in 1..=9 {
                let shares: Vec<Vec<usize>> = (1..=parts)
                    .map(|part| part_of(count, part, parts))
                    .collect();
                let mut all: Vec<usize> = shares.concat();
                all.sort();
                assert_eq!(all, (0..count).collect::<Vec<_>>(), "{parts} parts");
                let sizes = shares.iter().map(Vec::len);
                let (least, most) = (sizes.clone().min().unwrap(), sizes.max().unwrap());
                assert!(most - least <= 1, "{count} runs in {parts} parts");
            }
        }
    }

    /// A folder of this test's own, gone when the test is done.
    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Folder {
            let path = env::temp_dir().join(format!("rp-parts-{}-{name}", process::id()));
            fs::create_dir_all(&path).expect("a folder for the test");
            Folder(path)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Quick swings with two tools, played in three parts and joined, report
    /// what one run of them all reports, to the last byte.
    #[test]
    fn joined_parts_write_what_one_run_writes() {
        let selected: Vec<Scenario> = scenarios()
            .into_iter()
            .filter(|scenario| {
                [
                    "boxer_first_touch_on_the_chest",
                    "boxer_knife_across_the_side",
                ]
                .contains(&scenario.name)
            })
            .collect();
        assert_eq!(selected.len(), 2);
        let whole = Folder::new("whole");
        sweep(&selected, &whole.0, false, Runs::Quick, &Share::All);
        let parts: Vec<Folder> = (1..=3)
            .map(|part| {
                let folder = Folder::new(&format!("part-{part}"));
                sweep(
                    &selected,
                    &folder.0,
                    false,
                    Runs::Quick,
                    &Share::Part(part, 3),
                );
                folder
            })
            .collect();
        let folders = |parts: &[Folder]| parts.iter().map(|part| part.0.clone()).collect();
        let join = Folder::new("join");
        sweep(
            &selected,
            &join.0,
            false,
            Runs::Quick,
            &Share::Join(folders(&parts)),
        );
        let mut files: Vec<_> = fs::read_dir(&whole.0)
            .expect("the whole sweep's files")
            .map(|file| file.expect("a file").file_name())
            .collect();
        files.sort();
        assert_eq!(files.len(), 3, "{files:?}");
        for file in files {
            let of = |folder: &Folder| fs::read(folder.0.join(&file)).expect("a file");
            assert_eq!(of(&whole), of(&join), "{file:?}");
        }

        // A part left out, given twice, or of another set is refused.
        let runs = selected.len() * sweep_variants(true).len();
        let head = fs::read_to_string(parts[0].0.join(PART_FILE)).expect("a part");
        let set = head.lines().next().unwrap().split_once(": ").unwrap().1;
        let read = |folders: &[PathBuf], set: &str| joined::<SweepRun>(set, runs, folders);
        let all: Vec<PathBuf> = folders(&parts);
        assert!(read(&all, set).is_ok());
        assert!(read(&all[1..], set).unwrap_err().contains("in none of"));
        let twice = [all.clone(), all[..1].to_vec()].concat();
        assert!(read(&twice, set).unwrap_err().contains("in two parts"));
        assert!(read(&all, "another set")
            .unwrap_err()
            .contains("to be joined"));
    }
}
