//! What a run did, written as words on a line and read back the same to the
//! last bit, so that the runs of a long check can be played on several
//! computers and reported by one as if it had played them all
//! (`strike_scenarios --part K/N` and `--join`).

use std::fmt::Write;

/// A value that is written as words, each ended by a tab, and read back the
/// same.
pub trait Words: Sized {
    fn write(&self, line: &mut String);

    /// Takes the value's words off the front of `words`.
    fn read(words: &mut Reader) -> Result<Self, String>;

    /// What the words are of, by name and in order, so that a line another
    /// build wrote, whose runs hold other things, can be told apart.
    fn shape() -> String;
}

/// The words of a line that are still to be read.
pub struct Reader<'a>(std::str::Split<'a, char>);

impl<'a> Reader<'a> {
    pub fn word(&mut self) -> Result<&'a str, String> {
        self.0.next().ok_or("the line ends too soon".to_string())
    }
}

/// `value` as a line of words.
pub fn to_line<T: Words>(value: &T) -> String {
    let mut line = String::new();
    value.write(&mut line);
    line
}

/// The value `line` holds, which must hold nothing more.
pub fn from_line<T: Words>(line: &str) -> Result<T, String> {
    let mut words = Reader(line.split('\t'));
    let value = T::read(&mut words)?;
    // The last word's tab leaves an empty one after it.
    match (words.0.next(), words.0.next()) {
        (Some(""), None) => Ok(value),
        _ => Err("the line holds more than was asked of it".to_string()),
    }
}

/// Numbers, and true and false, as Rust's `{:?}` writes them: the fewest
/// digits that read back as the very same number.
macro_rules! words_of_numbers {
    ($($number:ty),*) => {$(
        impl Words for $number {
            fn write(&self, line: &mut String) {
                let _ = write!(line, "{self:?}\t");
            }

            fn read(words: &mut Reader) -> Result<Self, String> {
                let word = words.word()?;
                word.parse()
                    .map_err(|_| format!("`{word}` is no {}", stringify!($number)))
            }

            fn shape() -> String {
                stringify!($number).to_string()
            }
        }
    )*};
}

words_of_numbers!(bool, i32, u32, u64, usize, f64);

/// Text, with a tab, a line's end, or a backslash in it written as Rust
/// writes them.
impl Words for String {
    fn write(&self, line: &mut String) {
        for letter in self.chars() {
            match letter {
                '\\' => line.push_str("\\\\"),
                '\t' => line.push_str("\\t"),
                '\n' => line.push_str("\\n"),
                '\r' => line.push_str("\\r"),
                other => line.push(other),
            }
        }
        line.push('\t');
    }

    fn read(words: &mut Reader) -> Result<Self, String> {
        let word = words.word()?;
        let mut text = String::with_capacity(word.len());
        let mut letters = word.chars();
        while let Some(letter) = letters.next() {
            text.push(match letter {
                '\\' => match letters.next() {
                    Some('\\') => '\\',
                    Some('t') => '\t',
                    Some('n') => '\n',
                    Some('r') => '\r',
                    _ => return Err(format!("`{word}` ends a backslash wrongly")),
                },
                other => other,
            });
        }
        Ok(text)
    }

    fn shape() -> String {
        "text".to_string()
    }
}

impl<T: Words> Words for Option<T> {
    fn write(&self, line: &mut String) {
        self.is_some().write(line);
        if let Some(value) = self {
            value.write(line);
        }
    }

    fn read(words: &mut Reader) -> Result<Self, String> {
        Ok(if bool::read(words)? {
            Some(T::read(words)?)
        } else {
            None
        })
    }

    fn shape() -> String {
        format!("{} or none", T::shape())
    }
}

impl<T: Words> Words for Vec<T> {
    fn write(&self, line: &mut String) {
        self.len().write(line);
        self.iter().for_each(|value| value.write(line));
    }

    fn read(words: &mut Reader) -> Result<Self, String> {
        let count = usize::read(words)?;
        (0..count).map(|_| T::read(words)).collect()
    }

    fn shape() -> String {
        format!("a list of {}", T::shape())
    }
}

impl<T: Words, const N: usize> Words for [T; N] {
    fn write(&self, line: &mut String) {
        self.iter().for_each(|value| value.write(line));
    }

    fn read(words: &mut Reader) -> Result<Self, String> {
        let values: Vec<T> = (0..N).map(|_| T::read(words)).collect::<Result<_, _>>()?;
        values
            .try_into()
            .map_err(|_| "a list of another length".to_string())
    }

    fn shape() -> String {
        format!("{N} of {}", T::shape())
    }
}

macro_rules! words_of_tuples {
    ($(($($name:ident $place:tt),*)),*) => {$(
        impl<$($name: Words),*> Words for ($($name,)*) {
            fn write(&self, line: &mut String) {
                $(self.$place.write(line);)*
            }

            fn read(words: &mut Reader) -> Result<Self, String> {
                Ok(($($name::read(words)?,)*))
            }

            fn shape() -> String {
                format!("({})", [$($name::shape()),*].join(", "))
            }
        }
    )*};
}

words_of_tuples!((A 0, B 1), (A 0, B 1, C 2), (A 0, B 1, C 2, D 3));

/// Writes a struct as the words of its fields, in the order named here.
/// Every field must be named, or it does not compile; one that no report
/// reads is named after `without`, with what it is read back as.
#[macro_export]
macro_rules! words_of {
    ($name:ident { $($field:ident),* $(,)? } $(without { $($left:ident: $value:expr),* $(,)? })?) => {
        impl $crate::words::Words for $name {
            fn write(&self, line: &mut String) {
                let $name { $($field,)* $($($left: _,)*)? } = self;
                $($crate::words::Words::write($field, line);)*
            }

            fn read(words: &mut $crate::words::Reader) -> Result<Self, String> {
                Ok($name {
                    $($field: $crate::words::Words::read(words)?,)*
                    $($($left: $value,)*)?
                })
            }

            fn shape() -> String {
                fn of<T: $crate::words::Words>(_: fn(&$name) -> &T) -> String {
                    T::shape()
                }
                let fields = [$(format!("{}: {}", stringify!($field), of(|value| &value.$field))),*];
                format!("{} {{ {} }}", stringify!($name), fields.join(", "))
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq)]
    struct Kept {
        count: i32,
        name: String,
        places: [Vec<usize>; 2],
        measured: f64,
        scratch: Vec<f64>,
    }

    words_of!(Kept {
        count,
        name,
        places,
        measured
    } without { scratch: Vec::new() });

    #[test]
    fn what_is_written_reads_back_the_same() {
        let kept = Kept {
            count: -3,
            name: "a\ttab, a line's\nend, a \\ and nothing: ".to_string(),
            places: [vec![4, 5, usize::MAX], Vec::new()],
            measured: 0.1 + 0.2,
            scratch: vec![1.0],
        };
        let line = to_line(&(Some(kept.clone()), None::<f64>, true));
        assert!(!line.contains('\n'), "one line: {line}");
        let read: (Option<Kept>, Option<f64>, bool) = from_line(&line).expect("the same line");
        let expected = Kept {
            scratch: Vec::new(),
            ..kept
        };
        assert_eq!(read, (Some(expected), None, true));
        assert_eq!(
            <(Option<Kept>, bool)>::shape(),
            "(Kept { count: i32, name: text, places: 2 of a list of usize, measured: f64 } or none, bool)"
        );
    }

    /// Every bit of a number comes back, the smallest and the largest too.
    #[test]
    fn numbers_keep_every_bit() {
        let numbers = [
            0.0,
            -0.0,
            f64::MIN_POSITIVE / 8.0,
            f64::MAX,
            -1.0 / 3.0,
            1.0e-7,
            f64::INFINITY,
            std::f64::consts::PI * 1.0e18,
        ];
        let read: Vec<f64> = from_line(&to_line(&numbers.to_vec())).expect("numbers");
        for (read, number) in read.iter().zip(numbers) {
            assert_eq!(read.to_bits(), number.to_bits(), "{number:?}");
        }
        let read: f64 = from_line(&to_line(&f64::NAN)).expect("not a number");
        assert!(read.is_nan());
    }

    /// A played scenario and a fight come back whole, but for what they
    /// measured by and the fight's moves.
    #[test]
    fn a_run_and_a_fight_read_back_as_they_were_played() {
        let scenario = crate::scenarios::scenario("knife_fast_slash").expect("the slash");
        let (width, height) = (
            crate::scenarios::SCENARIO_WIDTH,
            crate::scenarios::SCENARIO_HEIGHT,
        );
        let (_, result) = crate::scenarios::run(&scenario, width, height, |_, _, _| {});
        assert!(result.skin_tears > 0 && result.max_tool_speed > 0.0);
        let line = to_line(&result);
        let read: crate::scenarios::ScenarioResult = from_line(&line).expect("a result");
        assert_eq!(to_line(&read), line);
        assert_eq!(read.skin_tears, result.skin_tears);
        assert_eq!(
            read.max_fist_speed.to_bits(),
            result.max_fist_speed.to_bits()
        );

        let fight = crate::play_side_fight(3, 0.5, crate::Materials::default());
        assert!(!fight.moves.is_empty());
        let read: crate::SideFight = from_line(&to_line(&fight)).expect("a fight");
        assert_eq!(
            read,
            crate::SideFight {
                moves: Vec::new(),
                ..fight
            }
        );
    }

    #[test]
    fn a_line_that_holds_too_little_or_too_much_is_refused() {
        let line = to_line(&(1, 2));
        assert!(from_line::<(i32, i32, i32)>(&line).is_err());
        assert!(from_line::<i32>(&line).is_err());
        assert!(from_line::<(i32, bool)>(&line).is_err());
    }
}
