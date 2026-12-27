//! The trained movement AI as the engine runs it: a plain network, read from
//! the file `tools/motion/export_policy.py` writes (`src/trained/free.bin`,
//! the AI that moves the game's fighters, `ai_fighters.rs`).

/// A trained movement AI as the engine runs it: plain linear layers with
/// ReLU between them and tanh after the last, the network the trained
/// actor folds into, and the actor's own answers to a few inputs, to check
/// this one against (`tools/motion/export_policy.py`).
pub struct Policy {
    layers: Vec<Layer>,
    examples: Vec<(Vec<f32>, Vec<f32>)>,
}

struct Layer {
    outputs: usize,
    inputs: usize,
    /// Row by row, one row of `inputs` weights for each output.
    weights: Vec<f32>,
    biases: Vec<f32>,
}

/// Reads a policy file, little-endian, from its start.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, count: usize) -> Result<&[u8], String> {
        let end = self.at + count;
        let taken = self
            .bytes
            .get(self.at..end)
            .ok_or_else(|| format!("a policy file ended at byte {} of {end}", self.bytes.len()))?;
        self.at = end;
        Ok(taken)
    }

    fn count(&mut self) -> Result<usize, String> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize)
    }

    fn floats(&mut self, count: usize) -> Result<Vec<f32>, String> {
        Ok(self
            .take(count * 4)?
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }
}

impl Policy {
    /// The policy `tools/motion/export_policy.py` wrote.
    pub fn from_bytes(bytes: &[u8]) -> Result<Policy, String> {
        let mut reader = Reader { bytes, at: 0 };
        if reader.take(4)? != b"RPAI" {
            return Err("not a policy file (it should start with RPAI)".to_string());
        }
        let version = reader.count()?;
        if version != 1 {
            return Err(format!("a policy file of version {version}, not 1"));
        }
        let (inputs, outputs, count) = (reader.count()?, reader.count()?, reader.count()?);
        let mut layers: Vec<Layer> = Vec::with_capacity(count);
        for _ in 0..count {
            let (rows, columns) = (reader.count()?, reader.count()?);
            let wanted = layers.last().map_or(inputs, |layer| layer.outputs);
            if columns != wanted {
                return Err(format!("a layer takes {columns} inputs, not {wanted}"));
            }
            layers.push(Layer {
                outputs: rows,
                inputs: columns,
                weights: reader.floats(rows * columns)?,
                biases: reader.floats(rows)?,
            });
        }
        if layers.last().map(|layer| layer.outputs) != Some(outputs) {
            return Err(format!("the last layer does not give {outputs} outputs"));
        }
        let examples = (0..reader.count()?)
            .map(|_| Ok((reader.floats(inputs)?, reader.floats(outputs)?)))
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Policy { layers, examples })
    }

    /// How many numbers its actions hold.
    pub fn outputs(&self) -> usize {
        self.layers.last().map_or(0, |layer| layer.outputs)
    }

    /// The action for what the fighter sees (`one_ai::free_observation`), each
    /// part between -1 and 1.
    pub fn act(&self, observation: &[f32]) -> Vec<f32> {
        // An AI trained on what the fighter saw before it changed would
        // otherwise act on a shortened input without a word.
        assert_eq!(
            observation.len(),
            self.layers.first().map_or(0, |layer| layer.inputs),
            "the AI was trained on another observation: train it again"
        );
        let mut values = observation.to_vec();
        for (index, layer) in self.layers.iter().enumerate() {
            let mut next = layer.biases.clone();
            for (row, out) in next.iter_mut().enumerate() {
                let weights = &layer.weights[row * layer.inputs..(row + 1) * layer.inputs];
                *out += weights.iter().zip(&values).map(|(w, v)| w * v).sum::<f32>();
            }
            if index + 1 < self.layers.len() {
                for value in &mut next {
                    *value = value.max(0.0);
                }
            }
            values = next;
        }
        values.into_iter().map(libm::tanhf).collect()
    }

    /// Inputs and the actions the trained actor gave them.
    pub fn examples(&self) -> &[(Vec<f32>, Vec<f32>)] {
        &self.examples
    }

    /// How many numbers it sees: fewer than a fighter's AI is shown for one
    /// that learned before the last of them were added, which reads the first
    /// it learned on.
    pub fn inputs(&self) -> usize {
        self.layers.first().map_or(0, |layer| layer.inputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The engine computes the actions each built-in AI's trained actor gave,
    /// the game's fighters' and the sandbox's boxer's, to within float rounding.
    #[test]
    fn the_built_in_ais_act_as_their_actors_did() {
        for (whose, bytes) in [
            ("the fighters'", &include_bytes!("../trained/free.bin")[..]),
            ("the boxer's", &include_bytes!("../trained/sandbox.bin")[..]),
        ] {
            let policy = Policy::from_bytes(bytes).expect("a trained AI");
            assert!(
                !policy.examples().is_empty(),
                "{whose} AI keeps no examples"
            );
            for (inputs, wanted) in policy.examples() {
                let action = policy.act(inputs);
                assert_eq!(action.len(), wanted.len());
                let worst = action
                    .iter()
                    .zip(wanted)
                    .map(|(a, w)| (a - w).abs())
                    .fold(0.0f32, f32::max);
                assert!(worst < 1e-4, "{whose} AI acts {worst} off its actor");
            }
        }
    }
}
