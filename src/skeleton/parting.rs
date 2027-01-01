//! A skeleton that breaks. A bone broken in two becomes two bones, the second
//! on the first by a hinge where it broke, with a little room to slide there;
//! and a joint out of place gets the same room. Each is one more part of the
//! skeleton, solved with all the rest of it, so that nothing it is hit with
//! can fling the pieces apart. MuJoCo has no such thing: a model of its is
//! compiled once and never changes. What the new parts need besides, how easily
//! each bone and joint is moved (`give`), is worked out as MuJoCo's compiler
//! works it out (`set0`, `engine_setconst.c`).

use std::sync::Arc;

use super::{add, dot, quarter, scale, sub, turned, Fighter, Joint, Link, Model, Pulls, Vec2, Way};

/// The room a break or a joint out of place has.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Room {
    /// How far its two sides slide past each other each way, in metres.
    pub slide: f64,
    /// How far they turn against each other, in radians, from how they lay.
    pub turn: [f64; 2],
    /// What slows that, in newton seconds a metre and newton metre seconds a
    /// radian: the flesh round it, torn and pressed between the two.
    pub slide_damping: f64,
    pub turn_damping: f64,
}

/// Where each of a skeleton's bones and joints went, by its number before, as
/// others were put in between them.
#[derive(Clone, Debug, PartialEq)]
pub struct Moved {
    pub links: Vec<usize>,
    pub joints: Vec<usize>,
}

/// What a piece weighs: its mass, its middle, and its turning mass about it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weight {
    pub mass: f64,
    pub centre: Vec2,
    pub turning: f64,
}

impl Model {
    /// Makes room in the lists for a bone at `link`, if one is given, and `count`
    /// joints at `joint`: all that follow move on.
    fn make_room(&mut self, link: Option<usize>, joint: usize, count: usize) -> Moved {
        let moved = Moved {
            links: (0..self.links.len())
                .map(|old| old + usize::from(link.is_some_and(|link| old >= link)))
                .collect(),
            joints: (0..self.joints.len())
                .map(|old| old + if old >= joint { count } else { 0 })
                .collect(),
        };
        for link in &mut self.links {
            link.parent = link.parent.map(|parent| moved.links[parent]);
        }
        for joint in &mut self.joints {
            joint.link = moved.links[joint.link];
        }
        for (joint, _) in self.long_muscles.iter_mut().flat_map(|long| &mut long.over) {
            *joint = moved.joints[*joint];
        }
        for muscle in &mut self.muscles {
            if let Pulls::Joint(joint) = &mut muscle.pulls {
                *joint = moved.joints[*joint];
            }
        }
        for shape in &mut self.shapes {
            shape.link = moved.links[shape.link];
        }
        for (_, link, _) in &mut self.bones {
            *link = moved.links[*link];
        }
        moved
    }

    /// The two slides, `along` and across it, that let something part by `room`,
    /// for bone `link`.
    fn slides(&self, link: usize, along: Vec2, room: &Room) -> [Joint; 2] {
        // As firm at the end of its room as every joint is at its own.
        let stop = self.joints[0].stop;
        [along, quarter(along)].map(|way| Joint {
            name: format!("slide{link}"),
            link,
            way: Way::Slide(way),
            built: 0.0,
            range: Some([-room.slide, room.slide]),
            spring: 0.0,
            rest: 0.0,
            damping: room.slide_damping,
            armature: 0.0,
            strength: None,
            give: 0.0,
            stop,
        })
    }

    /// Breaks bone `link` at `crack`, a place in its own frame, across the way
    /// `along`: what lies beyond the crack, `far` of the bones on it with it, is a
    /// bone of its own from now on, on the first by a hinge there with `room`. The
    /// two weigh `weights`, each middle in the frame `link` has now. Gives the new
    /// bone's number, where all others went, and for each shape the new bone took
    /// a part of, which one that was, its own following those there were.
    pub fn part_link(
        &mut self,
        link: usize,
        (crack, along): (Vec2, Vec2),
        far: &[usize],
        room: &Room,
        weights: [Weight; 2],
    ) -> (usize, Moved, Vec<usize>) {
        let (new, joint) = (link + 1, self.links[link].joints.end);
        let far: Vec<bool> = (0..self.links.len())
            .map(|old| far.contains(&old))
            .collect();
        let moved = self.make_room(Some(new), joint, 3);
        for (old, far) in far.into_iter().enumerate() {
            if far {
                // Its frame's place is counted from the crack now.
                let bone = &mut self.links[old];
                bone.parent = Some(new);
                bone.at = sub(bone.at, crack);
            }
        }
        let [near, beyond] = weights;
        let first = &mut self.links[link];
        (first.mass, first.centre, first.turning) = (near.mass, near.centre, near.turning);
        self.links.insert(
            new,
            Link {
                parent: Some(link),
                at: crack,
                mass: beyond.mass,
                centre: sub(beyond.centre, crack),
                turning: beyond.turning,
                give: [0.0; 2],
                joints: 0..0,
            },
        );
        let slides = self.slides(new, along, room);
        let hinge = Joint {
            name: format!("break{new}"),
            way: Way::Turn,
            range: Some(room.turn),
            damping: room.turn_damping,
            ..slides[0].clone()
        };
        self.joints
            .splice(joint..joint, slides.into_iter().chain([hinge]));
        // What touches the floor goes with the piece it is on; what reaches over the
        // crack is parted there.
        let mut taken = Vec::new();
        for index in 0..self.shapes.len() {
            let shape = &mut self.shapes[index];
            if shape.link != link {
                continue;
            }
            let over = shape.ends.map(|end| dot(sub(end, crack), along));
            match over.map(|over| over > 0.0) {
                [false, false] => {}
                [true, true] => {
                    shape.link = new;
                    shape.ends = shape.ends.map(|end| sub(end, crack));
                }
                [first, _] => {
                    let (near, beyond) = if first { (1, 0) } else { (0, 1) };
                    let share = over[near] / (over[near] - over[beyond]);
                    let [from, to] = [shape.ends[near], shape.ends[beyond]];
                    let at = add(from, scale(sub(to, from), share));
                    let mut other = shape.clone();
                    shape.ends = [from, at];
                    other.link = new;
                    other.ends = [sub(at, crack), sub(to, crack)];
                    other.name = format!("{}_beyond", other.name);
                    self.shapes.push(other);
                    taken.push(index);
                }
            }
        }
        self.link_up();
        self.measure_give();
        (new, moved, taken)
    }

    /// Lets the joint bone `link` turns on part by `room`, whose ways lie `along`
    /// and across that in its parent's frame: it slides there from now on besides
    /// turning, and turns on past its range by `room`'s. Slides it had, which its
    /// muscles or springs held, lie loose from now on about where they are, `now` the
    /// place of every joint. A joint loosened before gets so much more. Gives where all
    /// others went.
    pub fn loosen_link(&mut self, link: usize, along: Vec2, room: &Room, now: &[f64]) -> Moved {
        let joints = self.links[link].joints.clone();
        let hinge = joints.end - 1;
        if let Some(range) = &mut self.joints[hinge].range {
            *range = [range[0] + room.turn[0], range[1] + room.turn[1]];
        }
        self.joints[hinge].damping += room.turn_damping;
        // Only what it lacks is added: two slides for one way would leave nothing to
        // say which of them moves.
        let [mut one, mut other] = self.slides(link, along, room);
        let mut has = Vec::new();
        for joint in joints.start..hinge {
            let slide = &mut self.joints[joint];
            let Way::Slide(way) = slide.way else {
                continue;
            };
            has.push(way);
            let [low, high] = match slide.range {
                Some(range) if slide.name == one.name => range,
                _ => [now[joint]; 2],
            };
            slide.name.clone_from(&one.name);
            slide.range = Some([low - room.slide, high + room.slide]);
            slide.spring = 0.0;
            slide.damping = room.slide_damping;
        }
        let slides = match has.as_slice() {
            [] => vec![one, other],
            [way] => {
                (one.way, other.way) = (Way::Slide(*way), Way::Slide(quarter(*way)));
                vec![other]
            }
            _ => Vec::new(),
        };
        let moved = self.make_room(None, hinge, slides.len());
        self.joints.splice(hinge..hinge, slides);
        self.link_up();
        self.measure_give();
        moved
    }

    /// Works out how easily each bone and each joint is moved as built
    /// (`Link::give`, `Joint::give`): a push of one newton on a bone's middle, or
    /// of one newton metre on it, moves it so fast, all that hangs on it moving
    /// with it, a third of what the three ways come to, two of which a flat body
    /// has (`set0`: `body_invweight0`, `dof_invweight0`).
    pub(super) fn measure_give(&mut self) {
        let mut built = Fighter::new(Arc::new(self.clone()), 0.0, 1.0);
        built.weigh();
        built.split_mass();
        let count = self.joints.len();
        // What pushing the joints by `push` moves of the same ways.
        let moves_by = |push: &dyn Fn(usize) -> f64, by: &[usize]| {
            let mut gain = vec![0.0; count];
            for &j in by {
                gain[j] = push(j);
            }
            built.solve_mass(&mut gain);
            by.iter().map(|&j| push(j) * gain[j]).sum::<f64>()
        };
        for index in 0..self.links.len() {
            let lie = built.lies[index];
            let middle = add(lie.place, turned(lie.facing, self.links[index].centre));
            let by = &self.moved_by[index];
            let ways = [0, 1].map(|way| moves_by(&|j| built.speed_of(j, middle)[way], by));
            let turns = moves_by(&|j| built.moves[j].turn, by);
            self.links[index].give = [(ways[0] + ways[1]) / 3.0, turns / 3.0];
        }
        for j in 0..count {
            self.joints[j].give = moves_by(&|_| 1.0, &[j]);
        }
    }
}

impl Fighter {
    /// Goes on as `model`, what this fighter was made of with parts put in between,
    /// after which its own went where `moved` says: they stand and move as they did,
    /// and the new ones lie as built, at rest on what they are on. `taken` are the
    /// shapes the model's last ones are parts of.
    pub fn go_on_as(&mut self, model: Model, moved: &Moved, taken: &[usize]) {
        let mut next = Fighter::new(Arc::new(model), self.stand, self.facing);
        for (old, &now) in moved.joints.iter().enumerate() {
            next.at[now] = self.at[old];
            next.speed[now] = self.speed[old];
            next.began[now] = self.began[old];
            next.pushed[now] = self.pushed[old];
            next.gained[now] = self.gained[old];
            next.muscles[now] = self.muscles[old];
            next.strength[now] = self.strength[old];
            next.answers[now] = self.answers[old];
            next.answered[now] = self.answered[old];
        }
        next.switched.clone_from(&self.switched);
        next.told.clone_from(&self.told);
        next.pulls.clone_from(&self.pulls);
        next.asked.clone_from(&self.asked);
        next.gains.clone_from(&self.gains);
        next.long_strength.clone_from(&self.long_strength);
        next.bits.clone_from(&self.bits);
        next.bits
            .extend(taken.iter().map(|&shape| self.bits[shape]));
        *self = next;
        self.settle_places();
        // The step it was parted in took it no further.
        self.next_at.copy_from_slice(&self.at);
        self.next_speed.copy_from_slice(&self.speed);
        self.lay_ahead();
    }
}
