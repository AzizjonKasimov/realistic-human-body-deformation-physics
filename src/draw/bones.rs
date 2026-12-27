//! Bones, their breaks and attachments, and the major vessels.

use super::*;

pub(super) fn draw_major_vessels(ctx: &Scene, only: Only) {
    for vessel in ctx.world.vessels() {
        if !only.anchor(ctx.world, vessel.anchor_a) {
            continue;
        }
        if ctx.anatomy {
            let opacity = if vessel.lacerated { 0.82 } else { 0.34 };
            draw_vessel_run(ctx, vessel.a, vessel.b, vessel.radius, opacity);
            if vessel.lacerated {
                draw_soft_circle(
                    to_mq(point_along(vessel.a, vessel.b, vessel.laceration_t)),
                    (vessel.radius * 3.8 + 7.0) as f32,
                    4,
                    with_alpha(ctx.palette.blood_fresh, 0.18),
                );
            }
        } else if vessel.lacerated
            && ctx
                .world
                .open_to_air(point_along(vessel.a, vessel.b, vessel.laceration_t))
        {
            // A vessel torn under unbroken skin bleeds into the flesh unseen.
            draw_severed_vessel(ctx, vessel);
        }
    }
}

pub(super) fn draw_vessel_run(ctx: &Scene, a: rp::Vec2, b: rp::Vec2, radius: f64, opacity: f32) {
    draw_line_vec(
        a,
        b,
        (radius * 2.5 + 2.0) as f32,
        with_alpha(ctx.palette.major_vessel_shadow, opacity * 0.64),
    );
    draw_line_vec(
        a,
        b,
        (radius * 1.35 + 0.8) as f32,
        with_alpha(ctx.palette.major_vessel, opacity),
    );
}

/// With the skin on, only the cut is visible: two retracted vessel ends in a
/// pool of fresh blood, not the whole artery.
pub(super) fn draw_severed_vessel(ctx: &Scene, vessel: &rp::VesselSegment) {
    let cut = point_along(vessel.a, vessel.b, vessel.laceration_t);
    let along = normalized(sub(vessel.b, vessel.a), rp::Vec2 { x: 0.0, y: 1.0 });
    let gap = vessel.radius * 1.4 + 1.5;
    let stump = vessel.radius * 2.2 + 4.0;
    draw_soft_circle(
        to_mq(cut),
        (vessel.radius * 3.4 + 6.0) as f32,
        4,
        with_alpha(ctx.palette.blood_fresh, 0.22),
    );
    for direction in [1.0, -1.0] {
        let near = add(cut, scale(along, gap * direction));
        let far = add(cut, scale(along, (gap + stump) * direction));
        draw_vessel_run(ctx, near, far, vessel.radius * 0.8, 0.75);
        draw_circle(
            near.x as f32,
            near.y as f32,
            (vessel.radius * 0.75 + 0.6) as f32,
            ctx.palette.wound_core,
        );
    }
}

#[derive(Clone, Copy)]
pub(super) enum BonePass {
    Anatomy,
    /// Beneath the flesh in the normal view.
    Buried,
}

pub(super) fn draw_bones(ctx: &Scene, pass: BonePass, only: Only) {
    for (index, bone) in ctx.world.bones().iter().enumerate() {
        if !only.bone(bone) {
            continue;
        }
        match pass {
            BonePass::Anatomy => match ctx.world.rib_curve(index) {
                Some(curve) => draw_rib(ctx, bone, curve),
                None if draw_girdle(ctx, index, bone) => {}
                None => {
                    if bone.part == rp::BonePart::Breastbone {
                        draw_cartilages(ctx, bone.body);
                    }
                    draw_bone(ctx, bone, 1.0, true);
                }
            },
            BonePass::Buried => {
                // The spine runs down the back, behind everything a front
                // wound can open.
                if bone.kind == rp::BoneKind::Spine {
                    continue;
                }
                let broken =
                    bone.fractured || bone.splinter || bone.broken_start || bone.broken_end;
                draw_bone(ctx, bone, 1.0, broken);
            }
        }
    }
}

pub(super) fn draw_bone(ctx: &Scene, bone: &rp::BoneSegment, alpha: f32, details: bool) {
    if let Some(shape) = ctx.world.bone_shape(bone) {
        draw_shaped_bone(ctx, shape, &ctx.world.bone_outline(bone), alpha, details);
        draw_bone_marks(ctx, bone, alpha);
        return;
    }
    let width = (bone.radius * if details { 1.85 } else { 1.45 }).max(2.5) as f32;
    let shadow = with_alpha(ctx.palette.bone_shadow, alpha * 0.70);
    draw_line_vec(bone.a, bone.b, width + 4.0, shadow);
    let stroke = if bone.fractured || bone.splinter {
        ctx.palette.bone_fractured
    } else if bone.kind == rp::BoneKind::Rib {
        rib_colour()
    } else {
        ctx.palette.bone
    };
    draw_line_vec(bone.a, bone.b, width, with_alpha(stroke, alpha));
    if details {
        let center = mid(bone.a, bone.b);
        let dir = normalized(sub(bone.b, bone.a), rp::Vec2 { x: 1.0, y: 0.0 });
        let normal = rp::Vec2 {
            x: -dir.y,
            y: dir.x,
        };
        draw_line_vec(
            add(center, scale(normal, -bone.radius * 0.45)),
            add(center, scale(normal, bone.radius * 0.45)),
            1.4,
            with_alpha(rgba(255, 250, 232, 255), alpha * 0.35),
        );
    }
    if details && bone.broken_start {
        draw_fracture_cap(ctx, bone, true);
    }
    if details && bone.broken_end {
        draw_fracture_cap(ctx, bone, false);
    }
}

/// What a rib is drawn with.
fn rib_colour() -> Color {
    rgba(232, 207, 156, 255)
}

/// A rib of a fighter's whole rib cage (`rp::World::rib_curve`), in the
/// see-through view: from behind the spine round the side of the chest to
/// where its cartilage begins.
fn draw_rib(ctx: &Scene, bone: &rp::BoneSegment, [back, middle, end]: [rp::Vec2; 3]) {
    let at = |t: f64| {
        let (p, q) = (point_along(back, middle, t), point_along(middle, end, t));
        point_along(p, q, t)
    };
    let width = (bone.radius * 1.85).max(2.5) as f32;
    let shadow = with_alpha(ctx.palette.bone_shadow, 0.70);
    const STRETCHES: usize = 8;
    for (wide, colour) in [(width + 2.0, shadow), (width, rib_colour())] {
        for k in 0..STRETCHES {
            let t = |k: usize| k as f64 / STRETCHES as f64;
            draw_line_vec(at(t(k)), at(t(k + 1)), wide, colour);
        }
    }
}

/// A fighter's shoulder blade with the ridge across it, or its collarbone, as they
/// lie however far its shoulder has slid (`rp::World::shoulder_bones`), in the
/// see-through view. Whether bone `index` is one of them, and whole.
fn draw_girdle(ctx: &Scene, index: usize, bone: &rp::BoneSegment) -> bool {
    if bone.fractured || bone.splinter {
        return false;
    }
    let Some(bones) = ctx.world.shoulder_bones(index) else {
        return false;
    };
    let shadow = with_alpha(ctx.palette.bone_shadow, 0.70);
    if bone.part == rp::BonePart::Collarbone {
        let width = (bone.radius * 1.85) as f32;
        for (wide, colour) in [(width + 3.0, shadow), (width, ctx.palette.bone)] {
            for pair in bones.collarbone.windows(2) {
                draw_line_vec(pair[0], pair[1], wide, colour);
            }
            // Its bends are round.
            for &at in &bones.collarbone {
                draw_circle(at.x as f32, at.y as f32, 0.5 * wide, colour);
            }
        }
        return true;
    }
    let outline = &bones.blade;
    let count = outline.len();
    let middle = scale(
        (outline.iter()).fold(rp::Vec2::default(), |sum, &at| add(sum, at)),
        1.0 / count as f64,
    );
    let sides = || (0..count).map(|k| (outline[k], outline[(k + 1) % count]));
    for (a, b) in sides() {
        draw_line_vec(a, b, 4.0, shadow);
    }
    // A plate, thin enough in the middle for light to come through.
    for (a, b) in sides() {
        draw_triangle(to_mq(middle), to_mq(a), to_mq(b), ctx.palette.bone);
    }
    let edge = with_alpha(rgba(255, 250, 232, 255), 0.35);
    for (a, b) in sides() {
        draw_line_vec(a, b, 1.2, edge);
    }
    let [from, to] = bones.ridge;
    draw_line_vec(from, to, 4.4, with_alpha(ctx.palette.bone_shadow, 0.55));
    draw_line_vec(from, to, 2.4, ctx.palette.bone);
    true
}

/// The cartilages that join the ribs of fighter `body`'s whole cage to its
/// breastbone (`rp::World::cartilages`), in the see-through view: bluish, as
/// gristle is.
fn draw_cartilages(ctx: &Scene, body: u8) {
    for (whose, [from, to]) in ctx.world.cartilages() {
        if whose == body {
            draw_line_vec(from, to, 3.4, rgba(158, 188, 196, 255));
        }
    }
}

/// A bone with a shape of its own (`shaped_bones.rs`): filled, with a thin
/// rim of the shadow the rods are drawn with, and in the see-through view a
/// faint edge.
fn draw_shaped_bone(
    ctx: &Scene,
    shape: &rp::BoneShape,
    outline: &[rp::Vec2],
    alpha: f32,
    details: bool,
) {
    let count = outline.len();
    let shadow = with_alpha(ctx.palette.bone_shadow, alpha * 0.70);
    for k in 0..count {
        draw_line_vec(outline[k], outline[(k + 1) % count], 3.0, shadow);
    }
    let fill = with_alpha(ctx.palette.bone, alpha);
    for triangle in &shape.triangles {
        let [a, b, c] = triangle.map(|k| to_mq(outline[k as usize]));
        draw_triangle(a, b, c, fill);
    }
    if details {
        let edge = with_alpha(rgba(255, 250, 232, 255), alpha * 0.35);
        for k in 0..count {
            draw_line_vec(outline[k], outline[(k + 1) % count], 1.2, edge);
        }
    }
}

/// What a shaped bone shows besides its outline (`rp::BoneShape`): its
/// hollows, as a skull's eye socket, dark as the shadow round a bone, and
/// the lines across it, as the edge of the jaw or the joints of a fist's
/// bones, thin and fainter.
fn draw_bone_marks(ctx: &Scene, bone: &rp::BoneSegment, alpha: f32) {
    let (hollows, lines) = ctx.world.bone_marks(bone);
    let dark = with_alpha(ctx.palette.bone_shadow, alpha * 0.92);
    for hollow in &hollows {
        let count = hollow.len();
        if count < 3 {
            continue;
        }
        let middle = scale(
            hollow
                .iter()
                .fold(rp::Vec2::default(), |sum, &at| add(sum, at)),
            1.0 / count as f64,
        );
        for k in 0..count {
            draw_triangle(
                to_mq(middle),
                to_mq(hollow[k]),
                to_mq(hollow[(k + 1) % count]),
                dark,
            );
        }
    }
    let line = with_alpha(ctx.palette.bone_shadow, alpha * 0.62);
    for run in &lines {
        for pair in run.windows(2) {
            draw_line_vec(pair[0], pair[1], 1.3, line);
        }
    }
}

pub(super) fn draw_fracture_cap(ctx: &Scene, bone: &rp::BoneSegment, at_start: bool) {
    let p = if at_start { bone.a } else { bone.b };
    let dir = normalized(sub(bone.b, bone.a), rp::Vec2 { x: 1.0, y: 0.0 });
    let fallback = rp::Vec2 {
        x: -dir.y,
        y: dir.x,
    };
    let stored = if at_start {
        bone.broken_start_normal
    } else {
        bone.broken_end_normal
    };
    let normal = normalized(stored, fallback);
    let tip_dir = if at_start { scale(dir, -1.0) } else { dir };
    let cap = bone.radius * 1.28;

    draw_soft_circle(
        to_mq(p),
        (bone.radius * 1.15) as f32,
        3,
        with_alpha(ctx.palette.wound_core, 0.32),
    );
    draw_line_vec(
        add(p, scale(normal, -cap)),
        add(
            add(p, scale(normal, -cap * 0.22)),
            scale(tip_dir, bone.radius * 0.55),
        ),
        3.0,
        ctx.palette.bone_fractured,
    );
    draw_line_vec(
        add(
            add(p, scale(normal, -cap * 0.20)),
            scale(tip_dir, bone.radius * 0.48),
        ),
        add(
            add(p, scale(normal, cap * 0.24)),
            scale(tip_dir, -bone.radius * 0.15),
        ),
        3.0,
        ctx.palette.bone_fractured,
    );
    draw_line_vec(
        add(
            add(p, scale(normal, cap * 0.24)),
            scale(tip_dir, -bone.radius * 0.15),
        ),
        add(p, scale(normal, cap)),
        3.0,
        ctx.palette.bone_fractured,
    );
    draw_line_vec(
        add(p, scale(normal, -cap * 0.66)),
        add(p, scale(tip_dir, bone.radius * 0.88)),
        2.4,
        ctx.palette.blood_dark,
    );
    draw_line_vec(
        add(p, scale(normal, 0.12 * cap)),
        add(
            add(p, scale(tip_dir, bone.radius * 0.95)),
            scale(normal, cap * 0.38),
        ),
        2.2,
        ctx.palette.blood_fresh,
    );
    draw_line_vec(
        add(p, scale(normal, cap * 0.64)),
        add(p, scale(tip_dir, bone.radius * 0.55)),
        2.2,
        ctx.palette.blood_dark,
    );
}

pub(super) fn draw_bone_attachments(ctx: &Scene, only: Only) {
    let world = ctx.world;
    for attachment in world.bone_attachments() {
        if attachment.broken
            || attachment.bone >= world.bones().len()
            || attachment.point >= world.points().len()
            || !only.anchor(world, attachment.point)
        {
            continue;
        }
        let anchor = bone_point(world.bones()[attachment.bone], attachment.t);
        let point = world.points()[attachment.point].position;
        draw_line_vec(anchor, point, 1.0, ctx.palette.attachment);
    }
}
