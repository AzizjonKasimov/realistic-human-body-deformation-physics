# Project Vision

This file preserves the original product description so the project intent stays visible as implementation details evolve.

## Original Description

I want to build a 2D physics sandbox that simulates realistic damage to a human body. It runs in a single window. On screen there's a humanoid figure made of three layers: outer skin, middle muscle, and inner bone. The user controls a fist or simple weapon with their mouse and uses it to strike the figure.

When the user hits the body, the physics responds realistically. Skin stretches and, with enough force, tears open along the strike - the cut should propagate naturally based on where stress concentrates, not appear as a pre-made decal. Muscle underneath deforms like soft tissue and becomes visible through the torn skin. Bones are rigid until impact force exceeds their strength, at which point they fracture and the broken pieces move independently. Blood flows from wounds as a particle-based fluid, pools on the ground, and stains surfaces.

The whole thing runs at 60 frames per second. There's no game around it - no menus beyond start and quit, no opponent, no goals, no scoring. It's a toy. The user pokes at the body, watches what happens, and that's the entire experience. Think of it like a digital version of a stress ball, except the stress ball is a person and the physics underneath it is real simulation rather than scripted animation.

The end product is a free standalone download that someone can install, play with for two minutes, and walk away thinking they've seen physics they've never seen in a game before.

## Agreed Direction

- The ultimate goal is a simple fighting game built on this engine, which replaces the original description's "no game around it" and "no opponent". Until the game exists, the sandbox stays the product, and the engine grows toward the game one step at a time, each step still playable in the sandbox.
- The game's own code (its controls, fight rules, opponent, and menus) lives in a second public repository under a stricter license, readable but not to be changed, shared, or sold, and uses this engine as a library. One website shows both: the sandbox, and the game on its Fight page.
- Build on the best existing work instead of reinventing it. Where open-source projects or published research already solve a problem better, study how they do it and rebuild those techniques in the project's own engine. Use a library directly only where it does a whole job well, and without lock-in: the body, the injury model, and the tests stay the project's own, and any library we use must be one we can fork and change at its core.
- Use the Rust implementation as the main path, with `macroquad` for the cross-platform desktop renderer.
- Target Windows first while keeping the renderer and simulation portable enough for macOS.
- Also ship a browser version so anyone can try the sandbox from a link: the same Rust app compiles to WebAssembly, runs entirely on the visitor's device, and is published on GitHub Pages behind a click-to-start content warning.
- Start one system at a time, beginning with soft-body skin tearing.
- Prioritize real simulation behavior over scripted decals or canned animations.
- Sound follows the simulation too: what the physics does at each step (how fast a blow lands, a bone breaking, flesh tearing, blood landing, a blade cutting) is synthesized into sound, not picked from canned recordings, and the player can mute it.
- Aim as close as practical to how real bodies are injured: what a blow, a cut, or a break does to a person, checked against published injury research.
- Show injuries as they really are. Blood, exposed tissue, torn skin and muscle, broken bones, bruises, and deformation appear whenever the simulation produces them, and they are not toned down. Nor are they exaggerated: the goal is realistic injury, not gore for its own sake, so nothing is drawn bigger, bloodier, or sooner than the injury would really look.
- Draw what the simulation says happened, no more and no larger. Blood shows as much as the wounds have lost, at the size that blood would really be; a fresh blow leaves a red mark and its bruise darkens over the next quarter hour; broken bone stays in the limb. Checks compare what is drawn with the simulation, as the injuries themselves are checked against research.
- Keep the figure itself presentable: a boxer in shorts, hand wraps, and boots, with a face (since v0.33) and below it the plain, smooth body of a mannequin, without anatomical surface detail. The realism lives in the layered tissue and the damage, not in the body's outline.
- The fighting game's fighters are two such men seen from the side, one with short dark hair, one with a shaved head and a beard, facing each other, so that they can step toward each other, turn into a punch, fall, and get up: a front-facing figure can only punch out to its side. An AI moves them by their own muscles alone, so a blow in the middle of a move still does what the simulation says. One of them stands alone in the sandbox (since v0.30), in place of a front-facing figure that was held up at its hips and could not fall.
