//! Canvases: grids of injected current that the user paints (see
//! [`crate::serialize::Canvas`] and the Canvas window in
//! `gui::canvas_panel`). `run_models` adds their currents to the segments'
//! `ModelCurrent` along with the models' own.

use bevy::prelude::*;

use crate::serialize::{Canvas, Knob, SegmentRef};

/// The scene's canvases and what has been painted on them.
#[derive(Resource, Default)]
pub struct SceneCanvases {
    pub canvases: Vec<CanvasState>,
}

pub struct CanvasState {
    pub spec: Canvas,
    /// Cell values in -1..1, row-major.
    pub values: Vec<f32>,
    /// The frame on show, for a canvas with `frames`.
    pub frame: Option<usize>,
    /// Settings of the knobs (see [`crate::serialize::CanvasKnobs`]).
    pub gain: f32,
    pub offset: f32,
    pub tilt: f32,
}

/// A knob's starting setting, or `neutral` without the knob.
fn initial(knob: &Option<Knob>, neutral: f32) -> f32 {
    knob.as_ref().map_or(neutral, |k| k.initial.clamp(k.min, k.max))
}

/// A kept setting within the new knob's range, or `neutral` without it.
fn kept(knob: &Option<Knob>, setting: f32, neutral: f32) -> f32 {
    knob.as_ref().map_or(neutral, |k| setting.clamp(k.min, k.max))
}

impl SceneCanvases {
    /// Replace the scene's canvases, keeping the painting and knob settings
    /// of any canvas whose name and size are unchanged (so moving a slider
    /// doesn't wipe them).
    pub fn load(&mut self, specs: &[Canvas]) {
        let mut old = std::mem::take(&mut self.canvases);
        self.canvases = specs
            .iter()
            .map(|spec| {
                let cells = (spec.width * spec.height) as usize;
                let kept_state = old
                    .iter()
                    .position(|c| c.spec.name == spec.name && c.spec.width == spec.width && c.spec.height == spec.height)
                    .map(|i| old.swap_remove(i));
                let k = &spec.knobs;
                match kept_state {
                    Some(c) => CanvasState {
                        spec: spec.clone(),
                        values: c.values,
                        frame: None,
                        gain: kept(&k.gain, c.gain, 1.0),
                        offset: kept(&k.offset, c.offset, 0.0),
                        tilt: kept(&k.tilt, c.tilt, 0.0),
                    },
                    None => {
                        let mut values: Vec<f32> = spec.initial.iter().map(|x| x.clamp(-1.0, 1.0)).collect();
                        values.resize(cells, 0.0);
                        CanvasState {
                            spec: spec.clone(),
                            values,
                            frame: None,
                            gain: initial(&k.gain, 1.0),
                            offset: initial(&k.offset, 0.0),
                            tilt: initial(&k.tilt, 0.0),
                        }
                    }
                }
            })
            .collect();
    }

    /// Show each streaming canvas's frame for simulated time `t`. Returns
    /// whether any canvas changed frame.
    pub fn advance(&mut self, t: f32) -> bool {
        let mut changed = false;
        for c in &mut self.canvases {
            let n = c.spec.frames.len();
            if n == 0 || !(c.spec.frame_sec > 0.0) {
                continue;
            }
            let k = ((t / c.spec.frame_sec).max(0.0) as usize) % n;
            if c.frame != Some(k) {
                let cells = (c.spec.width * c.spec.height) as usize;
                c.values = c.spec.frames[k].iter().map(|x| x.clamp(-1.0, 1.0)).collect();
                c.values.resize(cells, 0.0);
                c.frame = Some(k);
                changed = true;
            }
        }
        changed
    }

    /// The label of the frame on show in the named canvas, if it has one.
    pub fn label(&self, name: &str) -> Option<(usize, u32)> {
        let c = self.canvases.iter().find(|c| c.spec.name == name)?;
        let k = c.frame?;
        Some((k, *c.spec.labels.get(k)?))
    }

    /// The label of frame `frame` of the named canvas.
    pub fn label_of(&self, name: &str, frame: usize) -> Option<u32> {
        self.canvases.iter().find(|c| c.spec.name == name)?.spec.labels.get(frame).copied()
    }

    /// Current per tapped segment, in µA/cm². A segment under several cells
    /// gets the sum.
    pub fn currents(&self) -> impl Iterator<Item = (SegmentRef, f32)> + '_ {
        self.canvases.iter().flat_map(|c| {
            c.spec.taps.iter().zip(&c.values).enumerate().map(|(k, (tap, v))| (*tap, c.level(k, *v) * c.spec.max_uamps_per_square_cm))
        })
    }
}

impl CanvasState {
    /// Cell `k`'s value after the knobs: `gain * value + offset + tilt * x`,
    /// with x running from 0 at the left column to 1 at the right.
    pub fn level(&self, k: usize, value: f32) -> f32 {
        let w = self.spec.width.max(1) as usize;
        let x = if w > 1 { (k % w) as f32 / (w - 1) as f32 } else { 0.0 };
        self.gain * value + self.offset + self.tilt * x
    }

    /// Raise (positive `amount`) or lower every cell within `radius` cells of
    /// (`x`, `y`), by `amount` at the center falling off to 0 at the edge.
    pub fn brush(&mut self, x: f32, y: f32, radius: f32, amount: f32) {
        let (w, h) = (self.spec.width as i32, self.spec.height as i32);
        let r = radius.max(0.5);
        let reach = r.ceil() as i32;
        let (cx, cy) = (x.floor() as i32, y.floor() as i32);
        for row in (cy - reach).max(0)..=(cy + reach).min(h - 1) {
            for col in (cx - reach).max(0)..=(cx + reach).min(w - 1) {
                let d = ((col as f32 + 0.5 - x).powi(2) + (row as f32 + 0.5 - y).powi(2)).sqrt();
                let falloff = (1.0 - d / r).max(0.0);
                if falloff > 0.0 {
                    let cell = &mut self.values[(row * w + col) as usize];
                    *cell = (*cell + amount * falloff).clamp(-1.0, 1.0);
                }
            }
        }
    }
}

/// Step streaming canvases to the current frame (before models read them).
pub fn advance_canvas_frames(timestamp: Res<crate::dimension::Timestamp>, canvases: Option<ResMut<SceneCanvases>>) {
    let Some(mut canvases) = canvases else { return };
    let t = timestamp.0;
    if canvases.canvases.iter().any(|c| !c.spec.frames.is_empty()) {
        canvases.advance(t);
    }
}
