//! Spatial-domain form of compressed-domain overlay drift compensation.

use oxideav_mpeg12video::frame_assembly::{chroma_shift, FrameBuffer, Plane};
use oxideav_mpeg12video::sequence_extension::ChromaFormat;

/// One signed component-plane difference, in row-major sample order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaPlane {
    width: usize,
    height: usize,
    samples: Vec<i16>,
}

impl DeltaPlane {
    pub fn between(source: &Plane, target: &Plane) -> Option<Self> {
        if source.width() != target.width() || source.height() != target.height() {
            return None;
        }
        Some(Self {
            width: source.width(),
            height: source.height(),
            samples: source
                .samples()
                .iter()
                .zip(target.samples())
                .map(|(&source, &target)| i16::from(target) - i16::from(source))
                .collect(),
        })
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn samples(&self) -> &[i16] {
        &self.samples
    }

    pub fn get(&self, x: usize, y: usize) -> Option<i16> {
        (x < self.width && y < self.height).then(|| self.samples[y * self.width + x])
    }

    pub fn is_zero(&self) -> bool {
        self.samples.iter().all(|&sample| sample == 0)
    }
}

/// Per-component decoded-picture difference `target - retail`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameDelta {
    pub width: usize,
    pub height: usize,
    pub chroma_format: ChromaFormat,
    pub y: DeltaPlane,
    pub cb: DeltaPlane,
    pub cr: DeltaPlane,
}

impl FrameDelta {
    pub fn between(source: &FrameBuffer, target: &FrameBuffer) -> Option<Self> {
        if source.width != target.width
            || source.height != target.height
            || source.chroma_format != target.chroma_format
        {
            return None;
        }
        Some(Self {
            width: source.width,
            height: source.height,
            chroma_format: source.chroma_format,
            y: DeltaPlane::between(&source.y, &target.y)?,
            cb: DeltaPlane::between(&source.cb, &target.cb)?,
            cr: DeltaPlane::between(&source.cr, &target.cr)?,
        })
    }

    pub fn zero(width: usize, height: usize, chroma_format: ChromaFormat) -> Self {
        let (shift_x, shift_y) = chroma_shift(chroma_format);
        let chroma_width = (width + (1usize << shift_x) - 1) >> shift_x;
        let chroma_height = (height + (1usize << shift_y) - 1) >> shift_y;
        let zero_plane = |width, height| DeltaPlane {
            width,
            height,
            samples: vec![0; width * height],
        };
        Self {
            width,
            height,
            chroma_format,
            y: zero_plane(width, height),
            cb: zero_plane(chroma_width, chroma_height),
            cr: zero_plane(chroma_width, chroma_height),
        }
    }

    pub fn is_zero(&self) -> bool {
        self.y.is_zero() && self.cb.is_zero() && self.cr.is_zero()
    }
}

/// Calculate the additive residual correction for one decoded sample.
///
/// If retail reconstruction is `R = P(R_ref) + E`, the desired picture is
/// `T = R + delta`, and the rewritten picture predicts from the already
/// modified reference `T_ref`, then the new residual is:
///
/// `E' = E + delta + P(R_ref) - P(T_ref)`.
///
/// Evaluating both predictions and subtracting them here, instead of assuming
/// a perfectly linear motion-compensation operator, retains MPEG-2's integer
/// half-pel and bidirectional rounding exactly. This is the spatial-domain
/// form of equations (8) and (9) in Jianhao Meng and Shih-Fu Chang,
/// "Embedding Visible Video Watermarks in the Compressed Domain," ICIP 1998,
/// pp. 474-477: <https://www.ee.columbia.edu/ln/dvmm/publications/98/icip98-jmeng.pdf>
#[inline]
pub fn correction_sample(current_delta: i16, retail_prediction: u8, patched_prediction: u8) -> i16 {
    current_delta + i16::from(retail_prediction) - i16::from(patched_prediction)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cue_start_adds_the_overlay_when_references_are_clean() {
        assert_eq!(correction_sample(40, 100, 100), 40);
    }

    #[test]
    fn steady_overlay_does_not_double_a_carried_delta() {
        assert_eq!(correction_sample(40, 100, 140), 0);
    }

    #[test]
    fn cue_end_cancels_the_overlay_inherited_from_a_reference() {
        assert_eq!(correction_sample(0, 100, 140), -40);
    }

    #[test]
    fn frame_delta_tracks_all_components() {
        let mut source = FrameBuffer::new(16, 16, ChromaFormat::Yuv420);
        let mut target = source.clone();
        source.y.put_sample(3, 4, 20);
        target.y.put_sample(3, 4, 55);
        target.cb.put_sample(1, 2, 7);
        let delta = FrameDelta::between(&source, &target).unwrap();
        assert_eq!(delta.y.get(3, 4), Some(35));
        assert_eq!(delta.cb.get(1, 2), Some(7));
        assert_eq!(delta.cr.get(1, 2), Some(0));
        assert!(!delta.is_zero());
        assert!(FrameDelta::zero(16, 16, ChromaFormat::Yuv420).is_zero());
    }
}
