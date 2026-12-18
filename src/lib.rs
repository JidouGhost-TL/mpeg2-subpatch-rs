#![forbid(unsafe_code)]

//! Slice-level MPEG-2 residual rewriting and drift compensation for
//! minimal-diff subtitle and overlay patching.
//!
//! Built on the clean-room `oxideav-mpeg12video` codec primitives, this crate
//! retains original coding decisions, computes drift-cancelling residuals for
//! an overlaid target, and fits rewritten macroblocks back into fixed-size
//! slice carriers (or GOP-budgeted allocations). Container layers remain
//! responsible for demultiplexing, packetisation, timestamps, and audio.
//!
//! # Example
//!
//! For arbitrary-length streams, prefer the `O(1)`-frame-memory streaming
//! callback API ([`rewrite_with_overlay`], [`rewrite_with_overlay_and_limits`],
//! [`rewrite_with_overlay_and_gop_budgets`]), which decodes each clean source
//! frame on the fly without materialising the full decoded sequence in memory:
//!
//! ```rust,no_run
//! use mpeg2_subpatch::rewrite_with_overlay;
//!
//! fn patch_stream(source_m2v: &[u8]) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
//!     let rewritten = rewrite_with_overlay(source_m2v, |display_index, frame| {
//!         // Modify pixels in `frame` for selected display-order frames...
//!         let _ = (display_index, frame);
//!     })?;
//!     Ok(rewritten.bytes)
//! }
//! ```
//!
//! Lower-level helpers such as [`correction_sample`], [`FrameDelta`],
//! [`GopBudgetManifest`], and [`Limits`] can also be used directly (and
//! [`decode`] / [`rewrite_display_frames`] remain available for short clips and
//! tests where materialising all frames in memory is convenient):
//!
//! ```rust
//! use mpeg2_subpatch::{correction_sample, ChromaFormat, FrameDelta, GopBudget, GopBudgetManifest, Limits};
//!
//! // Spatial-domain drift correction without i16 overflow:
//! assert_eq!(correction_sample(40, 100, 140), 0);
//!
//! // Fallible zero-delta allocation and validated GOP budgets:
//! let delta = FrameDelta::try_zero(32, 16, ChromaFormat::Yuv420).unwrap();
//! assert!(delta.is_zero());
//!
//! let manifest = GopBudgetManifest::new(vec![GopBudget {
//!     gop_index: 0,
//!     extra_bytes: 512,
//! }])
//! .unwrap();
//! assert_eq!(manifest.gops.len(), 1);
//!
//! let mut limits = Limits::default();
//! limits.max_dp_states = 500_000;
//! ```

mod census;
pub mod correction;
mod decode;
mod inter_slice;
mod intra_slice;
mod limits;
mod manifest;
mod rewrite;
mod start_code;
mod syntax;

pub use census::{census, census_with_limits, CensusError, MacroblockMode, StreamCensus};
pub use correction::{correction_sample, DeltaPlane, FrameDelta};
pub use decode::{decode, decode_with_limits, DecodeError, DecodedFrame};
pub use inter_slice::{encode_inter_slice, InterSliceParams};
pub use intra_slice::{encode_intra_slice, EncodeError, IntraSliceParams};
pub use limits::{Limits, MAX_WRITER_HEIGHT};
pub use manifest::{
    GopBudgetManifest, ManifestError, SlicePictureSelection, SliceSelectionError,
    SliceSelectionManifest, GOP_BUDGET_SCHEMA, MAX_SLICE_VERTICAL_POSITION, SLICE_SELECTION_SCHEMA,
};
pub use oxideav_mpeg12video::frame_assembly::{FrameBuffer, Plane};
pub use oxideav_mpeg12video::inter_reconstruction::{
    FrameMotion, InterError, MotionVectorPel, ReferenceFrames,
};
pub use oxideav_mpeg12video::picture_header::{
    PictureCodingExtension, PictureCodingType, PictureStructure,
};
pub use oxideav_mpeg12video::sequence_extension::ChromaFormat;
pub use oxideav_mpeg12video::Error as CodecError;
pub use rewrite::{
    rewrite_display_frames, rewrite_display_frames_with_forced_rows,
    rewrite_display_frames_with_forced_rows_and_limits, rewrite_display_frames_with_gop_budgets,
    rewrite_display_frames_with_gop_budgets_and_limits, rewrite_display_frames_with_syntax,
    rewrite_with_overlay, rewrite_with_overlay_and_gop_budgets, rewrite_with_overlay_and_limits,
    ForcedSliceRow, GopBudget, GopExpansion, OmittedPicture, RewriteCarrier, RewriteError,
    RewriteReport, RewrittenStream,
};
pub use start_code::start_codes;
pub use syntax::{
    parse_syntax, parse_syntax_with_limits, validate_writer_picture, PictureSyntax, SliceSyntax,
    StreamSyntax, SyntaxError, WriterProfileError,
};
