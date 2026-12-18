#![forbid(unsafe_code)]

//! Slice-level MPEG-2 residual rewriting and drift compensation for
//! minimal-diff subtitle and overlay patching.
//!
//! Built on the clean-room `oxideav-mpeg12video` codec primitives, this crate
//! retains original coding decisions, computes drift-cancelling residuals for
//! an overlaid target, and fits rewritten macroblocks back into fixed-size
//! slice carriers (or GOP-budgeted allocations). Container layers remain
//! responsible for demultiplexing, packetisation, timestamps, and audio.

mod census;
pub mod correction;
mod decode;
mod inter_slice;
mod intra_slice;
mod manifest;
mod rewrite;
mod start_code;
mod syntax;

pub use census::{census, CensusError, MacroblockMode, StreamCensus};
pub use correction::{correction_sample, DeltaPlane, FrameDelta};
pub use decode::{decode, DecodeError, DecodedFrame};
pub use inter_slice::{encode_inter_slice, InterSliceParams};
pub use intra_slice::{encode_intra_slice, EncodeError, IntraSliceParams};
pub use manifest::{
    GopBudgetManifest, SlicePictureSelection, SliceSelectionError, SliceSelectionManifest,
    GOP_BUDGET_SCHEMA, MAX_SLICE_VERTICAL_POSITION, SLICE_SELECTION_SCHEMA,
};
pub use oxideav_mpeg12video::frame_assembly::{FrameBuffer, Plane};
pub use oxideav_mpeg12video::inter_reconstruction::{
    FrameMotion, MotionVectorPel, ReferenceFrames,
};
pub use oxideav_mpeg12video::picture_header::PictureCodingType;
pub use rewrite::{
    rewrite_display_frames, rewrite_display_frames_with_forced_rows,
    rewrite_display_frames_with_gop_budgets, rewrite_display_frames_with_syntax, ForcedSliceRow,
    GopBudget, GopExpansion, OmittedPicture, RewriteCarrier, RewriteError, RewriteReport,
    RewrittenStream,
};
pub use start_code::start_codes;
pub use syntax::{parse_syntax, PictureSyntax, SliceSyntax, StreamSyntax, SyntaxError};
