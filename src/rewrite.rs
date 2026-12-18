use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use oxideav_mpeg12video::frame_assembly::{decode_intra_picture_with_matrices, IntraPictureParams};
use oxideav_mpeg12video::inter_reconstruction::ReferenceFrames;
use oxideav_mpeg12video::picture_header::PictureCodingType;
use oxideav_mpeg12video::picture_reconstruction::{
    decode_inter_picture_with_matrices, PicturePredictionParams,
};
use oxideav_mpeg12video::quant_matrix_extension::QuantiserMatrixState;

use crate::inter_slice::{encode_inter_slice_with_selected_motions, select_inter_slice_motions};
use crate::limits::{coded_mb_rows, frame_planes_match_coded_geometry, Limits};
use crate::syntax::{validate_display_bijection, validate_writer_picture, WriterProfileError};
use crate::{
    encode_intra_slice, parse_syntax_with_limits, EncodeError, FrameBuffer, FrameMotion,
    InterSliceParams, IntraSliceParams, PictureSyntax, SliceSyntax, StreamSyntax, SyntaxError,
};

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RewriteError {
    #[error(transparent)]
    Syntax(#[from] SyntaxError),
    #[error(transparent)]
    Encode(#[from] EncodeError),
    #[error(transparent)]
    Profile(#[from] WriterProfileError),
    #[error("supplied StreamSyntax does not match the source elementary stream: {reason}")]
    InvalidSyntax { reason: String },
    #[error("MPEG-2 picture {picture} {stage} reconstruction failed: {source}")]
    Picture {
        picture: usize,
        stage: &'static str,
        source: oxideav_mpeg12video::Error,
    },
    #[error(
        "MPEG-2 picture {picture} {stage} reconstruction covered {placed} macroblocks, expected {expected}"
    )]
    IncompleteSliceCoverage {
        picture: usize,
        stage: &'static str,
        placed: usize,
        expected: usize,
    },
    #[error("target has {actual} frames; source has {expected}")]
    FrameCount { actual: usize, expected: usize },
    #[error("desired frame {display} for picture {picture} does not match the picture's coded plane geometry")]
    FrameGeometry { picture: usize, display: usize },
    #[error("MPEG-2 rewrite exceeds configured {limit} limit ({actual} > {max})")]
    LimitExceeded {
        limit: &'static str,
        actual: usize,
        max: usize,
    },
    #[error("invalid or duplicate MPEG-2 GOP budget {extra_bytes} for GOP {gop_index}")]
    InvalidGopBudget {
        gop_index: usize,
        extra_bytes: usize,
    },
    #[error("MPEG-2 GOP rewrite budget exceeds the addressable stream size or configured limit")]
    GopBudgetOverflow,
    #[error(
        "MPEG-2 GOP budget donor picture {picture} does not end in {bytes} zero stuffing bytes"
    )]
    GopBudgetLayout { picture: usize, bytes: usize },
    #[error("picture {picture} maps to missing display frame {display}")]
    DisplayMap { picture: usize, display: usize },
    #[error(
        "picture {picture} row {row} needs at least {required} bytes, exceeding its {allocation}-byte carrier"
    )]
    CarrierOverflow {
        picture: usize,
        row: usize,
        allocation: usize,
        required: usize,
    },
    #[error("picture {picture} has no forward reference")]
    MissingForwardReference { picture: usize },
    #[error("picture {picture} has no bidirectional reference pair")]
    MissingBidirectionalReferences { picture: usize },
    #[error(
        "picture {picture} encoder reconstruction disagrees with decoder at {plane}[{x},{y}]: encoder={encoder}, decoder={decoder}"
    )]
    ReconstructionMismatch {
        picture: usize,
        plane: &'static str,
        x: usize,
        y: usize,
        encoder: u8,
        decoder: u8,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RewriteReport {
    pub pictures: usize,
    pub rewritten_pictures: usize,
    pub rewritten_slices: usize,
    pub full_picture_fallbacks: usize,
    pub carrier_bytes: usize,
    pub encoded_bytes: usize,
    /// Number of bytes differing between the final output stream and the
    /// baseline stream (the original source when `gop_expansions` is empty, or
    /// the zero-stuffed expanded baseline when GOP expansions were applied).
    pub changed_bytes: usize,
    /// Pictures retained byte-for-byte because no legal rewrite fit their
    /// fixed carrier, in coded order. These are explicit quality omissions,
    /// not silent rewrite successes.
    pub omitted_pictures: Vec<OmittedPicture>,
    /// GOP padding inserted before the final rewrite pass, ordered by ascending
    /// `source_insert_at`.
    ///
    /// The elementary stream grows by the sum of `extra_bytes`; a container
    /// writer must consume an equal amount of system-layer padding from the
    /// corresponding GOPs.
    pub gop_expansions: Vec<GopExpansion>,
    /// Exact output-stream carriers overwritten by the rewrite, in coded order.
    ///
    /// A container patcher must apply every entry. In particular, the ledger
    /// includes prediction-closure rows which were not in the caller's initial
    /// subtitle selection and whole-picture fallbacks whose narrow bands could
    /// not fit their original allocations.
    pub carriers: Vec<RewriteCarrier>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GopBudget {
    pub gop_index: usize,
    pub extra_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct GopExpansion {
    pub gop_index: usize,
    pub picture_index: usize,
    /// Byte offset in the original (pre-expansion) source stream where
    /// `extra_bytes` of zero stuffing are inserted.
    pub source_insert_at: usize,
    /// Byte offset in the final (post-expansion) output stream where the
    /// inserted zero stuffing begins.
    pub output_insert_at: usize,
    pub extra_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct OmittedPicture {
    pub picture_index: usize,
    pub display_index: usize,
    pub allocation_bytes: usize,
    /// Minimum encoded size observed across all evaluated quantiser candidates.
    pub minimum_encoded_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RewriteCarrier {
    pub picture_index: usize,
    pub display_index: usize,
    pub first_mb_row: usize,
    pub last_mb_row: usize,
    /// Byte range in `RewrittenStream::bytes` overwritten by this carrier.
    ///
    /// When `RewriteReport::gop_expansions` is empty, this equals the exact
    /// byte range in the original source stream. When GOP expansions are
    /// present, coordinates are in the expanded output stream.
    pub output_range: Range<usize>,
    pub encoded_bytes: usize,
    pub full_picture_fallback: bool,
    /// Slice quantiser-scale codes in vertical-position order.
    pub quantiser_scale_codes: Vec<u8>,
    /// The whole-picture carrier used per-slice rate-distortion allocation
    /// instead of raising every slice to one common quantiser floor.
    pub rate_distortion_optimized: bool,
}

#[derive(Debug, Clone)]
pub struct RewrittenStream {
    pub bytes: Vec<u8>,
    pub report: RewriteReport,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ForcedSliceRow {
    pub display_index: usize,
    pub mb_row: usize,
}

/// Rewrite an MPEG-2 elementary stream in `O(1)` frame memory by invoking
/// `overlay` on each clean decoded source frame in coded order, using
/// [`Limits::default`].
///
/// For each coded picture, the crate decodes the unpatched source frame (using
/// a small `O(1)` pair of unpatched reference anchors), passes
/// `(picture.display_index(), &mut frame)` to `overlay`, and rewrites only the
/// macroblock rows whose drift-compensated reconstruction differs from the
/// resulting desired frame. Untouched GOPs decode each picture only once and
/// never materialise the full decoded frame sequence in memory.
///
/// The callback `overlay` must preserve the frame's coded plane geometry (plane
/// dimensions and `chroma_format`); replacing a plane with mismatched
/// dimensions returns [`RewriteError::FrameGeometry`].
pub fn rewrite_with_overlay<F>(source: &[u8], overlay: F) -> Result<RewrittenStream, RewriteError>
where
    F: FnMut(usize, &mut FrameBuffer),
{
    let syntax = parse_syntax_with_limits(source, Limits::default())?;
    rewrite_with_overlay_and_limits(source, &syntax, &[], Limits::default(), overlay)
}

/// Rewrite an MPEG-2 elementary stream in `O(1)` frame memory with a
/// pre-parsed [`StreamSyntax`], optional forced carrier rows, and explicit
/// resource [`Limits`].
///
/// For each coded picture, `overlay` is called with
/// `(picture.display_index(), &mut frame)` where `frame` is the clean
/// unpatched source reconstruction for that picture.
pub fn rewrite_with_overlay_and_limits<F>(
    source: &[u8],
    syntax: &StreamSyntax,
    forced_rows: &[ForcedSliceRow],
    limits: Limits,
    mut overlay: F,
) -> Result<RewrittenStream, RewriteError>
where
    F: FnMut(usize, &mut FrameBuffer),
{
    rewrite_pass(
        source,
        syntax,
        forced_rows,
        limits,
        RewriteMode::Overlay(&mut overlay),
    )
}

/// Rewrite an MPEG-2 elementary stream in `O(1)` frame memory, retrying
/// fixed-picture overflows against the unused byte budget of their GOP with
/// explicit [`Limits`].
///
/// When a GOP-budget expansion or slack transfer retries the rewrite, `overlay`
/// is invoked again on each subsequent pass. Callers must therefore ensure
/// `overlay` is deterministic and idempotent for a given `display_index` (for
/// example, seeking or indexing into an external overlay source by
/// `display_index` rather than consuming a one-shot iterator).
pub fn rewrite_with_overlay_and_gop_budgets<F>(
    source: &[u8],
    syntax: &StreamSyntax,
    forced_rows: &[ForcedSliceRow],
    budgets: &[GopBudget],
    limits: Limits,
    mut overlay: F,
) -> Result<RewrittenStream, RewriteError>
where
    F: FnMut(usize, &mut FrameBuffer),
{
    rewrite_with_gop_budgets_inner(
        source,
        syntax,
        forced_rows,
        budgets,
        limits,
        RewriteMode::Overlay(&mut overlay),
    )
}

/// Rewrite all macroblock rows whose reconstruction differs from the desired
/// display-order frames, carrying patched reference pictures through coded
/// order until the stream naturally closes the prediction drift.
///
/// This is the operational form of `E' = E + Δ_current - MC(Δ_ref)` from
/// Meng and Chang, *Embedding Visible Video Watermarks in the Compressed
/// Domain*, ICIP 1998, equations (8) and (9):
/// <https://www.ee.columbia.edu/ln/dvmm/publications/98/icip98-jmeng.pdf>
/// We evaluate the MPEG predictions exactly and encode the desired frame
/// against the already-patched references. Rewritten macroblocks compare the
/// source motion with legal zero/one-direction alternatives, which prevents a
/// future subtitled B-picture anchor leaking into a clean transition frame.
///
/// For long streams where materialising all decoded frames in memory is
/// undesirable, prefer [`rewrite_with_overlay`] or
/// [`rewrite_with_overlay_and_gop_budgets`].
pub fn rewrite_display_frames(
    source: &[u8],
    desired_display_frames: &[FrameBuffer],
) -> Result<RewrittenStream, RewriteError> {
    let syntax = parse_syntax_with_limits(source, Limits::default())?;
    rewrite_display_frames_with_syntax(source, &syntax, desired_display_frames)
}

/// Rewrite with a syntax tree already obtained from [`crate::parse_syntax`].
/// This avoids repeating the full coefficient and motion-vector walk in
/// tools that also need picture metadata to construct their target frames.
pub fn rewrite_display_frames_with_syntax(
    source: &[u8],
    syntax: &StreamSyntax,
    desired_display_frames: &[FrameBuffer],
) -> Result<RewrittenStream, RewriteError> {
    rewrite_display_frames_with_forced_rows(source, syntax, desired_display_frames, &[])
}

/// Rewrite desired differences plus caller-selected carrier rows using
/// [`Limits::default`]. Forced rows let a sparse edit borrow the complete byte
/// budget of a logical slice band; rows whose desired pixels equal the original
/// reconstruction are still encoded toward the original pixels.
pub fn rewrite_display_frames_with_forced_rows(
    source: &[u8],
    syntax: &StreamSyntax,
    desired_display_frames: &[FrameBuffer],
    forced_rows: &[ForcedSliceRow],
) -> Result<RewrittenStream, RewriteError> {
    rewrite_display_frames_with_forced_rows_and_limits(
        source,
        syntax,
        desired_display_frames,
        forced_rows,
        Limits::default(),
    )
}

/// Rewrite desired differences plus caller-selected carrier rows with explicit
/// resource [`Limits`].
pub fn rewrite_display_frames_with_forced_rows_and_limits(
    source: &[u8],
    syntax: &StreamSyntax,
    desired_display_frames: &[FrameBuffer],
    forced_rows: &[ForcedSliceRow],
    limits: Limits,
) -> Result<RewrittenStream, RewriteError> {
    rewrite_pass(
        source,
        syntax,
        forced_rows,
        limits,
        RewriteMode::DisplayFrames(desired_display_frames),
    )
}

enum RewriteMode<'a> {
    DisplayFrames(&'a [FrameBuffer]),
    Overlay(&'a mut dyn FnMut(usize, &mut FrameBuffer)),
}

impl RewriteMode<'_> {
    fn reborrow(&mut self) -> RewriteMode<'_> {
        match self {
            RewriteMode::DisplayFrames(frames) => RewriteMode::DisplayFrames(frames),
            RewriteMode::Overlay(overlay) => RewriteMode::Overlay(*overlay),
        }
    }
}

#[derive(Default)]
struct AnchorState {
    source_forward: Option<FrameBuffer>,
    source_backward: Option<FrameBuffer>,
    patched_forward: Option<FrameBuffer>,
    patched_backward: Option<FrameBuffer>,
}

impl AnchorState {
    fn reset(&mut self) {
        self.source_forward = None;
        self.source_backward = None;
        self.patched_forward = None;
        self.patched_backward = None;
    }

    fn source_references(
        &self,
        picture: &PictureSyntax,
    ) -> Result<ReferenceFrames<'_>, RewriteError> {
        match picture.picture_coding_type {
            PictureCodingType::Intra => Ok(ReferenceFrames {
                forward: None,
                backward: None,
            }),
            PictureCodingType::Predictive => Ok(ReferenceFrames::forward_only(
                self.source_backward
                    .as_ref()
                    .ok_or(RewriteError::MissingForwardReference {
                        picture: picture.index,
                    })?,
            )),
            PictureCodingType::Bidirectional => Ok(ReferenceFrames::bidirectional(
                self.source_forward.as_ref().ok_or(
                    RewriteError::MissingBidirectionalReferences {
                        picture: picture.index,
                    },
                )?,
                self.source_backward.as_ref().ok_or(
                    RewriteError::MissingBidirectionalReferences {
                        picture: picture.index,
                    },
                )?,
            )),
            PictureCodingType::DcIntra => unreachable!("writer profile validated above"),
        }
    }

    fn patched_references(
        &self,
        picture: &PictureSyntax,
    ) -> Result<ReferenceFrames<'_>, RewriteError> {
        match picture.picture_coding_type {
            PictureCodingType::Intra => Ok(ReferenceFrames {
                forward: None,
                backward: None,
            }),
            PictureCodingType::Predictive => Ok(ReferenceFrames::forward_only(
                self.patched_backward
                    .as_ref()
                    .or(self.source_backward.as_ref())
                    .ok_or(RewriteError::MissingForwardReference {
                        picture: picture.index,
                    })?,
            )),
            PictureCodingType::Bidirectional => Ok(ReferenceFrames::bidirectional(
                self.patched_forward
                    .as_ref()
                    .or(self.source_forward.as_ref())
                    .ok_or(RewriteError::MissingBidirectionalReferences {
                        picture: picture.index,
                    })?,
                self.patched_backward
                    .as_ref()
                    .or(self.source_backward.as_ref())
                    .ok_or(RewriteError::MissingBidirectionalReferences {
                        picture: picture.index,
                    })?,
            )),
            PictureCodingType::DcIntra => unreachable!("writer profile validated above"),
        }
    }

    fn active_references_drifted(&self, coding_type: PictureCodingType) -> bool {
        match coding_type {
            PictureCodingType::Intra => false,
            PictureCodingType::Predictive => self.patched_backward.is_some(),
            PictureCodingType::Bidirectional => {
                self.patched_forward.is_some() || self.patched_backward.is_some()
            }
            PictureCodingType::DcIntra => unreachable!("writer profile validated above"),
        }
    }

    fn rotate_patched_only(&mut self, coding_type: PictureCodingType, frame: FrameBuffer) {
        match coding_type {
            PictureCodingType::Intra | PictureCodingType::Predictive => {
                self.patched_forward = self.patched_backward.take();
                self.patched_backward = Some(frame);
            }
            PictureCodingType::Bidirectional => {}
            PictureCodingType::DcIntra => unreachable!("writer profile validated above"),
        }
    }

    fn rotate_dual(
        &mut self,
        coding_type: PictureCodingType,
        source_frame: FrameBuffer,
        patched_frame: Option<FrameBuffer>,
    ) {
        match coding_type {
            PictureCodingType::Intra | PictureCodingType::Predictive => {
                let drifted = patched_frame.filter(|patched| !frames_equal(&source_frame, patched));
                self.source_forward = self.source_backward.take();
                self.source_backward = Some(source_frame);
                self.patched_forward = self.patched_backward.take();
                self.patched_backward = drifted;
            }
            PictureCodingType::Bidirectional => {}
            PictureCodingType::DcIntra => unreachable!("writer profile validated above"),
        }
    }
}

fn decode_picture(
    picture: &PictureSyntax,
    picture_bytes: &[u8],
    params: IntraPictureParams,
    matrices: &QuantiserMatrixState,
    references: ReferenceFrames<'_>,
    expected_mbs: usize,
    stage: &'static str,
) -> Result<FrameBuffer, RewriteError> {
    let (frame, placed) = match picture.picture_coding_type {
        PictureCodingType::Intra => {
            decode_intra_picture_with_matrices(picture_bytes, params, matrices).map_err(
                |source| RewriteError::Picture {
                    picture: picture.index,
                    stage,
                    source,
                },
            )?
        }
        PictureCodingType::Predictive | PictureCodingType::Bidirectional => {
            decode_inter_picture_with_matrices(
                picture_bytes,
                prediction_params(picture),
                references,
                matrices,
            )
            .map_err(|source| RewriteError::Picture {
                picture: picture.index,
                stage,
                source,
            })?
        }
        PictureCodingType::DcIntra => unreachable!("writer profile validated above"),
    };
    if placed != expected_mbs {
        return Err(RewriteError::IncompleteSliceCoverage {
            picture: picture.index,
            stage,
            placed,
            expected: expected_mbs,
        });
    }
    Ok(frame)
}

fn frames_equal(a: &FrameBuffer, b: &FrameBuffer) -> bool {
    a.width == b.width
        && a.height == b.height
        && a.chroma_format == b.chroma_format
        && a.y.width() == b.y.width()
        && a.y.height() == b.y.height()
        && a.cb.width() == b.cb.width()
        && a.cb.height() == b.cb.height()
        && a.cr.width() == b.cr.width()
        && a.cr.height() == b.cr.height()
        && a.y.samples() == b.y.samples()
        && a.cb.samples() == b.cb.samples()
        && a.cr.samples() == b.cr.samples()
}

fn rewrite_pass(
    source: &[u8],
    syntax: &StreamSyntax,
    forced_rows: &[ForcedSliceRow],
    limits: Limits,
    mut mode: RewriteMode<'_>,
) -> Result<RewrittenStream, RewriteError> {
    validate_rewrite_limits(source.len(), syntax, limits)?;
    validate_source_and_syntax(source, syntax)?;
    if let RewriteMode::DisplayFrames(desired_display_frames) = &mode {
        if desired_display_frames.len() != syntax.pictures.len() {
            return Err(RewriteError::FrameCount {
                actual: desired_display_frames.len(),
                expected: syntax.pictures.len(),
            });
        }
    }
    let mut output = source.to_vec();
    let mut anchors = AnchorState::default();
    let mut rewritten_pictures = 0usize;
    let mut rewritten_slices = 0usize;
    let mut full_picture_fallbacks = 0usize;
    let mut carrier_bytes = 0usize;
    let mut encoded_bytes = 0usize;
    let mut carriers = Vec::new();
    let mut omitted_pictures = Vec::new();
    let forced_rows: BTreeSet<_> = forced_rows.iter().copied().collect();

    for picture in &syntax.pictures {
        validate_writer_picture(picture)?;
        if picture.preceded_by_sequence_end {
            anchors.reset();
        }
        let params = intra_params(picture);
        let matrices = quantiser_matrices(picture);
        let expected_mbs = picture.width.div_ceil(16)
            * coded_mb_rows(picture.height, picture.progressive_sequence);
        let picture_bytes = &output[picture.decode_range.clone()];

        let (desired, source_frame, drifted_reconstruction): (
            Cow<'_, FrameBuffer>,
            Option<FrameBuffer>,
            Option<FrameBuffer>,
        ) = match &mut mode {
            RewriteMode::DisplayFrames(desired_display_frames) => {
                let desired = desired_display_frames.get(picture.display_index).ok_or(
                    RewriteError::DisplayMap {
                        picture: picture.index,
                        display: picture.display_index,
                    },
                )?;
                if !frame_planes_match_coded_geometry(
                    desired,
                    picture.width,
                    picture.height,
                    picture.chroma_format,
                    picture.progressive_sequence,
                ) {
                    return Err(RewriteError::FrameGeometry {
                        picture: picture.index,
                        display: picture.display_index,
                    });
                }
                let references = anchors.patched_references(picture)?;
                let reconstruction = decode_picture(
                    picture,
                    picture_bytes,
                    params,
                    &matrices,
                    references,
                    expected_mbs,
                    "source",
                )?;
                (Cow::Borrowed(desired), None, Some(reconstruction))
            }
            RewriteMode::Overlay(overlay) => {
                let source_refs = anchors.source_references(picture)?;
                let source_frame = decode_picture(
                    picture,
                    picture_bytes,
                    params,
                    &matrices,
                    source_refs,
                    expected_mbs,
                    "source",
                )?;
                let mut desired = source_frame.clone();
                overlay(picture.display_index, &mut desired);
                if !frame_planes_match_coded_geometry(
                    &desired,
                    picture.width,
                    picture.height,
                    picture.chroma_format,
                    picture.progressive_sequence,
                ) {
                    return Err(RewriteError::FrameGeometry {
                        picture: picture.index,
                        display: picture.display_index,
                    });
                }
                let drifted_reconstruction =
                    if anchors.active_references_drifted(picture.picture_coding_type) {
                        let patched_refs = anchors.patched_references(picture)?;
                        Some(decode_picture(
                            picture,
                            picture_bytes,
                            params,
                            &matrices,
                            patched_refs,
                            expected_mbs,
                            "source",
                        )?)
                    } else {
                        None
                    };
                (
                    Cow::Owned(desired),
                    Some(source_frame),
                    drifted_reconstruction,
                )
            }
        };

        let current_reconstruction: &FrameBuffer = drifted_reconstruction
            .as_ref()
            .or(source_frame.as_ref())
            .expect("either drifted reconstruction or source frame is present");

        let rows: Vec<_> = picture
            .slices
            .iter()
            .filter(|slice| {
                forced_rows.contains(&ForcedSliceRow {
                    display_index: picture.display_index,
                    mb_row: slice.mb_row,
                }) || row_differs(current_reconstruction, desired.as_ref(), slice.mb_row)
            })
            .collect();

        // Fast path: unchanged picture needs no backup, rewrite, or replay decode.
        if rows.is_empty() {
            match source_frame {
                Some(source_frame) => anchors.rotate_dual(
                    picture.picture_coding_type,
                    source_frame,
                    drifted_reconstruction,
                ),
                None => anchors.rotate_patched_only(
                    picture.picture_coding_type,
                    drifted_reconstruction.expect("display-frames mode decoded reconstruction"),
                ),
            }
            continue;
        }

        let mut reconstruction = drifted_reconstruction.unwrap_or_else(|| {
            source_frame
                .as_ref()
                .expect("overlay mode decoded source frame")
                .clone()
        });
        let references = anchors.patched_references(picture)?;

        rewritten_pictures += 1;
        let mut groups: Vec<Vec<&SliceSyntax>> = Vec::new();
        for slice in rows {
            if groups
                .last()
                .and_then(|group| group.last())
                .is_some_and(|previous| previous.range.end == slice.range.start)
            {
                groups.last_mut().expect("group exists").push(slice);
            } else {
                groups.push(vec![slice]);
            }
        }
        let picture_backup = output[picture.range.clone()].to_vec();
        let reconstruction_backup = reconstruction.clone();
        let counter_backup = (
            rewritten_slices,
            carrier_bytes,
            encoded_bytes,
            carriers.len(),
        );
        let mut overflowed = false;
        for group in &groups {
            match encode_slice_group(
                picture,
                desired.as_ref(),
                &reconstruction,
                references,
                group,
            ) {
                Ok(encoded) => {
                    apply_encoded_group(&mut output, &encoded);
                    carriers.push(rewrite_carrier(picture, group, &encoded, false));
                    reconstruction = encoded.reconstruction;
                    rewritten_slices += group.len();
                    carrier_bytes += encoded.range.len();
                    encoded_bytes += encoded.encoded_bytes;
                }
                Err(RewriteError::CarrierOverflow { .. }) => {
                    overflowed = true;
                    break;
                }
                Err(error) => return Err(error),
            }
        }
        let mut picture_omitted = false;
        if overflowed {
            output[picture.range.clone()].copy_from_slice(&picture_backup);
            reconstruction = reconstruction_backup;
            rewritten_slices = counter_backup.0;
            carrier_bytes = counter_backup.1;
            encoded_bytes = counter_backup.2;
            carriers.truncate(counter_backup.3);
            let all_slices: Vec<_> = picture.slices.iter().collect();
            let encoded = match picture.picture_coding_type {
                PictureCodingType::Predictive | PictureCodingType::Bidirectional => {
                    encode_inter_slice_group_rate_distortion(
                        picture,
                        desired.as_ref(),
                        &reconstruction,
                        references,
                        &all_slices,
                        limits.max_dp_states,
                    )
                }
                PictureCodingType::Intra => encode_slice_group(
                    picture,
                    desired.as_ref(),
                    &reconstruction,
                    references,
                    &all_slices,
                ),
                PictureCodingType::DcIntra => unreachable!("writer profile validated above"),
            };
            let encoded = match encoded {
                Ok(encoded) => Some(encoded),
                Err(RewriteError::CarrierOverflow {
                    allocation,
                    required,
                    ..
                }) => {
                    // The original bytes are the only representation guaranteed
                    // to fit a fixed carrier this small. Keep them and carry
                    // their exact reconstruction forward, making the one-frame
                    // quality omission explicit in the report. This is the
                    // bounded failure mode described alongside the compressed-
                    // domain drift correction of Meng and Chang, ICIP 1998,
                    // equations (8) and (9): when the correction residual cannot
                    // be represented in the available channel, propagate the
                    // actual decoded state into the following correction.
                    rewritten_pictures -= 1;
                    picture_omitted = true;
                    omitted_pictures.push(OmittedPicture {
                        picture_index: picture.index,
                        display_index: picture.display_index,
                        allocation_bytes: allocation,
                        minimum_encoded_bytes: required,
                    });
                    None
                }
                Err(error) => return Err(error),
            };
            if let Some(encoded) = encoded {
                apply_encoded_group(&mut output, &encoded);
                carriers.push(rewrite_carrier(picture, &all_slices, &encoded, true));
                reconstruction = encoded.reconstruction;
                rewritten_slices += all_slices.len();
                full_picture_fallbacks += 1;
                carrier_bytes += encoded.range.len();
                encoded_bytes += encoded.encoded_bytes;
            }
        }

        if picture_omitted {
            match source_frame {
                Some(source_frame) => anchors.rotate_dual(
                    picture.picture_coding_type,
                    source_frame,
                    Some(reconstruction),
                ),
                None => anchors.rotate_patched_only(picture.picture_coding_type, reconstruction),
            }
            continue;
        }

        let replay_bytes = &output[picture.decode_range.clone()];
        let replay = decode_picture(
            picture,
            replay_bytes,
            params,
            &matrices,
            references,
            expected_mbs,
            "rewritten",
        )?;
        if picture.picture_coding_type != PictureCodingType::Intra {
            if let Some((plane, x, y, encoder, decoder)) =
                first_frame_difference(&reconstruction, &replay)
            {
                return Err(RewriteError::ReconstructionMismatch {
                    picture: picture.index,
                    plane,
                    x,
                    y,
                    encoder,
                    decoder,
                });
            }
        }

        match source_frame {
            Some(source_frame) => {
                anchors.rotate_dual(picture.picture_coding_type, source_frame, Some(replay))
            }
            None => anchors.rotate_patched_only(picture.picture_coding_type, replay),
        }
    }
    let changed_bytes = source
        .iter()
        .zip(&output)
        .filter(|(source, output)| source != output)
        .count();
    Ok(RewrittenStream {
        bytes: output,
        report: RewriteReport {
            pictures: syntax.pictures.len(),
            rewritten_pictures,
            rewritten_slices,
            full_picture_fallbacks,
            carrier_bytes,
            encoded_bytes,
            changed_bytes,
            omitted_pictures,
            gop_expansions: Vec::new(),
            carriers,
        },
    })
}

fn validate_rewrite_limits(
    input_bytes: usize,
    syntax: &StreamSyntax,
    limits: Limits,
) -> Result<(), RewriteError> {
    if input_bytes > limits.max_input_bytes {
        return Err(RewriteError::LimitExceeded {
            limit: "max_input_bytes",
            actual: input_bytes,
            max: limits.max_input_bytes,
        });
    }
    if syntax.pictures.len() > limits.max_pictures {
        return Err(RewriteError::LimitExceeded {
            limit: "max_pictures",
            actual: syntax.pictures.len(),
            max: limits.max_pictures,
        });
    }
    let mut total_slices = 0usize;
    for picture in &syntax.pictures {
        if picture.width > limits.max_width {
            return Err(RewriteError::LimitExceeded {
                limit: "max_width",
                actual: picture.width,
                max: limits.max_width,
            });
        }
        if picture.height > limits.max_height {
            return Err(RewriteError::LimitExceeded {
                limit: "max_height",
                actual: picture.height,
                max: limits.max_height,
            });
        }
        total_slices = total_slices.saturating_add(picture.slices.len());
        if total_slices > limits.max_slices {
            return Err(RewriteError::LimitExceeded {
                limit: "max_slices",
                actual: total_slices,
                max: limits.max_slices,
            });
        }
    }
    Ok(())
}

fn validate_source_and_syntax(source: &[u8], syntax: &StreamSyntax) -> Result<(), RewriteError> {
    if !syntax.matches_source(source) {
        return Err(RewriteError::InvalidSyntax {
            reason: format!(
                "source stream ({} bytes) does not match parsed StreamSyntax ({} bytes)",
                source.len(),
                syntax.source_len
            ),
        });
    }
    for picture in &syntax.pictures {
        if picture.range.start > picture.range.end
            || picture.range.end > source.len()
            || picture.decode_range.start > picture.decode_range.end
            || picture.decode_range.end > source.len()
        {
            return Err(RewriteError::InvalidSyntax {
                reason: format!("picture {} range is outside source buffer", picture.index),
            });
        }
        for slice in &picture.slices {
            if slice.range.start > slice.range.end || slice.range.end > source.len() {
                return Err(RewriteError::InvalidSyntax {
                    reason: format!(
                        "picture {} slice row {} range is outside source buffer",
                        picture.index, slice.mb_row
                    ),
                });
            }
        }
    }
    let display_indices: Vec<_> = syntax.pictures.iter().map(|p| p.display_index).collect();
    validate_display_bijection(&display_indices)?;
    Ok(())
}

/// Retry fixed-picture overflows against the unused byte budget of their GOP,
/// using [`Limits::default`].
///
/// The first pass deliberately uses the original picture boundaries. For every
/// GOP that reports an omission, the second pass inserts that GOP's available
/// system-layer padding immediately before the first omitted picture boundary.
/// Zero-byte start-code stuffing makes those bytes part of that picture's
/// whole-picture carrier without changing its decoded source reconstruction.
/// The returned elementary stream is longer; a container writer must repacketise
/// the affected GOP and consume the matching `padding_stream` bytes.
pub fn rewrite_display_frames_with_gop_budgets(
    source: &[u8],
    syntax: &StreamSyntax,
    desired_display_frames: &[FrameBuffer],
    forced_rows: &[ForcedSliceRow],
    budgets: &[GopBudget],
) -> Result<RewrittenStream, RewriteError> {
    rewrite_display_frames_with_gop_budgets_and_limits(
        source,
        syntax,
        desired_display_frames,
        forced_rows,
        budgets,
        Limits::default(),
    )
}

/// Retry fixed-picture overflows against GOP budgets with explicit [`Limits`].
pub fn rewrite_display_frames_with_gop_budgets_and_limits(
    source: &[u8],
    syntax: &StreamSyntax,
    desired_display_frames: &[FrameBuffer],
    forced_rows: &[ForcedSliceRow],
    budgets: &[GopBudget],
    limits: Limits,
) -> Result<RewrittenStream, RewriteError> {
    rewrite_with_gop_budgets_inner(
        source,
        syntax,
        forced_rows,
        budgets,
        limits,
        RewriteMode::DisplayFrames(desired_display_frames),
    )
}

fn rewrite_with_gop_budgets_inner(
    source: &[u8],
    syntax: &StreamSyntax,
    forced_rows: &[ForcedSliceRow],
    budgets: &[GopBudget],
    limits: Limits,
    mut mode: RewriteMode<'_>,
) -> Result<RewrittenStream, RewriteError> {
    // Validate budgets up front consistently with GopBudgetManifest, even if
    // the first pass happens to have no omitted pictures.
    let mut budget_by_gop = BTreeMap::new();
    let mut total_budget = 0usize;
    for budget in budgets {
        if budget.extra_bytes == 0
            || budget_by_gop
                .insert(budget.gop_index, budget.extra_bytes)
                .is_some()
        {
            return Err(RewriteError::InvalidGopBudget {
                gop_index: budget.gop_index,
                extra_bytes: budget.extra_bytes,
            });
        }
        total_budget = total_budget
            .checked_add(budget.extra_bytes)
            .ok_or(RewriteError::GopBudgetOverflow)?;
    }
    if total_budget > limits.max_gop_expansion_bytes {
        return Err(RewriteError::GopBudgetOverflow);
    }

    let first = rewrite_pass(source, syntax, forced_rows, limits, mode.reborrow())?;
    if first.report.omitted_pictures.is_empty() || budget_by_gop.is_empty() {
        return Ok(first);
    }

    let mut expansion_by_gop = BTreeMap::new();
    for omitted in &first.report.omitted_pictures {
        let picture = &syntax.pictures[omitted.picture_index];
        if expansion_by_gop.contains_key(&picture.gop_index) {
            continue;
        }
        if let Some(&extra_bytes) = budget_by_gop.get(&picture.gop_index) {
            expansion_by_gop.insert(
                picture.gop_index,
                (
                    picture.gop_index,
                    picture.index,
                    picture.range.end,
                    extra_bytes,
                ),
            );
        }
    }
    if expansion_by_gop.is_empty() {
        return Ok(first);
    }

    let mut expansions: Vec<_> = expansion_by_gop.into_values().collect();
    expansions.sort_by_key(|&(_, _, source_insert_at, _)| source_insert_at);
    let added = expansions
        .iter()
        .try_fold(0usize, |total, &(_, _, _, extra_bytes)| {
            total
                .checked_add(extra_bytes)
                .ok_or(RewriteError::GopBudgetOverflow)
        })?;
    if added > limits.max_gop_expansion_bytes {
        return Err(RewriteError::GopBudgetOverflow);
    }
    let total_len = source
        .len()
        .checked_add(added)
        .ok_or(RewriteError::GopBudgetOverflow)?;
    let mut expanded = Vec::new();
    expanded
        .try_reserve_exact(total_len)
        .map_err(|_| RewriteError::GopBudgetOverflow)?;
    let mut cursor = 0usize;
    for &(_, _, source_insert_at, extra_bytes) in &expansions {
        expanded.extend_from_slice(&source[cursor..source_insert_at]);
        expanded.extend(std::iter::repeat_n(0u8, extra_bytes));
        cursor = source_insert_at;
    }
    expanded.extend_from_slice(&source[cursor..]);

    let mut allocation_by_picture: BTreeMap<usize, usize> = expansions
        .iter()
        .map(|&(_, picture_index, _, extra_bytes)| (picture_index, extra_bytes))
        .collect();
    let mut expanded_limits = limits;
    expanded_limits.max_input_bytes = limits.max_input_bytes.saturating_add(added);
    let mut expanded_syntax = parse_syntax_with_limits(&expanded, expanded_limits)?;
    let mut rewritten = rewrite_pass(
        &expanded,
        &expanded_syntax,
        forced_rows,
        expanded_limits,
        mode.reborrow(),
    )?;
    // An expanded anchor can consume almost its entire GOP donation and make
    // a following transition B-picture newly require a few bytes. Move only
    // measured, trailing zero slack from that donor, then replay the complete
    // stream again. One transfer per pass keeps every decision based on the
    // authoritative reconstruction and carrier report from the prior pass.
    for _ in 0..8 {
        if rewritten.report.omitted_pictures.is_empty() {
            break;
        }
        let Some(transfer) = plan_gop_budget_transfer(
            &expanded,
            &expanded_syntax,
            &rewritten.report,
            &allocation_by_picture,
        ) else {
            break;
        };
        move_trailing_gop_budget(&mut expanded, &expanded_syntax, transfer)?;
        *allocation_by_picture
            .get_mut(&transfer.donor_picture)
            .expect("planned donor has an allocation") -= transfer.bytes;
        *allocation_by_picture
            .entry(transfer.recipient_picture)
            .or_default() += transfer.bytes;
        expanded_syntax = parse_syntax_with_limits(&expanded, expanded_limits)?;
        rewritten = rewrite_pass(
            &expanded,
            &expanded_syntax,
            forced_rows,
            expanded_limits,
            mode.reborrow(),
        )?;
    }
    let mut final_expansions: Vec<_> = allocation_by_picture
        .into_iter()
        .filter(|(_, extra_bytes)| *extra_bytes != 0)
        .map(|(picture_index, extra_bytes)| {
            let source_picture = &syntax.pictures[picture_index];
            let expanded_picture = &expanded_syntax.pictures[picture_index];
            GopExpansion {
                gop_index: expanded_picture.gop_index,
                picture_index,
                source_insert_at: source_picture.range.end,
                output_insert_at: expanded_picture.range.end - extra_bytes,
                extra_bytes,
            }
        })
        .collect();
    final_expansions.sort_by_key(|expansion| expansion.source_insert_at);
    rewritten.report.gop_expansions = final_expansions;
    Ok(rewritten)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GopBudgetTransfer {
    donor_picture: usize,
    recipient_picture: usize,
    bytes: usize,
}

fn plan_gop_budget_transfer(
    expanded: &[u8],
    syntax: &StreamSyntax,
    report: &RewriteReport,
    allocation_by_picture: &BTreeMap<usize, usize>,
) -> Option<GopBudgetTransfer> {
    for omitted in &report.omitted_pictures {
        let needed = omitted
            .minimum_encoded_bytes
            .checked_sub(omitted.allocation_bytes)?;
        let recipient = &syntax.pictures[omitted.picture_index];
        for (&donor_picture, &donated) in allocation_by_picture {
            if donor_picture == omitted.picture_index || donated < needed {
                continue;
            }
            let donor = &syntax.pictures[donor_picture];
            if donor.gop_index != recipient.gop_index {
                continue;
            }
            let slack = report
                .carriers
                .iter()
                .filter(|carrier| {
                    carrier.picture_index == donor_picture
                        && carrier.output_range.end == donor.range.end
                })
                .map(|carrier| carrier.output_range.len() - carrier.encoded_bytes)
                .max()
                .unwrap_or(0);
            if slack >= needed
                && expanded[donor.range.end - needed..donor.range.end]
                    .iter()
                    .all(|&byte| byte == 0)
            {
                return Some(GopBudgetTransfer {
                    donor_picture,
                    recipient_picture: omitted.picture_index,
                    bytes: needed,
                });
            }
        }
    }
    None
}

fn move_trailing_gop_budget(
    expanded: &mut Vec<u8>,
    syntax: &StreamSyntax,
    transfer: GopBudgetTransfer,
) -> Result<(), RewriteError> {
    let donor_end = syntax.pictures[transfer.donor_picture].range.end;
    let donor_start = donor_end - transfer.bytes;
    if expanded[donor_start..donor_end]
        .iter()
        .any(|&byte| byte != 0)
    {
        return Err(RewriteError::GopBudgetLayout {
            picture: transfer.donor_picture,
            bytes: transfer.bytes,
        });
    }
    let recipient_end = syntax.pictures[transfer.recipient_picture].range.end;
    expanded.drain(donor_start..donor_end);
    let recipient_end = if recipient_end > donor_end {
        recipient_end - transfer.bytes
    } else {
        recipient_end
    };
    expanded.splice(
        recipient_end..recipient_end,
        std::iter::repeat_n(0, transfer.bytes),
    );
    Ok(())
}

fn rewrite_carrier(
    picture: &PictureSyntax,
    group: &[&SliceSyntax],
    encoded: &EncodedSliceGroup,
    full_picture_fallback: bool,
) -> RewriteCarrier {
    RewriteCarrier {
        picture_index: picture.index,
        display_index: picture.display_index,
        first_mb_row: group.first().expect("non-empty group").mb_row,
        last_mb_row: group.last().expect("non-empty group").mb_row,
        output_range: encoded.range.clone(),
        encoded_bytes: encoded.encoded_bytes,
        full_picture_fallback,
        quantiser_scale_codes: encoded.quantiser_scale_codes.clone(),
        rate_distortion_optimized: encoded.rate_distortion_optimized,
    }
}

struct EncodedSliceGroup {
    range: Range<usize>,
    slices: Vec<Vec<u8>>,
    encoded_bytes: usize,
    reconstruction: FrameBuffer,
    quantiser_scale_codes: Vec<u8>,
    rate_distortion_optimized: bool,
}

fn encode_slice_group(
    picture: &PictureSyntax,
    desired: &FrameBuffer,
    reconstruction: &FrameBuffer,
    references: ReferenceFrames<'_>,
    group: &[&SliceSyntax],
) -> Result<EncodedSliceGroup, RewriteError> {
    let start = group.first().expect("non-empty group").range.start;
    let end = group.last().expect("non-empty group").range.end;
    let allocation = end - start;
    let selected_motions =
        selected_group_motions(picture, desired, reconstruction, references, group)?;
    let mut min_required = usize::MAX;
    for qscale_floor in 1..=31 {
        let mut candidate_reconstruction = reconstruction.clone();
        let mut encoded_group = Vec::with_capacity(group.len());
        let mut quantiser_scale_codes = Vec::with_capacity(group.len());
        let mut encoded_len = 0usize;
        for (slice, selected) in group.iter().zip(&selected_motions) {
            let qscale = slice.quantiser_scale_code.max(qscale_floor);
            let encoded = encode_slice_at_qscale(
                picture,
                desired,
                &mut candidate_reconstruction,
                references,
                slice,
                qscale,
                selected.as_deref(),
            )?;
            encoded_len += encoded.len();
            encoded_group.push(encoded);
            quantiser_scale_codes.push(qscale);
        }
        min_required = min_required.min(encoded_len);
        if encoded_len <= allocation {
            return Ok(EncodedSliceGroup {
                range: start..end,
                slices: encoded_group,
                encoded_bytes: encoded_len,
                reconstruction: candidate_reconstruction,
                quantiser_scale_codes,
                rate_distortion_optimized: false,
            });
        }
    }
    Err(RewriteError::CarrierOverflow {
        picture: picture.index,
        row: group.first().expect("non-empty group").mb_row,
        allocation,
        required: min_required,
    })
}

fn encode_inter_slice_group_rate_distortion(
    picture: &PictureSyntax,
    desired: &FrameBuffer,
    reconstruction: &FrameBuffer,
    references: ReferenceFrames<'_>,
    group: &[&SliceSyntax],
    max_dp_states: usize,
) -> Result<EncodedSliceGroup, RewriteError> {
    // MPEG slice boundaries reset the macroblock/motion predictors used by
    // this writer, so each row's q-scale choice has an independent byte cost
    // and reconstruction error for fixed reference pictures. Enumerate those
    // choices, prune dominated variants, then solve the bounded knapsack
    // (falling back to a deterministic greedy allocator if the state space
    // exceeds `max_dp_states`).
    debug_assert!(matches!(
        picture.picture_coding_type,
        PictureCodingType::Predictive | PictureCodingType::Bidirectional
    ));
    let start = group.first().expect("non-empty group").range.start;
    let end = group.last().expect("non-empty group").range.end;
    let allocation = end - start;
    let selected_motions =
        selected_group_motions(picture, desired, reconstruction, references, group)?;
    let mut variant_rows = Vec::with_capacity(group.len());
    // Reuse a single scratch buffer across all rows and quantiser candidates:
    // each inter-slice encode overwrites only `slice.mb_row` and reads pixels
    // exclusively from `references` and `desired`.
    let mut scratch = reconstruction.clone();
    for (slice, selected) in group.iter().zip(&selected_motions) {
        let mut variants = Vec::with_capacity(usize::from(32 - slice.quantiser_scale_code));
        for qscale in slice.quantiser_scale_code..=31 {
            let encoded = encode_slice_at_qscale(
                picture,
                desired,
                &mut scratch,
                references,
                slice,
                qscale,
                selected.as_deref(),
            )?;
            variants.push(SliceRateVariant {
                quantiser_scale_code: qscale,
                encoded_bytes: encoded.len(),
                distortion: row_squared_error(&scratch, desired, slice.mb_row),
            });
        }
        variant_rows.push(variants);
    }
    let required = variant_rows
        .iter()
        .filter_map(|variants| variants.iter().map(|variant| variant.encoded_bytes).min())
        .sum();
    let quantiser_scale_codes =
        choose_rate_distortion_qscales(&variant_rows, allocation, max_dp_states).ok_or(
            RewriteError::CarrierOverflow {
                picture: picture.index,
                row: group.first().expect("non-empty group").mb_row,
                allocation,
                required,
            },
        )?;
    let mut candidate_reconstruction = reconstruction.clone();
    let mut encoded_group = Vec::with_capacity(group.len());
    let mut encoded_len = 0usize;
    for ((slice, &qscale), selected) in group
        .iter()
        .zip(&quantiser_scale_codes)
        .zip(&selected_motions)
    {
        let encoded = encode_slice_at_qscale(
            picture,
            desired,
            &mut candidate_reconstruction,
            references,
            slice,
            qscale,
            selected.as_deref(),
        )?;
        encoded_len += encoded.len();
        encoded_group.push(encoded);
    }
    debug_assert!(encoded_len <= allocation);
    Ok(EncodedSliceGroup {
        range: start..end,
        slices: encoded_group,
        encoded_bytes: encoded_len,
        reconstruction: candidate_reconstruction,
        quantiser_scale_codes,
        rate_distortion_optimized: true,
    })
}

fn encode_slice_at_qscale(
    picture: &PictureSyntax,
    desired: &FrameBuffer,
    reconstruction: &mut FrameBuffer,
    references: ReferenceFrames<'_>,
    slice: &SliceSyntax,
    qscale: u8,
    selected_motions: Option<&[FrameMotion]>,
) -> Result<Vec<u8>, RewriteError> {
    match picture.picture_coding_type {
        PictureCodingType::Intra => Ok(encode_intra_slice(
            desired,
            IntraSliceParams {
                picture_coding_type: PictureCodingType::Intra,
                width: picture.width,
                height: picture.height,
                chroma_format: picture.chroma_format,
                frame_pred_frame_dct: picture.extension.frame_pred_frame_dct,
                intra_dc_precision: picture.extension.intra_dc_precision,
                intra_vlc_format: picture.extension.intra_vlc_format,
                alternate_scan: picture.extension.alternate_scan,
                q_scale_type: picture.extension.q_scale_type,
                intra_weight: &picture.intra_weight,
            },
            slice.mb_row,
            qscale,
        )?),
        PictureCodingType::Predictive | PictureCodingType::Bidirectional => {
            let motions =
                slice
                    .frame_motions
                    .as_ref()
                    .ok_or(WriterProfileError::UnsupportedMotion {
                        picture: picture.index,
                        row: slice.mb_row,
                    })?;
            Ok(encode_inter_slice_with_selected_motions(
                desired,
                reconstruction,
                references,
                inter_params(picture),
                slice.mb_row,
                qscale,
                selected_motions.unwrap_or(motions),
            )?)
        }
        PictureCodingType::DcIntra => unreachable!("writer profile validated above"),
    }
}

fn selected_group_motions(
    picture: &PictureSyntax,
    desired: &FrameBuffer,
    reconstruction: &FrameBuffer,
    references: ReferenceFrames<'_>,
    group: &[&SliceSyntax],
) -> Result<Vec<Option<Vec<FrameMotion>>>, RewriteError> {
    if picture.picture_coding_type == PictureCodingType::Intra {
        return Ok(vec![None; group.len()]);
    }
    group
        .iter()
        .map(|slice| {
            let motions =
                slice
                    .frame_motions
                    .as_ref()
                    .ok_or(WriterProfileError::UnsupportedMotion {
                        picture: picture.index,
                        row: slice.mb_row,
                    })?;
            Ok(Some(select_inter_slice_motions(
                desired,
                reconstruction,
                references,
                inter_params(picture),
                slice.mb_row,
                motions,
            )?))
        })
        .collect()
}

fn inter_params(picture: &PictureSyntax) -> InterSliceParams<'_> {
    InterSliceParams {
        picture_coding_type: picture.picture_coding_type,
        width: picture.width,
        height: picture.height,
        chroma_format: picture.chroma_format,
        frame_pred_frame_dct: picture.extension.frame_pred_frame_dct,
        q_scale_type: picture.extension.q_scale_type,
        alternate_scan: picture.extension.alternate_scan,
        forward_f_code_horizontal: picture.extension.f_code_fwd_horiz,
        forward_f_code_vertical: picture.extension.f_code_fwd_vert,
        backward_f_code_horizontal: picture.extension.f_code_bwd_horiz,
        backward_f_code_vertical: picture.extension.f_code_bwd_vert,
        non_intra_weight: &picture.non_intra_weight,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SliceRateVariant {
    quantiser_scale_code: u8,
    encoded_bytes: usize,
    distortion: u64,
}

fn prune_pareto_variants(variants: &[SliceRateVariant]) -> Vec<SliceRateVariant> {
    let mut sorted = variants.to_vec();
    sorted.sort_by_key(|v| (v.encoded_bytes, v.distortion, v.quantiser_scale_code));
    let mut pareto: Vec<SliceRateVariant> = Vec::with_capacity(sorted.len());
    for variant in sorted {
        if pareto
            .last()
            .is_some_and(|prev| variant.distortion >= prev.distortion)
        {
            continue;
        }
        pareto.push(variant);
    }
    pareto
}

fn choose_rate_distortion_qscales(
    variant_rows: &[Vec<SliceRateVariant>],
    allocation: usize,
    max_dp_states: usize,
) -> Option<Vec<u8>> {
    if variant_rows.is_empty() {
        return Some(Vec::new());
    }
    let mut pruned_rows = Vec::with_capacity(variant_rows.len());
    let mut base_bytes = 0usize;
    let mut max_useful_extra = 0usize;
    for variants in variant_rows {
        let pareto = prune_pareto_variants(variants);
        let min_bytes = pareto.first()?.encoded_bytes;
        let max_bytes = pareto.last()?.encoded_bytes;
        base_bytes = base_bytes.checked_add(min_bytes)?;
        max_useful_extra = max_useful_extra.saturating_add(max_bytes - min_bytes);
        let shifted: Vec<_> = pareto
            .into_iter()
            .map(|v| SliceRateVariant {
                quantiser_scale_code: v.quantiser_scale_code,
                encoded_bytes: v.encoded_bytes - min_bytes,
                distortion: v.distortion,
            })
            .collect();
        pruned_rows.push(shifted);
    }
    let remaining_budget = allocation.checked_sub(base_bytes)?;
    if remaining_budget == 0 {
        return Some(
            pruned_rows
                .iter()
                .map(|row| row[0].quantiser_scale_code)
                .collect(),
        );
    }
    if max_useful_extra <= remaining_budget {
        return Some(
            pruned_rows
                .iter()
                .map(|row| row.last().expect("non-empty pareto").quantiser_scale_code)
                .collect(),
        );
    }

    let dp_capacity = remaining_budget.min(max_useful_extra);
    let stride = dp_capacity.checked_add(1);
    let total_states = stride.and_then(|s| pruned_rows.len().checked_mul(s));
    if let (Some(stride), Some(total_states)) = (stride, total_states) {
        if total_states <= max_dp_states {
            if let Some(qscales) =
                choose_rate_distortion_qscales_dp(&pruned_rows, stride, total_states)
            {
                return Some(qscales);
            }
        }
    }
    Some(choose_rate_distortion_qscales_greedy(
        &pruned_rows,
        remaining_budget,
    ))
}

fn choose_rate_distortion_qscales_dp(
    pruned_rows: &[Vec<SliceRateVariant>],
    stride: usize,
    total_states: usize,
) -> Option<Vec<u8>> {
    let mut prev_dist = Vec::new();
    prev_dist.try_reserve_exact(stride).ok()?;
    prev_dist.resize(stride, u64::MAX);
    prev_dist[0] = 0;

    let mut curr_dist = Vec::new();
    curr_dist.try_reserve_exact(stride).ok()?;
    curr_dist.resize(stride, u64::MAX);

    // Compact 1-byte choice table (variant index `0..=31`, `u8::MAX` = unreachable).
    let mut choices = Vec::new();
    choices.try_reserve_exact(total_states).ok()?;
    choices.resize(total_states, u8::MAX);

    let mut reachable_max = 0usize;
    let max_cap = stride - 1;
    for (row_idx, variants) in pruned_rows.iter().enumerate() {
        let row_offset = row_idx * stride;
        curr_dist.fill(u64::MAX);
        let mut next_reachable_max = 0usize;
        for (prev_bytes, &prev_d) in prev_dist[..=reachable_max].iter().enumerate() {
            if prev_d == u64::MAX {
                continue;
            }
            for (var_idx, variant) in variants.iter().enumerate() {
                let bytes = prev_bytes + variant.encoded_bytes;
                if bytes > max_cap {
                    break;
                }
                let dist = prev_d.saturating_add(variant.distortion);
                if dist < curr_dist[bytes] {
                    curr_dist[bytes] = dist;
                    choices[row_offset + bytes] = var_idx as u8;
                    if bytes > next_reachable_max {
                        next_reachable_max = bytes;
                    }
                }
            }
        }
        reachable_max = next_reachable_max;
        std::mem::swap(&mut prev_dist, &mut curr_dist);
    }

    let (mut bytes, _) = prev_dist[..=reachable_max]
        .iter()
        .enumerate()
        .filter(|&(_, &dist)| dist != u64::MAX)
        .min_by_key(|&(bytes, &dist)| (dist, bytes))?;

    let mut qscales = vec![0u8; pruned_rows.len()];
    for row_idx in (0..pruned_rows.len()).rev() {
        let var_idx = usize::from(choices[row_idx * stride + bytes]);
        let variant = pruned_rows[row_idx].get(var_idx)?;
        qscales[row_idx] = variant.quantiser_scale_code;
        bytes -= variant.encoded_bytes;
    }
    Some(qscales)
}

/// Deterministic bounded-memory fallback when the exact knapsack state space
/// exceeds `Limits::max_dp_states`. Starts from the minimum-byte variant for
/// every row (guaranteed to fit) and greedily upgrades the row offering the
/// highest marginal distortion reduction per extra byte.
fn choose_rate_distortion_qscales_greedy(
    pruned_rows: &[Vec<SliceRateVariant>],
    mut remaining_budget: usize,
) -> Vec<u8> {
    let mut chosen = vec![0usize; pruned_rows.len()];
    loop {
        let mut best: Option<(usize, usize, u64, usize)> = None;
        for (row_idx, variants) in pruned_rows.iter().enumerate() {
            let cur_idx = chosen[row_idx];
            let current = variants[cur_idx];
            for (next_idx, next) in variants.iter().enumerate().skip(cur_idx + 1) {
                let cost = next.encoded_bytes - current.encoded_bytes;
                if cost > remaining_budget || cost == 0 {
                    continue;
                }
                let gain = current.distortion.saturating_sub(next.distortion);
                if gain == 0 {
                    continue;
                }
                let better = match best {
                    None => true,
                    Some((_, _, best_gain, best_cost)) => {
                        u128::from(gain) * u128::from(best_cost as u64)
                            > u128::from(best_gain) * u128::from(cost as u64)
                    }
                };
                if better {
                    best = Some((row_idx, next_idx, gain, cost));
                }
            }
        }
        let Some((row_idx, next_idx, _, cost)) = best else {
            break;
        };
        chosen[row_idx] = next_idx;
        remaining_budget -= cost;
    }
    pruned_rows
        .iter()
        .zip(chosen)
        .map(|(variants, idx)| variants[idx].quantiser_scale_code)
        .collect()
}

fn row_squared_error(actual: &FrameBuffer, desired: &FrameBuffer, mb_row: usize) -> u64 {
    let mut sum = 0u64;
    for (actual, desired, start, height) in [
        (&actual.y, &desired.y, mb_row * 16, 16),
        (&actual.cb, &desired.cb, mb_row * 8, 8),
        (&actual.cr, &desired.cr, mb_row * 8, 8),
    ] {
        let end = (start + height).min(actual.height());
        for y in start..end {
            for x in 0..actual.width() {
                let difference = i32::from(actual.get(x, y).expect("validated geometry"))
                    - i32::from(desired.get(x, y).expect("validated geometry"));
                sum += u64::try_from(difference * difference).expect("square is non-negative");
            }
        }
    }
    sum
}

fn apply_encoded_group(output: &mut [u8], encoded: &EncodedSliceGroup) {
    output[encoded.range.clone()].fill(0);
    let mut cursor = encoded.range.start;
    for slice in &encoded.slices {
        output[cursor..cursor + slice.len()].copy_from_slice(slice);
        cursor += slice.len();
    }
}

fn first_frame_difference(
    encoder: &FrameBuffer,
    decoder: &FrameBuffer,
) -> Option<(&'static str, usize, usize, u8, u8)> {
    for (name, left, right) in [
        ("Y", &encoder.y, &decoder.y),
        ("Cb", &encoder.cb, &decoder.cb),
        ("Cr", &encoder.cr, &decoder.cr),
    ] {
        for (offset, (&left_sample, &right_sample)) in
            left.samples().iter().zip(right.samples()).enumerate()
        {
            if left_sample != right_sample {
                return Some((
                    name,
                    offset % left.width(),
                    offset / left.width(),
                    left_sample,
                    right_sample,
                ));
            }
        }
    }
    None
}

fn intra_params(picture: &PictureSyntax) -> IntraPictureParams {
    IntraPictureParams::new(
        picture.width,
        picture.height,
        picture.chroma_format,
        picture.extension.frame_pred_frame_dct,
        picture.extension.intra_dc_precision,
        picture.extension.intra_vlc_format,
        picture.extension.alternate_scan,
        picture.extension.q_scale_type,
        picture.progressive_sequence,
    )
}

fn quantiser_matrices(picture: &PictureSyntax) -> QuantiserMatrixState {
    QuantiserMatrixState {
        intra_luma: picture.intra_weight,
        non_intra_luma: picture.non_intra_weight,
        intra_chroma: picture.intra_chroma_weight,
        non_intra_chroma: picture.non_intra_chroma_weight,
    }
}

fn prediction_params(picture: &PictureSyntax) -> PicturePredictionParams {
    PicturePredictionParams {
        geometry: intra_params(picture),
        picture_coding_type: picture.picture_coding_type,
        f_code_fwd_horiz: picture.extension.f_code_fwd_horiz,
        f_code_fwd_vert: picture.extension.f_code_fwd_vert,
        f_code_bwd_horiz: picture.extension.f_code_bwd_horiz,
        f_code_bwd_vert: picture.extension.f_code_bwd_vert,
        concealment_motion_vectors: picture.extension.concealment_motion_vectors,
        top_field_first: picture.extension.top_field_first,
    }
}

fn row_differs(actual: &FrameBuffer, desired: &FrameBuffer, mb_row: usize) -> bool {
    if actual.width != desired.width
        || actual.height != desired.height
        || actual.chroma_format != desired.chroma_format
    {
        return true;
    }
    let y_start = mb_row * 16;
    let y_end = (y_start + 16).min(actual.height);
    if y_start < y_end && plane_rows_differ(&actual.y, &desired.y, y_start, y_end) {
        return true;
    }
    let c_start = mb_row * 8;
    let c_end = (c_start + 8).min(actual.cb.height());
    c_start < c_end
        && (plane_rows_differ(&actual.cb, &desired.cb, c_start, c_end)
            || plane_rows_differ(&actual.cr, &desired.cr, c_start, c_end))
}

fn plane_rows_differ(
    actual: &crate::Plane,
    desired: &crate::Plane,
    start: usize,
    end: usize,
) -> bool {
    if actual.width() != desired.width() || actual.height() != desired.height() {
        return true;
    }
    let range = start * actual.width()..end * actual.width();
    actual.samples()[range.clone()] != desired.samples()[range]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{decode, parse_syntax};
    use oxideav_mpeg12video::frame_assembly::IntraPictureParams;
    use oxideav_mpeg12video::inter_encoder::{encode_i_p_b, encode_i_then_p, encode_i_then_p_copy};
    use oxideav_mpeg12video::sequence_extension::ChromaFormat;

    fn params() -> IntraPictureParams {
        IntraPictureParams::new(
            32,
            16,
            ChromaFormat::Yuv420,
            true,
            0,
            false,
            false,
            false,
            true,
        )
    }

    fn frame(seed: usize) -> FrameBuffer {
        let mut frame = FrameBuffer::new(32, 16, ChromaFormat::Yuv420);
        for y in 0..16 {
            for x in 0..32 {
                frame
                    .y
                    .put_sample(x, y, ((x * 13 + y * 7 + seed) & 0xff) as u8);
            }
        }
        for y in 0..8 {
            for x in 0..16 {
                frame.cb.put_sample(x, y, (96 + seed) as u8);
                frame.cr.put_sample(x, y, (160 - seed) as u8);
            }
        }
        frame
    }

    #[test]
    fn rate_distortion_solver_spends_bytes_on_the_more_visible_row() {
        let variants = vec![
            vec![
                SliceRateVariant {
                    quantiser_scale_code: 3,
                    encoded_bytes: 6,
                    distortion: 0,
                },
                SliceRateVariant {
                    quantiser_scale_code: 8,
                    encoded_bytes: 4,
                    distortion: 3,
                },
            ],
            vec![
                SliceRateVariant {
                    quantiser_scale_code: 2,
                    encoded_bytes: 6,
                    distortion: 0,
                },
                SliceRateVariant {
                    quantiser_scale_code: 9,
                    encoded_bytes: 4,
                    distortion: 4,
                },
            ],
        ];
        assert_eq!(
            choose_rate_distortion_qscales(&variants, 10, 1_000),
            Some(vec![8, 2])
        );
        assert_eq!(
            choose_rate_distortion_qscales(&variants, 8, 1_000),
            Some(vec![8, 9])
        );
        assert_eq!(choose_rate_distortion_qscales(&variants, 7, 1_000), None);
    }

    #[test]
    fn rate_distortion_solver_falls_back_deterministically_when_state_cap_exceeded() {
        let variants = vec![
            vec![
                SliceRateVariant {
                    quantiser_scale_code: 3,
                    encoded_bytes: 100,
                    distortion: 0,
                },
                SliceRateVariant {
                    quantiser_scale_code: 8,
                    encoded_bytes: 10,
                    distortion: 90,
                },
            ],
            vec![
                SliceRateVariant {
                    quantiser_scale_code: 2,
                    encoded_bytes: 100,
                    distortion: 0,
                },
                SliceRateVariant {
                    quantiser_scale_code: 9,
                    encoded_bytes: 10,
                    distortion: 200,
                },
            ],
        ];
        // State cap of 1 forces the bounded greedy fallback, which still fits
        // within 110 bytes and prioritizes row 1 (higher distortion reduction).
        assert_eq!(
            choose_rate_distortion_qscales(&variants, 110, 1),
            Some(vec![8, 2])
        );
        // Huge allocation with tiny variant spread never allocates O(allocation).
        assert_eq!(
            choose_rate_distortion_qscales(&variants, usize::MAX / 2, 16),
            Some(vec![3, 2])
        );
    }

    #[test]
    fn no_op_rewrite_is_byte_exact() {
        let stream = encode_i_then_p_copy(&frame(0), params(), 8).unwrap();
        let desired: Vec<_> = decode(&stream)
            .unwrap()
            .into_iter()
            .map(|decoded| decoded.frame)
            .collect();
        let rewritten = rewrite_display_frames(&stream, &desired).unwrap();
        assert_eq!(rewritten.bytes, stream);
        assert_eq!(rewritten.report.rewritten_slices, 0);
        assert!(rewritten.report.carriers.is_empty());
        assert_eq!(rewritten.report.changed_bytes, 0);
    }

    #[test]
    fn unfit_picture_is_retained_and_reported() {
        let stream = encode_i_then_p_copy(&frame(0), params(), 8).unwrap();
        let mut desired: Vec<_> = decode(&stream)
            .unwrap()
            .into_iter()
            .map(|decoded| decoded.frame)
            .collect();
        for y in 0..16 {
            for x in 0..32 {
                desired[1]
                    .y
                    .put_sample(x, y, if (x + y) % 2 == 0 { 16 } else { 235 });
            }
        }

        let rewritten = rewrite_display_frames(&stream, &desired).unwrap();
        assert_eq!(rewritten.bytes, stream);
        assert_eq!(rewritten.report.rewritten_pictures, 0);
        assert_eq!(rewritten.report.omitted_pictures.len(), 1);
        let omitted = &rewritten.report.omitted_pictures[0];
        assert_eq!(omitted.picture_index, 1);
        assert!(omitted.minimum_encoded_bytes > omitted.allocation_bytes);
    }

    #[test]
    fn gop_budget_retries_an_unfit_picture_without_changing_picture_structure() {
        let stream = encode_i_then_p_copy(&frame(0), params(), 8).unwrap();
        let syntax = parse_syntax(&stream).unwrap();
        let mut desired: Vec<_> = decode(&stream)
            .unwrap()
            .into_iter()
            .map(|decoded| decoded.frame)
            .collect();
        for y in 0..16 {
            for x in 0..32 {
                desired[1]
                    .y
                    .put_sample(x, y, if (x + y) % 2 == 0 { 16 } else { 235 });
            }
        }
        let fixed = rewrite_display_frames(&stream, &desired).unwrap();
        let omitted = &fixed.report.omitted_pictures[0];
        let extra_bytes = omitted.minimum_encoded_bytes - omitted.allocation_bytes;
        let rewritten = rewrite_display_frames_with_gop_budgets(
            &stream,
            &syntax,
            &desired,
            &[],
            &[GopBudget {
                gop_index: syntax.pictures[omitted.picture_index].gop_index,
                extra_bytes,
            }],
        )
        .unwrap();

        assert_eq!(rewritten.bytes.len(), stream.len() + extra_bytes);
        assert!(rewritten.report.omitted_pictures.is_empty());
        assert_eq!(rewritten.report.gop_expansions.len(), 1);
        assert_eq!(
            rewritten.report.gop_expansions[0].source_insert_at,
            syntax.pictures[1].range.end
        );
        assert_eq!(
            rewritten.report.gop_expansions[0].output_insert_at,
            syntax.pictures[1].range.end
        );
        assert_eq!(parse_syntax(&rewritten.bytes).unwrap().pictures.len(), 2);
        assert_eq!(decode(&rewritten.bytes).unwrap().len(), 2);
    }

    #[test]
    fn gop_budget_rejects_usize_max_zero_and_duplicate_entries() {
        let stream = encode_i_then_p_copy(&frame(0), params(), 8).unwrap();
        let syntax = parse_syntax(&stream).unwrap();
        let desired: Vec<_> = decode(&stream)
            .unwrap()
            .into_iter()
            .map(|decoded| decoded.frame)
            .collect();

        assert!(matches!(
            rewrite_display_frames_with_gop_budgets(
                &stream,
                &syntax,
                &desired,
                &[],
                &[GopBudget {
                    gop_index: 0,
                    extra_bytes: usize::MAX,
                }],
            ),
            Err(RewriteError::GopBudgetOverflow)
        ));
        assert!(matches!(
            rewrite_display_frames_with_gop_budgets(
                &stream,
                &syntax,
                &desired,
                &[],
                &[GopBudget {
                    gop_index: 0,
                    extra_bytes: 0,
                }],
            ),
            Err(RewriteError::InvalidGopBudget {
                gop_index: 0,
                extra_bytes: 0
            })
        ));
        assert!(matches!(
            rewrite_display_frames_with_gop_budgets(
                &stream,
                &syntax,
                &desired,
                &[],
                &[
                    GopBudget {
                        gop_index: 0,
                        extra_bytes: 8,
                    },
                    GopBudget {
                        gop_index: 0,
                        extra_bytes: 16,
                    },
                ],
            ),
            Err(RewriteError::InvalidGopBudget {
                gop_index: 0,
                extra_bytes: 16
            })
        ));
    }

    #[test]
    fn stale_or_short_source_buffer_returns_invalid_syntax_error() {
        let stream = encode_i_then_p_copy(&frame(0), params(), 8).unwrap();
        let syntax = parse_syntax(&stream).unwrap();
        let desired: Vec<_> = decode(&stream)
            .unwrap()
            .into_iter()
            .map(|decoded| decoded.frame)
            .collect();

        assert!(matches!(
            rewrite_display_frames_with_syntax(&stream[..stream.len() / 2], &syntax, &desired),
            Err(RewriteError::InvalidSyntax { .. })
        ));
        let mut modified = stream.clone();
        modified[0] ^= 0xff;
        assert!(matches!(
            rewrite_display_frames_with_syntax(&modified, &syntax, &desired),
            Err(RewriteError::InvalidSyntax { .. })
        ));
    }

    #[test]
    fn gop_budget_slack_moves_between_pictures_without_changing_stream_length() {
        let mut stream = encode_i_then_p_copy(&frame(0), params(), 8).unwrap();
        let syntax = parse_syntax(&stream).unwrap();
        let donor_end = syntax.pictures[1].range.end;
        stream.splice(donor_end..donor_end, std::iter::repeat_n(0, 10));
        let expanded_syntax = parse_syntax(&stream).unwrap();
        let donor = &expanded_syntax.pictures[1];
        let report = RewriteReport {
            pictures: 2,
            rewritten_pictures: 1,
            rewritten_slices: 1,
            full_picture_fallbacks: 0,
            carrier_bytes: 10,
            encoded_bytes: 7,
            changed_bytes: 0,
            omitted_pictures: vec![OmittedPicture {
                picture_index: 0,
                display_index: 0,
                allocation_bytes: 1,
                minimum_encoded_bytes: 4,
            }],
            gop_expansions: Vec::new(),
            carriers: vec![RewriteCarrier {
                picture_index: 1,
                display_index: 1,
                first_mb_row: 0,
                last_mb_row: 0,
                output_range: donor.range.end - 10..donor.range.end,
                encoded_bytes: 7,
                full_picture_fallback: false,
                quantiser_scale_codes: vec![31],
                rate_distortion_optimized: false,
            }],
        };
        let allocations = BTreeMap::from([(1, 10)]);
        let transfer =
            plan_gop_budget_transfer(&stream, &expanded_syntax, &report, &allocations).unwrap();
        assert_eq!(transfer.bytes, 3);
        let length = stream.len();
        let recipient_end = expanded_syntax.pictures[0].range.end;
        move_trailing_gop_budget(&mut stream, &expanded_syntax, transfer).unwrap();
        let redistributed = parse_syntax(&stream).unwrap();
        assert_eq!(stream.len(), length);
        assert_eq!(redistributed.pictures[0].range.end, recipient_end + 3);
        assert_eq!(decode(&stream).unwrap().len(), 2);
        assert_eq!(syntax.pictures.len(), redistributed.pictures.len());
    }

    #[test]
    fn predictive_edit_stays_decodable_and_inside_one_slice() {
        let stream = encode_i_then_p(&frame(0), &frame(19), params(), 3, 2).unwrap();
        let mut desired: Vec<_> = decode(&stream)
            .unwrap()
            .into_iter()
            .map(|decoded| decoded.frame)
            .collect();
        for y in 10..14 {
            for x in 10..22 {
                desired[1].y.put_sample(x, y, 235);
            }
        }
        let rewritten = rewrite_display_frames(&stream, &desired).unwrap();
        assert_eq!(rewritten.bytes.len(), stream.len());
        assert_eq!(rewritten.report.rewritten_slices, 1);
        assert_eq!(rewritten.report.carriers.len(), 1);
        assert_eq!(rewritten.report.carriers[0].quantiser_scale_codes.len(), 1);
        assert!(!rewritten.report.carriers[0].rate_distortion_optimized);
        assert!(rewritten.report.changed_bytes > 0);
        assert_eq!(decode(&rewritten.bytes).unwrap().len(), 2);
    }

    #[test]
    fn bidirectional_edit_stays_decodable() {
        let stream = encode_i_p_b(&frame(0), &frame(9), &frame(18), params(), 8, 3, 2).unwrap();
        let mut desired: Vec<_> = decode(&stream)
            .unwrap()
            .into_iter()
            .map(|decoded| decoded.frame)
            .collect();
        for y in 8..15 {
            for x in 5..27 {
                let sample = desired[1].y.get(x, y).unwrap().saturating_add(17);
                desired[1].y.put_sample(x, y, sample);
            }
        }
        let rewritten = rewrite_display_frames(&stream, &desired).unwrap();
        let decoded = decode(&rewritten.bytes).unwrap();
        assert_eq!(decoded.len(), 3);
        assert_eq!(rewritten.report.rewritten_slices, 1);
        assert_eq!(rewritten.report.carriers.len(), 1);
        assert_eq!(rewritten.report.carriers[0].quantiser_scale_codes.len(), 1);
        assert!(!rewritten.report.carriers[0].rate_distortion_optimized);
        assert!(rewritten.report.changed_bytes > 0);
        assert_eq!(rewritten.bytes.len(), stream.len());
    }
}
