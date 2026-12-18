use std::collections::BTreeSet;

use oxideav_mpeg12video::frame_assembly::{decode_intra_picture_with_matrices, IntraPictureParams};
use oxideav_mpeg12video::inter_reconstruction::ReferenceFrames;
use oxideav_mpeg12video::picture_header::{PictureCodingType, PictureStructure};
use oxideav_mpeg12video::picture_reconstruction::{
    decode_inter_picture_with_matrices, PicturePredictionParams,
};
use oxideav_mpeg12video::quant_matrix_extension::QuantiserMatrixState;

use crate::inter_slice::{encode_inter_slice_with_selected_motions, select_inter_slice_motions};
use crate::{
    encode_intra_slice, parse_syntax, EncodeError, FrameBuffer, FrameMotion, InterSliceParams,
    IntraSliceParams, StreamSyntax, SyntaxError,
};

#[derive(Debug, thiserror::Error)]
pub enum RewriteError {
    #[error(transparent)]
    Syntax(#[from] SyntaxError),
    #[error(transparent)]
    Encode(#[from] EncodeError),
    #[error("MPEG-2 picture {picture} {stage} reconstruction failed: {source}")]
    Picture {
        picture: usize,
        stage: &'static str,
        source: oxideav_mpeg12video::Error,
    },
    #[error("target has {actual} frames; source has {expected}")]
    FrameCount { actual: usize, expected: usize },
    #[error("MPEG-2 GOP rewrite budget exceeds the addressable stream size")]
    GopBudgetOverflow,
    #[error(
        "MPEG-2 GOP budget donor picture {picture} does not end in {bytes} zero stuffing bytes"
    )]
    GopBudgetLayout { picture: usize, bytes: usize },
    #[error("picture {picture} maps to missing display frame {display}")]
    DisplayMap { picture: usize, display: u64 },
    #[error("picture {picture} is outside the progressive frame-picture writer profile")]
    UnsupportedPicture { picture: usize },
    #[error("picture {picture} slice row {row} has no frame-motion expansion")]
    UnsupportedMotion { picture: usize, row: usize },
    #[error(
        "picture {picture} row {row} needs at least {required} bytes, exceeding its {allocation}-byte retail carrier"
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
pub struct RewriteReport {
    pub pictures: usize,
    pub rewritten_pictures: usize,
    pub rewritten_slices: usize,
    pub full_picture_fallbacks: usize,
    pub carrier_bytes: usize,
    pub encoded_bytes: usize,
    pub changed_bytes: usize,
    /// Pictures retained byte-for-byte because no legal rewrite fit their
    /// fixed retail carrier, in coded order. These are explicit quality
    /// omissions, not silent rewrite successes.
    pub omitted_pictures: Vec<OmittedPicture>,
    /// Retail GOP padding made available to particular coded pictures before
    /// the final rewrite pass. The elementary stream grows by these amounts;
    /// a container writer must consume an equal amount of system-layer
    /// padding from the corresponding GOPs.
    pub gop_expansions: Vec<GopExpansion>,
    /// Exact source-stream carriers overwritten by the rewrite, in coded order.
    ///
    /// A container patcher must apply every entry. In particular, the ledger
    /// includes prediction-closure rows which were not in the caller's initial
    /// subtitle selection and whole-picture fallbacks whose narrow bands could
    /// not fit their retail allocations.
    pub carriers: Vec<RewriteCarrier>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GopBudget {
    pub gop_index: usize,
    pub extra_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GopExpansion {
    pub gop_index: usize,
    pub picture_index: usize,
    pub insert_at: usize,
    pub extra_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OmittedPicture {
    pub picture_index: usize,
    pub display_index: usize,
    pub allocation_bytes: usize,
    pub minimum_encoded_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RewriteCarrier {
    pub picture_index: usize,
    pub display_index: usize,
    pub first_mb_row: usize,
    pub last_mb_row: usize,
    pub source_range: std::ops::Range<usize>,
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
/// retail motion with legal zero/one-direction alternatives, which prevents a
/// future subtitled B-picture anchor leaking into a clean transition frame.
pub fn rewrite_display_frames(
    source: &[u8],
    desired_display_frames: &[FrameBuffer],
) -> Result<RewrittenStream, RewriteError> {
    let syntax = parse_syntax(source)?;
    rewrite_display_frames_with_syntax(source, &syntax, desired_display_frames)
}

/// Rewrite with a syntax tree already obtained from [`parse_syntax`].
/// This avoids repeating the full coefficient and motion-vector walk in
/// tools that also need picture metadata to construct their target frames.
pub fn rewrite_display_frames_with_syntax(
    source: &[u8],
    syntax: &StreamSyntax,
    desired_display_frames: &[FrameBuffer],
) -> Result<RewrittenStream, RewriteError> {
    rewrite_display_frames_with_forced_rows(source, syntax, desired_display_frames, &[])
}

/// Rewrite desired differences plus caller-selected carrier rows. Forced rows
/// let a sparse edit borrow the complete byte budget of a logical slice band;
/// rows whose desired pixels equal retail are still encoded toward retail.
pub fn rewrite_display_frames_with_forced_rows(
    source: &[u8],
    syntax: &StreamSyntax,
    desired_display_frames: &[FrameBuffer],
    forced_rows: &[ForcedSliceRow],
) -> Result<RewrittenStream, RewriteError> {
    if desired_display_frames.len() != syntax.pictures.len() {
        return Err(RewriteError::FrameCount {
            actual: desired_display_frames.len(),
            expected: syntax.pictures.len(),
        });
    }
    let mut output = source.to_vec();
    let mut forward_anchor: Option<FrameBuffer> = None;
    let mut backward_anchor: Option<FrameBuffer> = None;
    let mut rewritten_pictures = 0usize;
    let mut rewritten_slices = 0usize;
    let mut full_picture_fallbacks = 0usize;
    let mut carrier_bytes = 0usize;
    let mut encoded_bytes = 0usize;
    let mut carriers = Vec::new();
    let mut omitted_pictures = Vec::new();
    let forced_rows: BTreeSet<_> = forced_rows.iter().copied().collect();

    for picture in &syntax.pictures {
        if picture.extension.picture_structure != PictureStructure::Frame
            || !picture.extension.frame_pred_frame_dct
        {
            return Err(RewriteError::UnsupportedPicture {
                picture: picture.index,
            });
        }
        let desired =
            desired_display_frames
                .get(picture.display_index)
                .ok_or(RewriteError::DisplayMap {
                    picture: picture.index,
                    display: picture.display_index as u64,
                })?;
        let params = intra_params(picture);
        let matrices = quantiser_matrices(picture);
        let picture_bytes = &output[picture.decode_range.clone()];
        let references = match picture.picture_coding_type {
            PictureCodingType::Intra => ReferenceFrames {
                forward: None,
                backward: None,
            },
            PictureCodingType::Predictive => {
                ReferenceFrames::forward_only(backward_anchor.as_ref().ok_or(
                    RewriteError::MissingForwardReference {
                        picture: picture.index,
                    },
                )?)
            }
            PictureCodingType::Bidirectional => ReferenceFrames::bidirectional(
                forward_anchor
                    .as_ref()
                    .ok_or(RewriteError::MissingBidirectionalReferences {
                        picture: picture.index,
                    })?,
                backward_anchor
                    .as_ref()
                    .ok_or(RewriteError::MissingBidirectionalReferences {
                        picture: picture.index,
                    })?,
            ),
            PictureCodingType::DcIntra => {
                return Err(RewriteError::UnsupportedPicture {
                    picture: picture.index,
                });
            }
        };
        let mut reconstruction = match picture.picture_coding_type {
            PictureCodingType::Intra => {
                decode_intra_picture_with_matrices(picture_bytes, params, &matrices)
                    .map_err(|source| RewriteError::Picture {
                        picture: picture.index,
                        stage: "source",
                        source,
                    })?
                    .0
            }
            PictureCodingType::Predictive | PictureCodingType::Bidirectional => {
                decode_inter_picture_with_matrices(
                    picture_bytes,
                    prediction_params(picture),
                    references,
                    &matrices,
                )
                .map_err(|source| RewriteError::Picture {
                    picture: picture.index,
                    stage: "source",
                    source,
                })?
                .0
            }
            PictureCodingType::DcIntra => unreachable!("picture type was rejected above"),
        };
        let rows: Vec<_> = picture
            .slices
            .iter()
            .filter(|slice| {
                forced_rows.contains(&ForcedSliceRow {
                    display_index: picture.display_index,
                    mb_row: slice.mb_row,
                }) || row_differs(&reconstruction, desired, slice.mb_row)
            })
            .collect();
        if !rows.is_empty() {
            rewritten_pictures += 1;
        }
        let mut groups: Vec<Vec<&crate::SliceSyntax>> = Vec::new();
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
            match encode_slice_group(picture, desired, &reconstruction, references, group) {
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
                        desired,
                        &reconstruction,
                        references,
                        &all_slices,
                    )
                }
                PictureCodingType::Intra => {
                    encode_slice_group(picture, desired, &reconstruction, references, &all_slices)
                }
                PictureCodingType::DcIntra => unreachable!("picture type was rejected above"),
            };
            let encoded = match encoded {
                Ok(encoded) => Some(encoded),
                Err(RewriteError::CarrierOverflow {
                    allocation,
                    required,
                    ..
                }) => {
                    // The retail bytes are the only representation guaranteed
                    // to fit a fixed carrier this small. Keep them and carry
                    // their exact reconstruction forward, making the one-frame
                    // quality omission explicit in the report. This is the
                    // bounded failure mode described alongside the compressed-
                    // domain drift correction of Meng and Chang, ICIP 1998,
                    // equations (8) and (9): when the correction residual cannot
                    // be represented in the available channel, propagate the
                    // actual decoded state into the following correction.
                    rewritten_pictures -= 1;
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

        let replay_bytes = &output[picture.decode_range.clone()];
        let replay = match picture.picture_coding_type {
            PictureCodingType::Intra => {
                decode_intra_picture_with_matrices(replay_bytes, params, &matrices)
                    .map_err(|source| RewriteError::Picture {
                        picture: picture.index,
                        stage: "rewritten",
                        source,
                    })?
                    .0
            }
            PictureCodingType::Predictive | PictureCodingType::Bidirectional => {
                decode_inter_picture_with_matrices(
                    replay_bytes,
                    prediction_params(picture),
                    references,
                    &matrices,
                )
                .map_err(|source| RewriteError::Picture {
                    picture: picture.index,
                    stage: "rewritten",
                    source,
                })?
                .0
            }
            PictureCodingType::DcIntra => unreachable!("picture type was rejected above"),
        };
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

        match picture.picture_coding_type {
            PictureCodingType::Intra | PictureCodingType::Predictive => {
                forward_anchor = backward_anchor.take();
                backward_anchor = Some(replay);
            }
            PictureCodingType::Bidirectional => {}
            PictureCodingType::DcIntra => unreachable!("picture type was rejected above"),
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

/// Retry fixed-picture overflows against the unused byte budget of their GOP.
///
/// The first pass deliberately uses the retail picture boundaries. For every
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
    let first = rewrite_display_frames_with_forced_rows(
        source,
        syntax,
        desired_display_frames,
        forced_rows,
    )?;
    if first.report.omitted_pictures.is_empty() || budgets.is_empty() {
        return Ok(first);
    }

    let budget_by_gop: std::collections::BTreeMap<_, _> = budgets
        .iter()
        .filter(|budget| budget.extra_bytes != 0)
        .map(|budget| (budget.gop_index, budget.extra_bytes))
        .collect();
    let mut expansion_by_gop = std::collections::BTreeMap::new();
    for omitted in &first.report.omitted_pictures {
        let picture = &syntax.pictures[omitted.picture_index];
        if expansion_by_gop.contains_key(&picture.gop_index) {
            continue;
        }
        if let Some(&extra_bytes) = budget_by_gop.get(&picture.gop_index) {
            expansion_by_gop.insert(
                picture.gop_index,
                GopExpansion {
                    gop_index: picture.gop_index,
                    picture_index: picture.index,
                    insert_at: picture.range.end,
                    extra_bytes,
                },
            );
        }
    }
    if expansion_by_gop.is_empty() {
        return Ok(first);
    }

    let mut expansions: Vec<_> = expansion_by_gop.into_values().collect();
    expansions.sort_by_key(|expansion| expansion.insert_at);
    let added = expansions.iter().try_fold(0usize, |total, expansion| {
        total
            .checked_add(expansion.extra_bytes)
            .ok_or(RewriteError::GopBudgetOverflow)
    })?;
    let mut expanded = Vec::with_capacity(source.len().saturating_add(added));
    let mut cursor = 0usize;
    for expansion in &expansions {
        expanded.extend_from_slice(&source[cursor..expansion.insert_at]);
        expanded.resize(expanded.len() + expansion.extra_bytes, 0);
        cursor = expansion.insert_at;
    }
    expanded.extend_from_slice(&source[cursor..]);

    let mut allocation_by_picture: std::collections::BTreeMap<_, _> = expansions
        .iter()
        .map(|expansion| (expansion.picture_index, expansion.extra_bytes))
        .collect();
    let mut expanded_syntax = parse_syntax(&expanded)?;
    let mut rewritten = rewrite_display_frames_with_forced_rows(
        &expanded,
        &expanded_syntax,
        desired_display_frames,
        forced_rows,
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
        expanded_syntax = parse_syntax(&expanded)?;
        rewritten = rewrite_display_frames_with_forced_rows(
            &expanded,
            &expanded_syntax,
            desired_display_frames,
            forced_rows,
        )?;
    }
    rewritten.report.gop_expansions = allocation_by_picture
        .into_iter()
        .filter(|(_, extra_bytes)| *extra_bytes != 0)
        .map(|(picture_index, extra_bytes)| {
            let picture = &expanded_syntax.pictures[picture_index];
            GopExpansion {
                gop_index: picture.gop_index,
                picture_index,
                insert_at: picture.range.end - extra_bytes,
                extra_bytes,
            }
        })
        .collect();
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
    allocation_by_picture: &std::collections::BTreeMap<usize, usize>,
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
                        && carrier.source_range.end == donor.range.end
                })
                .map(|carrier| carrier.source_range.len() - carrier.encoded_bytes)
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
    picture: &crate::PictureSyntax,
    group: &[&crate::SliceSyntax],
    encoded: &EncodedSliceGroup,
    full_picture_fallback: bool,
) -> RewriteCarrier {
    RewriteCarrier {
        picture_index: picture.index,
        display_index: picture.display_index,
        first_mb_row: group.first().expect("non-empty group").mb_row,
        last_mb_row: group.last().expect("non-empty group").mb_row,
        source_range: encoded.range.clone(),
        encoded_bytes: encoded.encoded_bytes,
        full_picture_fallback,
        quantiser_scale_codes: encoded.quantiser_scale_codes.clone(),
        rate_distortion_optimized: encoded.rate_distortion_optimized,
    }
}

struct EncodedSliceGroup {
    range: std::ops::Range<usize>,
    slices: Vec<Vec<u8>>,
    encoded_bytes: usize,
    reconstruction: FrameBuffer,
    quantiser_scale_codes: Vec<u8>,
    rate_distortion_optimized: bool,
}

fn encode_slice_group(
    picture: &crate::PictureSyntax,
    desired: &FrameBuffer,
    reconstruction: &FrameBuffer,
    references: ReferenceFrames<'_>,
    group: &[&crate::SliceSyntax],
) -> Result<EncodedSliceGroup, RewriteError> {
    let start = group.first().expect("non-empty group").range.start;
    let end = group.last().expect("non-empty group").range.end;
    let allocation = end - start;
    let selected_motions =
        selected_group_motions(picture, desired, reconstruction, references, group)?;
    let mut required = 0usize;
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
        required = encoded_len;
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
        required,
    })
}

fn encode_inter_slice_group_rate_distortion(
    picture: &crate::PictureSyntax,
    desired: &FrameBuffer,
    reconstruction: &FrameBuffer,
    references: ReferenceFrames<'_>,
    group: &[&crate::SliceSyntax],
) -> Result<EncodedSliceGroup, RewriteError> {
    // MPEG slice boundaries reset the macroblock/motion predictors used by
    // this writer, so each row's q-scale choice has an independent byte cost
    // and reconstruction error for fixed reference pictures. Enumerate those
    // choices, then solve the exact bounded-knapsack problem. This preserves
    // detail where it buys the most decoded error reduction instead of raising
    // all 45 rows to the first common q-scale floor that happens to fit.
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
    for (slice, selected) in group.iter().zip(&selected_motions) {
        let mut variants = Vec::with_capacity(usize::from(32 - slice.quantiser_scale_code));
        for qscale in slice.quantiser_scale_code..=31 {
            let mut candidate = reconstruction.clone();
            let encoded = encode_slice_at_qscale(
                picture,
                desired,
                &mut candidate,
                references,
                slice,
                qscale,
                selected.as_deref(),
            )?;
            variants.push(SliceRateVariant {
                quantiser_scale_code: qscale,
                encoded_bytes: encoded.len(),
                distortion: row_squared_error(&candidate, desired, slice.mb_row),
            });
        }
        variant_rows.push(variants);
    }
    let required = variant_rows
        .iter()
        .filter_map(|variants| variants.iter().map(|variant| variant.encoded_bytes).min())
        .sum();
    let quantiser_scale_codes = choose_rate_distortion_qscales(&variant_rows, allocation).ok_or(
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
    picture: &crate::PictureSyntax,
    desired: &FrameBuffer,
    reconstruction: &mut FrameBuffer,
    references: ReferenceFrames<'_>,
    slice: &crate::SliceSyntax,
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
            let motions = slice
                .frame_motions
                .as_ref()
                .ok_or(RewriteError::UnsupportedMotion {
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
        PictureCodingType::DcIntra => unreachable!("picture type was rejected above"),
    }
}

fn selected_group_motions(
    picture: &crate::PictureSyntax,
    desired: &FrameBuffer,
    reconstruction: &FrameBuffer,
    references: ReferenceFrames<'_>,
    group: &[&crate::SliceSyntax],
) -> Result<Vec<Option<Vec<FrameMotion>>>, RewriteError> {
    if picture.picture_coding_type == PictureCodingType::Intra {
        return Ok(vec![None; group.len()]);
    }
    group
        .iter()
        .map(|slice| {
            let motions = slice
                .frame_motions
                .as_ref()
                .ok_or(RewriteError::UnsupportedMotion {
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

fn inter_params(picture: &crate::PictureSyntax) -> InterSliceParams<'_> {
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

#[derive(Debug, Clone, Copy)]
struct RatePath {
    distortion: u64,
    previous_bytes: usize,
    quantiser_scale_code: u8,
}

fn choose_rate_distortion_qscales(
    variant_rows: &[Vec<SliceRateVariant>],
    allocation: usize,
) -> Option<Vec<u8>> {
    let mut layers = Vec::with_capacity(variant_rows.len() + 1);
    let mut initial = vec![None; allocation + 1];
    initial[0] = Some(RatePath {
        distortion: 0,
        previous_bytes: 0,
        quantiser_scale_code: 0,
    });
    layers.push(initial);
    for variants in variant_rows {
        let previous = layers.last().expect("initial rate layer exists");
        let mut current: Vec<Option<RatePath>> = vec![None; allocation + 1];
        for (previous_bytes, path) in previous.iter().enumerate() {
            let Some(path) = path else { continue };
            for variant in variants {
                let Some(bytes) = previous_bytes.checked_add(variant.encoded_bytes) else {
                    continue;
                };
                if bytes > allocation {
                    continue;
                }
                let distortion = path.distortion.saturating_add(variant.distortion);
                let replace =
                    current[bytes].is_none_or(|existing| distortion < existing.distortion);
                if replace {
                    current[bytes] = Some(RatePath {
                        distortion,
                        previous_bytes,
                        quantiser_scale_code: variant.quantiser_scale_code,
                    });
                }
            }
        }
        layers.push(current);
    }
    let final_layer = layers.last()?;
    let (mut bytes, _) = final_layer
        .iter()
        .enumerate()
        .filter_map(|(bytes, path)| path.map(|path| (bytes, path.distortion)))
        .min_by_key(|&(bytes, distortion)| (distortion, bytes))?;
    let mut qscales = vec![0; variant_rows.len()];
    for row in (1..layers.len()).rev() {
        let path = layers[row][bytes]?;
        qscales[row - 1] = path.quantiser_scale_code;
        bytes = path.previous_bytes;
    }
    Some(qscales)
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

fn intra_params(picture: &crate::PictureSyntax) -> IntraPictureParams {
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

fn quantiser_matrices(picture: &crate::PictureSyntax) -> QuantiserMatrixState {
    QuantiserMatrixState {
        intra_luma: picture.intra_weight,
        non_intra_luma: picture.non_intra_weight,
        intra_chroma: picture.intra_chroma_weight,
        non_intra_chroma: picture.non_intra_chroma_weight,
    }
}

fn prediction_params(picture: &crate::PictureSyntax) -> PicturePredictionParams {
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
    if plane_rows_differ(&actual.y, &desired.y, y_start, y_end) {
        return true;
    }
    let c_start = mb_row * 8;
    let c_end = (c_start + 8).min(actual.cb.height());
    plane_rows_differ(&actual.cb, &desired.cb, c_start, c_end)
        || plane_rows_differ(&actual.cr, &desired.cr, c_start, c_end)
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
    use crate::decode;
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
            choose_rate_distortion_qscales(&variants, 10),
            Some(vec![8, 2])
        );
        assert_eq!(
            choose_rate_distortion_qscales(&variants, 8),
            Some(vec![8, 9])
        );
        assert_eq!(choose_rate_distortion_qscales(&variants, 7), None);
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
        assert_eq!(parse_syntax(&rewritten.bytes).unwrap().pictures.len(), 2);
        assert_eq!(decode(&rewritten.bytes).unwrap().len(), 2);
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
                source_range: donor.range.end - 10..donor.range.end,
                encoded_bytes: 7,
                full_picture_fallback: false,
                quantiser_scale_codes: vec![31],
                rate_distortion_optimized: false,
            }],
        };
        let allocations = std::collections::BTreeMap::from([(1, 10)]);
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
