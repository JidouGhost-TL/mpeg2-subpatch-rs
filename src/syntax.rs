use std::ops::Range;

use oxideav_mpeg12video::mpeg2_dequantize::{DEFAULT_INTRA_WEIGHT, DEFAULT_NON_INTRA_WEIGHT};
use oxideav_mpeg12video::mpeg2_inverse_scan::inverse_scan_table;
use oxideav_mpeg12video::picture_header::{
    Mpeg2PictureHeader, PictureCodingExtension, PictureCodingType, PictureStructure,
};
use oxideav_mpeg12video::quant_matrix_extension::{QuantMatrixExtension, QuantiserMatrixState};
use oxideav_mpeg12video::sequence_extension::{ChromaFormat, Mpeg2Sequence};
use oxideav_mpeg12video::slice_header::{SliceContext, SliceHeader};
use oxideav_mpeg12video::slice_macroblock_walk::{
    reconstruct_slice_motion_vectors, walk_slice_at, SliceWalkContext,
};

use crate::limits::{coded_mb_rows, quantiser_matrix_is_valid, Limits, MAX_WRITER_HEIGHT};
use crate::{start_codes, FrameMotion, MotionVectorPel};

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SyntaxError {
    #[error("invalid MPEG-2 elementary stream: {0}")]
    Bitstream(#[from] oxideav_mpeg12video::Error),
    #[error("MPEG-2 picture at {offset:#x} has no active sequence header")]
    MissingSequence { offset: usize },
    #[error("MPEG-2 quantiser matrix at {offset:#x} contains a zero weight")]
    ZeroQuantiserWeight { offset: usize },
    #[error("MPEG-2 stream display order is invalid or ambiguous: {reason}")]
    InvalidDisplayOrder { reason: String },
    #[error("MPEG-2 stream exceeds configured {limit} limit ({actual} > {max})")]
    LimitExceeded {
        limit: &'static str,
        actual: usize,
        max: usize,
    },
}

/// Reason a parsed picture falls outside the v0.1.0 writer profile.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum WriterProfileError {
    #[error("picture {picture} belongs to a non-progressive sequence")]
    NonProgressiveSequence { picture: usize },
    #[error("picture {picture} uses unsupported chroma format {chroma_format:?} (only 4:2:0 is supported)")]
    UnsupportedChromaFormat {
        picture: usize,
        chroma_format: ChromaFormat,
    },
    #[error("picture {picture} dimensions {width}x{height} exceed the v0.1.0 writer limit (max height {MAX_WRITER_HEIGHT})")]
    UnsupportedDimensions {
        picture: usize,
        width: usize,
        height: usize,
    },
    #[error("picture {picture} is not a frame-predicted frame picture")]
    UnsupportedPictureStructure { picture: usize },
    #[error(
        "picture {picture} uses concealment motion vectors, which are unsupported by the writer"
    )]
    ConcealmentMotionVectors { picture: usize },
    #[error("picture {picture} has unsupported coding type {coding_type:?}")]
    UnsupportedCodingType {
        picture: usize,
        coding_type: PictureCodingType,
    },
    #[error("picture {picture} has a quantiser matrix containing a zero weight")]
    ZeroQuantiserWeight { picture: usize },
    #[error(
        "picture {picture} slice layout does not have exactly one complete ordered slice per macroblock row ({detail})"
    )]
    UnsupportedSliceLayout { picture: usize, detail: String },
    #[error("picture {picture} slice row {row} has no frame-motion expansion")]
    UnsupportedMotion { picture: usize, row: usize },
}

#[derive(Debug, Clone)]
pub struct StreamSyntax {
    pub(crate) source_len: usize,
    pub(crate) source_hash: u64,
    pub(crate) pictures: Vec<PictureSyntax>,
}

impl StreamSyntax {
    /// Parsed pictures in coded (bitstream) order.
    pub fn pictures(&self) -> &[PictureSyntax] {
        &self.pictures
    }

    /// Length in bytes of the elementary stream from which this syntax was parsed.
    pub fn source_len(&self) -> usize {
        self.source_len
    }

    pub(crate) fn matches_source(&self, source: &[u8]) -> bool {
        source.len() == self.source_len && fnv1a_64(source) == self.source_hash
    }
}

#[derive(Debug, Clone)]
pub struct PictureSyntax {
    pub(crate) index: usize,
    /// Zero-based GOP index in coded order.
    pub(crate) gop_index: usize,
    /// Zero-based display-order frame index, derived from anchor-rotation order
    /// and validated against GOP temporal references.
    pub(crate) display_index: usize,
    /// Picture bytes, excluding the following GOP/picture/sequence boundary.
    pub(crate) range: Range<usize>,
    /// Picture bytes plus the following start code, for the slice walker's
    /// end-of-picture lookahead.
    pub(crate) decode_range: Range<usize>,
    pub(crate) temporal_reference: u16,
    pub(crate) picture_coding_type: PictureCodingType,
    pub(crate) extension: PictureCodingExtension,
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) chroma_format: ChromaFormat,
    pub(crate) progressive_sequence: bool,
    /// Whether a `sequence_end_code` (`0x000001b7`) occurred between the
    /// previous coded picture and this picture, resetting MPEG-2 reference
    /// anchors.
    pub(crate) preceded_by_sequence_end: bool,
    pub(crate) intra_weight: [[u8; 8]; 8],
    pub(crate) non_intra_weight: [[u8; 8]; 8],
    pub(crate) intra_chroma_weight: [[u8; 8]; 8],
    pub(crate) non_intra_chroma_weight: [[u8; 8]; 8],
    pub(crate) slices: Vec<SliceSyntax>,
}

impl PictureSyntax {
    pub fn index(&self) -> usize {
        self.index
    }

    pub fn gop_index(&self) -> usize {
        self.gop_index
    }

    pub fn display_index(&self) -> usize {
        self.display_index
    }

    pub fn range(&self) -> Range<usize> {
        self.range.clone()
    }

    pub fn decode_range(&self) -> Range<usize> {
        self.decode_range.clone()
    }

    pub fn temporal_reference(&self) -> u16 {
        self.temporal_reference
    }

    pub fn picture_coding_type(&self) -> PictureCodingType {
        self.picture_coding_type
    }

    pub fn extension(&self) -> PictureCodingExtension {
        self.extension
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn chroma_format(&self) -> ChromaFormat {
        self.chroma_format
    }

    pub fn progressive_sequence(&self) -> bool {
        self.progressive_sequence
    }

    pub fn coded_mb_rows(&self) -> usize {
        coded_mb_rows(self.height, self.progressive_sequence)
    }

    pub fn intra_weight(&self) -> &[[u8; 8]; 8] {
        &self.intra_weight
    }

    pub fn non_intra_weight(&self) -> &[[u8; 8]; 8] {
        &self.non_intra_weight
    }

    pub fn intra_chroma_weight(&self) -> &[[u8; 8]; 8] {
        &self.intra_chroma_weight
    }

    pub fn non_intra_chroma_weight(&self) -> &[[u8; 8]; 8] {
        &self.non_intra_chroma_weight
    }

    pub fn slices(&self) -> &[SliceSyntax] {
        &self.slices
    }

    /// Validate whether this picture satisfies the v0.1.0 writer profile.
    pub fn validate_writer_profile(&self) -> Result<(), WriterProfileError> {
        validate_writer_picture(self)
    }

    /// Returns `true` if this picture satisfies the v0.1.0 writer profile.
    pub fn is_writer_compatible(&self) -> bool {
        self.validate_writer_profile().is_ok()
    }
}

#[derive(Debug, Clone)]
pub struct SliceSyntax {
    pub(crate) range: Range<usize>,
    pub(crate) mb_row: usize,
    pub(crate) first_mb_address: Option<usize>,
    pub(crate) last_mb_address: Option<usize>,
    pub(crate) quantiser_scale_code: u8,
    /// One frame-based motion per macroblock column, including expanded
    /// skipped macroblocks. `None` means the source slice used field/16x8/
    /// dual-prime syntax and is outside the v0.1.0 writer profile.
    pub(crate) frame_motions: Option<Vec<FrameMotion>>,
}

impl SliceSyntax {
    pub fn range(&self) -> Range<usize> {
        self.range.clone()
    }

    pub fn mb_row(&self) -> usize {
        self.mb_row
    }

    pub fn first_mb_address(&self) -> Option<usize> {
        self.first_mb_address
    }

    pub fn last_mb_address(&self) -> Option<usize> {
        self.last_mb_address
    }

    pub fn quantiser_scale_code(&self) -> u8 {
        self.quantiser_scale_code
    }

    pub fn frame_motions(&self) -> Option<&[FrameMotion]> {
        self.frame_motions.as_deref()
    }
}

/// Validate that a parsed picture satisfies every requirement of the v0.1.0
/// slice writer profile:
///
/// - Progressive sequence (`progressive_sequence == true`)
/// - 4:2:0 chroma (`ChromaFormat::Yuv420`)
/// - Non-zero dimensions with `height <= MAX_WRITER_HEIGHT` (2800)
/// - Frame picture with `frame_pred_frame_dct == true`
/// - No concealment motion vectors
/// - I, P, or B coding type
/// - All quantiser matrix weights non-zero
/// - Exactly one complete, ordered, non-overlapping slice per coded macroblock row
/// - Valid per-column frame motions on inter slices
pub fn validate_writer_picture(picture: &PictureSyntax) -> Result<(), WriterProfileError> {
    if !picture.progressive_sequence {
        return Err(WriterProfileError::NonProgressiveSequence {
            picture: picture.index,
        });
    }
    if picture.chroma_format != ChromaFormat::Yuv420 {
        return Err(WriterProfileError::UnsupportedChromaFormat {
            picture: picture.index,
            chroma_format: picture.chroma_format,
        });
    }
    if picture.width == 0 || picture.height == 0 || picture.height > MAX_WRITER_HEIGHT {
        return Err(WriterProfileError::UnsupportedDimensions {
            picture: picture.index,
            width: picture.width,
            height: picture.height,
        });
    }
    if picture.extension.picture_structure != PictureStructure::Frame
        || !picture.extension.frame_pred_frame_dct
    {
        return Err(WriterProfileError::UnsupportedPictureStructure {
            picture: picture.index,
        });
    }
    if picture.extension.concealment_motion_vectors {
        return Err(WriterProfileError::ConcealmentMotionVectors {
            picture: picture.index,
        });
    }
    if picture.picture_coding_type == PictureCodingType::DcIntra {
        return Err(WriterProfileError::UnsupportedCodingType {
            picture: picture.index,
            coding_type: picture.picture_coding_type,
        });
    }
    if !quantiser_matrix_is_valid(&picture.intra_weight)
        || !quantiser_matrix_is_valid(&picture.non_intra_weight)
        || !quantiser_matrix_is_valid(&picture.intra_chroma_weight)
        || !quantiser_matrix_is_valid(&picture.non_intra_chroma_weight)
    {
        return Err(WriterProfileError::ZeroQuantiserWeight {
            picture: picture.index,
        });
    }

    let mb_width = picture.width.div_ceil(16);
    let expected_rows = coded_mb_rows(picture.height, picture.progressive_sequence);
    if picture.slices.len() != expected_rows {
        return Err(WriterProfileError::UnsupportedSliceLayout {
            picture: picture.index,
            detail: format!(
                "found {} slices for {} coded macroblock rows",
                picture.slices.len(),
                expected_rows
            ),
        });
    }
    let mut prev_end = picture.range.start;
    for (expected_row, slice) in picture.slices.iter().enumerate() {
        if slice.mb_row != expected_row {
            return Err(WriterProfileError::UnsupportedSliceLayout {
                picture: picture.index,
                detail: format!("expected row {expected_row}, found row {}", slice.mb_row),
            });
        }
        let expected_first = expected_row * mb_width;
        let expected_last = expected_first + mb_width - 1;
        if slice.first_mb_address != Some(expected_first)
            || slice.last_mb_address != Some(expected_last)
        {
            return Err(WriterProfileError::UnsupportedSliceLayout {
                picture: picture.index,
                detail: format!(
                    "row {expected_row} covers macroblocks {:?}..={:?}, expected {expected_first}..={expected_last}",
                    slice.first_mb_address, slice.last_mb_address
                ),
            });
        }
        if slice.range.start >= slice.range.end
            || slice.range.start < prev_end
            || slice.range.end > picture.range.end
        {
            return Err(WriterProfileError::UnsupportedSliceLayout {
                picture: picture.index,
                detail: format!(
                    "row {expected_row} byte range {:?} is invalid or overlaps previous slices",
                    slice.range
                ),
            });
        }
        prev_end = slice.range.end;
        if matches!(
            picture.picture_coding_type,
            PictureCodingType::Predictive | PictureCodingType::Bidirectional
        ) {
            let Some(motions) = slice.frame_motions.as_ref() else {
                return Err(WriterProfileError::UnsupportedMotion {
                    picture: picture.index,
                    row: slice.mb_row,
                });
            };
            if motions.len() != mb_width {
                return Err(WriterProfileError::UnsupportedMotion {
                    picture: picture.index,
                    row: slice.mb_row,
                });
            }
        }
    }
    Ok(())
}

/// Parse a complete MPEG-2 elementary stream down through its coefficient VLCs
/// and retain the picture/slice ranges and reconstructed source frame motions,
/// using [`Limits::default`].
pub fn parse_syntax(bytes: &[u8]) -> Result<StreamSyntax, SyntaxError> {
    parse_syntax_with_limits(bytes, Limits::default())
}

/// Parse a complete MPEG-2 elementary stream with explicit resource [`Limits`].
pub fn parse_syntax_with_limits(bytes: &[u8], limits: Limits) -> Result<StreamSyntax, SyntaxError> {
    if bytes.len() > limits.max_input_bytes {
        return Err(SyntaxError::LimitExceeded {
            limit: "max_input_bytes",
            actual: bytes.len(),
            max: limits.max_input_bytes,
        });
    }
    let mut iter = start_codes(bytes).peekable();
    let mut active_sequence: Option<Mpeg2Sequence> = None;
    let mut active_matrices: Option<QuantiserMatrixState> = None;
    let mut pictures = Vec::new();
    let mut sequence_ends_before = Vec::new();
    let mut gop_epoch = 0usize;
    let mut saw_gop = false;
    let mut saw_sequence_end = false;
    let mut pending_gop_advance = false;
    let mut total_slices = 0usize;

    while let Some((offset, code)) = iter.next() {
        if code == 0xb7 {
            if !pictures.is_empty() {
                saw_sequence_end = true;
                pending_gop_advance = true;
            }
            continue;
        }
        if code == 0xb8 {
            if saw_gop || !pictures.is_empty() {
                pending_gop_advance = true;
            }
            saw_gop = true;
            continue;
        }
        if code == 0xb3 {
            let sequence = Mpeg2Sequence::from_buf(&bytes[offset..])?;
            let width = usize::from(sequence.horizontal_size);
            let height = usize::from(sequence.vertical_size);
            if width > limits.max_width {
                return Err(SyntaxError::LimitExceeded {
                    limit: "max_width",
                    actual: width,
                    max: limits.max_width,
                });
            }
            if height > limits.max_height {
                return Err(SyntaxError::LimitExceeded {
                    limit: "max_height",
                    actual: height,
                    max: limits.max_height,
                });
            }
            active_matrices = Some(sequence_matrices(&sequence, offset)?);
            active_sequence = Some(sequence);
            continue;
        }
        if code != 0x00 {
            continue;
        }
        if pictures.len() >= limits.max_pictures {
            return Err(SyntaxError::LimitExceeded {
                limit: "max_pictures",
                actual: pictures.len() + 1,
                max: limits.max_pictures,
            });
        }
        let preceded_by_sequence_end = saw_sequence_end;
        if saw_sequence_end {
            sequence_ends_before.push(pictures.len());
            saw_sequence_end = false;
        }
        if pending_gop_advance {
            gop_epoch += 1;
            pending_gop_advance = false;
        }
        let sequence = active_sequence
            .as_ref()
            .ok_or(SyntaxError::MissingSequence { offset })?;
        let mut slice_codes = Vec::new();
        let boundary = loop {
            match iter.peek().copied() {
                Some((at, 0x00 | 0xb3 | 0xb7 | 0xb8)) => {
                    break at;
                }
                Some((at, next_code)) => {
                    iter.next();
                    if (1..=0xaf).contains(&next_code) {
                        total_slices = total_slices.saturating_add(1);
                        if total_slices > limits.max_slices {
                            return Err(SyntaxError::LimitExceeded {
                                limit: "max_slices",
                                actual: total_slices,
                                max: limits.max_slices,
                            });
                        }
                        slice_codes
                            .try_reserve(1)
                            .map_err(|_| SyntaxError::LimitExceeded {
                                limit: "max_slices",
                                actual: total_slices,
                                max: limits.max_slices,
                            })?;
                        slice_codes.push((at, next_code));
                    }
                }
                None => break bytes.len(),
            }
        };
        let decode_end = (boundary + 4).min(bytes.len());
        let picture_bytes = &bytes[offset..decode_end];
        let (header, extension) = Mpeg2PictureHeader::parse_with_extension(picture_bytes)?;
        let mb_width = usize::from(sequence.horizontal_size).div_ceil(16);
        let matrices = active_matrices
            .as_mut()
            .ok_or(SyntaxError::MissingSequence { offset })?;
        apply_quant_matrix_extensions(
            picture_bytes,
            offset,
            sequence.extension.chroma_format,
            matrices,
        )?;
        let matrices = *matrices;
        let slice_context = SliceContext::non_scalable(u32::from(sequence.vertical_size));
        let mut slices = Vec::new();
        slices
            .try_reserve_exact(slice_codes.len())
            .map_err(|_| SyntaxError::LimitExceeded {
                limit: "max_slices",
                actual: total_slices,
                max: limits.max_slices,
            })?;
        for (slice_index, (slice_at, _)) in slice_codes.iter().enumerate() {
            let next = slice_codes
                .get(slice_index + 1)
                .map_or(boundary, |(at, _)| *at);
            let slice_end = (next + 4).min(bytes.len());
            let slice_bytes = &bytes[*slice_at..slice_end];
            let slice_header = SliceHeader::parse(slice_bytes, slice_context)?;
            let context = SliceWalkContext::first_slice_with_block_decoding(
                mb_width as u32,
                slice_header.mb_row(),
                header.picture_coding_type,
                slice_header.quantiser_scale_code,
                extension.picture_structure,
                extension.frame_pred_frame_dct,
                extension.f_code_fwd_horiz,
                extension.f_code_fwd_vert,
                extension.f_code_bwd_horiz,
                extension.f_code_bwd_vert,
                extension.concealment_motion_vectors,
                sequence.extension.chroma_format,
                extension.intra_vlc_format,
                extension.alternate_scan,
                extension.intra_dc_precision,
                extension.q_scale_type,
            )
            .with_quantiser_matrices(matrices);
            let walk = walk_slice_at(slice_bytes, slice_header.body_bit_position, context)?;
            let motion = reconstruct_slice_motion_vectors(&walk, &context)?;
            let first_mb_address = walk
                .macroblocks
                .first()
                .map(|mb| mb.macroblock_address as usize);
            let last_mb_address = walk
                .macroblocks
                .last()
                .map(|mb| mb.macroblock_address as usize);
            let mb_row = slice_header.mb_row() as usize;
            let row_complete = mb_width > 0
                && first_mb_address == Some(mb_row * mb_width)
                && last_mb_address == Some(mb_row * mb_width + mb_width - 1);
            let frame_motions = (extension.picture_structure == PictureStructure::Frame
                && extension.frame_pred_frame_dct
                && row_complete)
                .then(|| expand_frame_motions(header.picture_coding_type, mb_width, &walk, &motion))
                .transpose()?
                .flatten();
            slices.push(SliceSyntax {
                range: *slice_at..next,
                mb_row,
                first_mb_address,
                last_mb_address,
                quantiser_scale_code: slice_header.quantiser_scale_code,
                frame_motions,
            });
        }
        pictures.push(PictureSyntax {
            index: pictures.len(),
            gop_index: gop_epoch,
            display_index: 0,
            range: offset..boundary,
            decode_range: offset..decode_end,
            temporal_reference: header.temporal_reference,
            picture_coding_type: header.picture_coding_type,
            extension,
            width: usize::from(sequence.horizontal_size),
            height: usize::from(sequence.vertical_size),
            chroma_format: sequence.extension.chroma_format,
            progressive_sequence: sequence.extension.progressive_sequence,
            preceded_by_sequence_end,
            intra_weight: matrices.intra_luma,
            non_intra_weight: matrices.non_intra_luma,
            intra_chroma_weight: matrices.intra_chroma,
            non_intra_chroma_weight: matrices.non_intra_chroma,
            slices,
        });
    }

    let display_meta: Vec<_> = pictures
        .iter()
        .map(|p| (p.gop_index, p.picture_coding_type, p.temporal_reference))
        .collect();
    let display_indices =
        derive_and_validate_display_indices(&display_meta, &sequence_ends_before)?;
    for (picture, display_index) in pictures.iter_mut().zip(display_indices) {
        picture.display_index = display_index;
    }

    Ok(StreamSyntax {
        source_len: bytes.len(),
        source_hash: fnv1a_64(bytes),
        pictures,
    })
}

/// Derive display indices via MPEG-2 anchor-rotation order (matching the
/// decoder's display-order reordering) and independently validate temporal
/// references within each GOP epoch.
fn derive_and_validate_display_indices(
    pictures: &[(usize, PictureCodingType, u16)],
    sequence_ends_before: &[usize],
) -> Result<Vec<usize>, SyntaxError> {
    let count = pictures.len();
    let mut display_indices = vec![usize::MAX; count];
    let mut next_display = 0usize;
    let mut pending_anchor: Option<usize> = None;
    let mut seq_end_cursor = 0usize;

    for (coded_index, &(_, coding_type, _)) in pictures.iter().enumerate() {
        while sequence_ends_before
            .get(seq_end_cursor)
            .is_some_and(|&boundary| boundary == coded_index)
        {
            if let Some(anchor) = pending_anchor.take() {
                display_indices[anchor] = next_display;
                next_display += 1;
            }
            seq_end_cursor += 1;
        }
        match coding_type {
            PictureCodingType::Intra | PictureCodingType::Predictive => {
                if let Some(anchor) = pending_anchor.replace(coded_index) {
                    display_indices[anchor] = next_display;
                    next_display += 1;
                }
            }
            PictureCodingType::Bidirectional => {
                display_indices[coded_index] = next_display;
                next_display += 1;
            }
            PictureCodingType::DcIntra => {
                return Err(SyntaxError::InvalidDisplayOrder {
                    reason: format!("coded picture {coded_index} uses unsupported D-picture type"),
                });
            }
        }
    }
    if let Some(anchor) = pending_anchor.take() {
        display_indices[anchor] = next_display;
        next_display += 1;
    }
    if next_display != count {
        return Err(SyntaxError::InvalidDisplayOrder {
            reason: format!(
                "anchor reordering produced {next_display} frames for {count} pictures"
            ),
        });
    }

    validate_display_bijection(&display_indices)?;

    // Independently validate that temporal references within each GOP epoch
    // advance consistently in display order (handling 10-bit wraparound at 1024
    // and rejecting duplicate or out-of-order temporal references).
    let mut by_gop: std::collections::BTreeMap<usize, Vec<(usize, usize, u16)>> =
        std::collections::BTreeMap::new();
    for (coded_index, (&(gop_index, _, temporal_reference), &display_index)) in
        pictures.iter().zip(&display_indices).enumerate()
    {
        by_gop
            .entry(gop_index)
            .or_default()
            .push((display_index, coded_index, temporal_reference));
    }
    for (gop_index, mut entries) in by_gop {
        entries.sort_by_key(|&(display_index, _, _)| display_index);
        for window in entries.windows(2) {
            let (_, prev_coded, prev_tr) = window[0];
            let (_, curr_coded, curr_tr) = window[1];
            let expected_tr = (prev_tr + 1) % 1024;
            if curr_tr != expected_tr {
                return Err(SyntaxError::InvalidDisplayOrder {
                    reason: format!(
                        "GOP {gop_index} temporal_reference mismatch between coded pictures {prev_coded} (tr={prev_tr}) and {curr_coded} (tr={curr_tr}, expected {expected_tr})"
                    ),
                });
            }
        }
    }

    Ok(display_indices)
}

/// Validate that `display_indices` is an exact bijection onto `0..display_indices.len()`.
pub(crate) fn validate_display_bijection(
    display_indices: &[usize],
) -> Result<Vec<usize>, SyntaxError> {
    let count = display_indices.len();
    let mut coded_by_display = vec![None; count];
    for (coded_index, &display_index) in display_indices.iter().enumerate() {
        let slot = coded_by_display.get_mut(display_index).ok_or_else(|| {
            SyntaxError::InvalidDisplayOrder {
                reason: format!(
                    "coded picture {coded_index} maps to display index {display_index}, outside 0..{count}"
                ),
            }
        })?;
        if let Some(previous) = slot.replace(coded_index) {
            return Err(SyntaxError::InvalidDisplayOrder {
                reason: format!(
                    "coded pictures {previous} and {coded_index} both map to display index {display_index}"
                ),
            });
        }
    }
    coded_by_display
        .into_iter()
        .enumerate()
        .map(|(display_index, coded)| {
            coded.ok_or_else(|| SyntaxError::InvalidDisplayOrder {
                reason: format!("no coded picture maps to display index {display_index}"),
            })
        })
        .collect()
}

fn expand_frame_motions(
    picture_type: PictureCodingType,
    mb_width: usize,
    walk: &oxideav_mpeg12video::slice_macroblock_walk::SliceWalk,
    motion: &oxideav_mpeg12video::slice_macroblock_walk::SliceMotionWalk,
) -> Result<Option<Vec<FrameMotion>>, SyntaxError> {
    if picture_type == PictureCodingType::Intra {
        return Ok(Some(Vec::new()));
    }
    if motion.records.iter().any(|record| {
        record
            .reconstructed
            .forward
            .as_ref()
            .is_some_and(|vectors| vectors.len() != 1)
            || record
                .reconstructed
                .backward
                .as_ref()
                .is_some_and(|vectors| vectors.len() != 1)
    }) {
        return Ok(None);
    }
    let zero_forward = FrameMotion::forward(MotionVectorPel::new(0, 0));
    let mut expanded = vec![zero_forward; mb_width];
    let mut previous_b: Option<FrameMotion> = None;
    for (macroblock, motion_record) in walk.macroblocks.iter().zip(&motion.records) {
        let column = macroblock.macroblock_address as usize % mb_width;
        let skipped_start = column.saturating_sub(macroblock.skipped_macroblock_count as usize);
        let skipped_motion = match picture_type {
            PictureCodingType::Predictive => zero_forward,
            PictureCodingType::Bidirectional => previous_b.unwrap_or(zero_forward),
            PictureCodingType::Intra => unreachable!(),
            PictureCodingType::DcIntra => return Ok(None),
        };
        expanded[skipped_start..column].fill(skipped_motion);

        let forward = first_frame_vector(&motion_record.reconstructed.forward)?;
        let backward = first_frame_vector(&motion_record.reconstructed.backward)?;
        let current = match (forward, backward) {
            (Some(forward), Some(backward)) => FrameMotion::bidirectional(forward, backward),
            (Some(forward), None) => FrameMotion::forward(forward),
            (None, Some(backward)) => FrameMotion::backward(backward),
            (None, None) => match picture_type {
                PictureCodingType::Predictive => zero_forward,
                PictureCodingType::Bidirectional => zero_forward,
                PictureCodingType::Intra => unreachable!(),
                PictureCodingType::DcIntra => return Ok(None),
            },
        };
        expanded[column] = current;
        if picture_type == PictureCodingType::Bidirectional
            && (forward.is_some() || backward.is_some())
        {
            previous_b = Some(current);
        }
    }
    if picture_type == PictureCodingType::Bidirectional {
        if let Some(previous) = previous_b {
            let last = walk.macroblocks.last().map_or(0, |macroblock| {
                macroblock.macroblock_address as usize % mb_width + 1
            });
            expanded[last..].fill(previous);
        }
    }
    Ok(Some(expanded))
}

fn first_frame_vector(
    vectors: &Option<Vec<oxideav_mpeg12video::slice_macroblock_walk::ReconstructedVector>>,
) -> Result<Option<MotionVectorPel>, SyntaxError> {
    let Some(vectors) = vectors else {
        return Ok(None);
    };
    if vectors.len() != 1 {
        return Ok(None);
    }
    let vector = vectors[0];
    Ok(Some(MotionVectorPel::new(
        vector.horizontal.vector_prime,
        vector.vertical.vector_prime,
    )))
}

fn sequence_matrices(
    sequence: &Mpeg2Sequence,
    offset: usize,
) -> Result<QuantiserMatrixState, SyntaxError> {
    let intra = sequence
        .header
        .intra_quant
        .as_ref()
        .map_or(DEFAULT_INTRA_WEIGHT, matrix_from_scan);
    let non_intra = sequence
        .header
        .non_intra_quant
        .as_ref()
        .map_or(DEFAULT_NON_INTRA_WEIGHT, matrix_from_scan);
    if !quantiser_matrix_is_valid(&intra) || !quantiser_matrix_is_valid(&non_intra) {
        return Err(SyntaxError::ZeroQuantiserWeight { offset });
    }
    Ok(QuantiserMatrixState {
        intra_luma: intra,
        non_intra_luma: non_intra,
        intra_chroma: intra,
        non_intra_chroma: non_intra,
    })
}

fn apply_quant_matrix_extensions(
    picture: &[u8],
    picture_offset: usize,
    chroma_format: ChromaFormat,
    matrices: &mut QuantiserMatrixState,
) -> Result<(), SyntaxError> {
    for (offset, code) in start_codes(picture) {
        if (1..=0xaf).contains(&code) {
            break;
        }
        if code == 0xb5
            && picture
                .get(offset + 4)
                .is_some_and(|identifier| identifier >> 4 == 0b0011)
        {
            QuantMatrixExtension::parse(&picture[offset..], chroma_format)?
                .apply(matrices, chroma_format);
            if !quantiser_matrix_is_valid(&matrices.intra_luma)
                || !quantiser_matrix_is_valid(&matrices.non_intra_luma)
                || !quantiser_matrix_is_valid(&matrices.intra_chroma)
                || !quantiser_matrix_is_valid(&matrices.non_intra_chroma)
            {
                return Err(SyntaxError::ZeroQuantiserWeight {
                    offset: picture_offset + offset,
                });
            }
        }
    }
    Ok(())
}

fn matrix_from_scan(raw: &[u8; 64]) -> [[u8; 8]; 8] {
    let mut matrix = [[0u8; 8]; 8];
    for (&value, &(v, u)) in raw.iter().zip(inverse_scan_table(false)) {
        matrix[v as usize][u as usize] = value;
    }
    matrix
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::{
        derive_and_validate_display_indices, parse_syntax, parse_syntax_with_limits,
        validate_display_bijection, SyntaxError,
    };
    use crate::Limits;
    use oxideav_mpeg12video::picture_header::PictureCodingType;

    #[test]
    fn missing_sequence_precedes_picture_payload_validation() {
        let bytes = [0xff, 0, 0, 1, 0x00, 0, 0, 1, 0xb3];
        assert!(matches!(
            parse_syntax(&bytes),
            Err(SyntaxError::MissingSequence { offset: 1 })
        ));
    }

    #[test]
    fn malformed_active_sequence_precedes_later_picture() {
        let bytes = [0, 0, 1, 0xb3, 0, 0, 1, 0x00];
        assert!(matches!(
            parse_syntax(&bytes),
            Err(SyntaxError::Bitstream(_))
        ));
    }

    #[test]
    fn anchor_order_maps_open_gop_leading_b_frames() {
        use PictureCodingType::{Bidirectional as B, Intra as I, Predictive as P};
        // The second GOP is open: its future I anchor (tr=2) occurs in the
        // bitstream before the leading B pictures (tr=0,1).
        let coded = [
            (0, I, 0),
            (0, P, 3),
            (0, B, 1),
            (0, B, 2),
            (1, I, 2),
            (1, B, 0),
            (1, B, 1),
            (1, P, 5),
            (1, B, 3),
            (1, B, 4),
        ];
        assert_eq!(
            derive_and_validate_display_indices(&coded, &[]).unwrap(),
            vec![0, 3, 1, 2, 6, 4, 5, 9, 7, 8]
        );
    }

    #[test]
    fn duplicate_temporal_reference_in_gop_is_rejected() {
        use PictureCodingType::{Intra as I, Predictive as P};
        let coded = [(0, I, 0), (0, P, 0), (0, P, 2)];
        assert!(matches!(
            derive_and_validate_display_indices(&coded, &[]),
            Err(SyntaxError::InvalidDisplayOrder { .. })
        ));
    }

    #[test]
    fn temporal_reference_wrap_at_1024_produces_exact_bijection() {
        use PictureCodingType::{Intra as I, Predictive as P};
        let mut coded = Vec::with_capacity(1026);
        coded.push((0, I, 0));
        for idx in 1..1026u16 {
            coded.push((0, P, idx % 1024));
        }
        let display = derive_and_validate_display_indices(&coded, &[]).unwrap();
        assert_eq!(display, (0..1026).collect::<Vec<_>>());
    }

    #[test]
    fn display_bijection_rejects_duplicates_and_gaps() {
        assert_eq!(validate_display_bijection(&[2, 0, 1]).unwrap(), [1, 2, 0]);
        assert!(matches!(
            validate_display_bijection(&[0, 0, 2]),
            Err(SyntaxError::InvalidDisplayOrder { .. })
        ));
        assert!(matches!(
            validate_display_bijection(&[0, 1, 3]),
            Err(SyntaxError::InvalidDisplayOrder { .. })
        ));
    }

    #[test]
    fn parse_syntax_enforces_input_size_limit() {
        let limits = Limits {
            max_input_bytes: 4,
            ..Limits::default()
        };
        assert!(matches!(
            parse_syntax_with_limits(&[0; 8], limits),
            Err(SyntaxError::LimitExceeded {
                limit: "max_input_bytes",
                ..
            })
        ));
    }

    #[test]
    fn sequence_header_with_zero_quantiser_weight_is_rejected() {
        use oxideav_core::bits::BitWriter;

        // Build a minimal MPEG-2 sequence_header (0x000001b3) with
        // load_intra_quantiser_matrix = 1 and a zero AC entry, followed by a
        // minimal sequence_extension (0x000001b5, ext_id = 0x1).
        let mut bw = BitWriter::new();
        bw.write_u32(0x0000_01b3, 32);
        bw.write_u32(32, 12); // horizontal_size_value
        bw.write_u32(16, 12); // vertical_size_value
        bw.write_u32(1, 4); // aspect_ratio_information
        bw.write_u32(4, 4); // frame_rate_code
        bw.write_u32(1000, 18); // bit_rate_value
        bw.write_bit(true); // marker_bit
        bw.write_u32(16, 10); // vbv_buffer_size_value
        bw.write_bit(false); // constrained_parameters_flag
        bw.write_bit(true); // load_intra_quantiser_matrix
        for i in 0..64u32 {
            bw.write_u32(if i == 1 { 0 } else { 16 }, 8);
        }
        bw.write_bit(false); // load_non_intra_quantiser_matrix
        bw.align_to_byte_zero();

        // sequence_extension (ext_id = 1)
        bw.write_u32(0x0000_01b5, 32);
        bw.write_u32(0b0001, 4); // extension_start_code_identifier
        bw.write_u32(0x48, 8); // profile_and_level_indication
        bw.write_bit(true); // progressive_sequence
        bw.write_u32(1, 2); // chroma_format = 4:2:0
        bw.write_u32(0, 2); // horizontal_size_extension
        bw.write_u32(0, 2); // vertical_size_extension
        bw.write_u32(0, 12); // bit_rate_extension
        bw.write_bit(true); // marker_bit
        bw.write_u32(0, 8); // vbv_buffer_size_extension
        bw.write_bit(false); // low_delay
        bw.write_u32(0, 2); // frame_rate_extension_n
        bw.write_u32(0, 5); // frame_rate_extension_d
        bw.align_to_byte_zero();

        let bytes = bw.finish();
        assert!(matches!(
            parse_syntax(&bytes),
            Err(SyntaxError::ZeroQuantiserWeight { offset: 0 })
        ));
    }

    #[test]
    fn writer_profile_validator_rejects_all_unsupported_configurations() {
        use super::{validate_writer_picture, PictureSyntax, SliceSyntax, WriterProfileError};
        use crate::FrameBuffer;
        use oxideav_mpeg12video::frame_assembly::IntraPictureParams;
        use oxideav_mpeg12video::inter_encoder::encode_i_then_p_copy;
        use oxideav_mpeg12video::sequence_extension::ChromaFormat;

        let frame = FrameBuffer::new(32, 16, ChromaFormat::Yuv420);
        let stream = encode_i_then_p_copy(
            &frame,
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
            ),
            8,
        )
        .unwrap();
        let syntax = parse_syntax(&stream).unwrap();
        let base: PictureSyntax = syntax.pictures()[0].clone();
        assert!(validate_writer_picture(&base).is_ok());

        // Non-progressive sequence (P0-4)
        let mut non_prog = base.clone();
        non_prog.progressive_sequence = false;
        assert!(matches!(
            validate_writer_picture(&non_prog),
            Err(WriterProfileError::NonProgressiveSequence { picture: 0 })
        ));

        // Non-4:2:0 chroma (P1-4)
        let mut yuv422 = base.clone();
        yuv422.chroma_format = ChromaFormat::Yuv422;
        assert!(matches!(
            validate_writer_picture(&yuv422),
            Err(WriterProfileError::UnsupportedChromaFormat {
                picture: 0,
                chroma_format: ChromaFormat::Yuv422,
            })
        ));

        // Height > 2800 (P1-3)
        let mut tall = base.clone();
        tall.height = 2801;
        assert!(matches!(
            validate_writer_picture(&tall),
            Err(WriterProfileError::UnsupportedDimensions {
                picture: 0,
                height: 2801,
                ..
            })
        ));

        // Concealment motion vectors (P1-5)
        let mut cmv = base.clone();
        cmv.extension.concealment_motion_vectors = true;
        assert!(matches!(
            validate_writer_picture(&cmv),
            Err(WriterProfileError::ConcealmentMotionVectors { picture: 0 })
        ));

        // Multi-slice-per-row (P0-5): two half-row slices on row 0
        let mut multi_slice = base.clone();
        let s0 = base.slices[0].clone();
        let mid = s0.range.start + (s0.range.len() / 2);
        multi_slice.slices = vec![
            SliceSyntax {
                range: s0.range.start..mid,
                mb_row: 0,
                first_mb_address: Some(0),
                last_mb_address: Some(0),
                quantiser_scale_code: s0.quantiser_scale_code,
                frame_motions: s0.frame_motions.clone(),
            },
            SliceSyntax {
                range: mid..s0.range.end,
                mb_row: 0,
                first_mb_address: Some(1),
                last_mb_address: Some(1),
                quantiser_scale_code: s0.quantiser_scale_code,
                frame_motions: s0.frame_motions.clone(),
            },
        ];
        assert!(matches!(
            validate_writer_picture(&multi_slice),
            Err(WriterProfileError::UnsupportedSliceLayout { picture: 0, .. })
        ));

        // Missing slice coverage (P0-5): 0 slices for 1-row picture
        let mut missing_slice = base.clone();
        missing_slice.slices.clear();
        assert!(matches!(
            validate_writer_picture(&missing_slice),
            Err(WriterProfileError::UnsupportedSliceLayout { picture: 0, .. })
        ));

        // Partial row coverage (P0-5): single slice covering only MB 0 of 2
        let mut partial_slice = base.clone();
        partial_slice.slices[0].last_mb_address = Some(0);
        assert!(matches!(
            validate_writer_picture(&partial_slice),
            Err(WriterProfileError::UnsupportedSliceLayout { picture: 0, .. })
        ));
    }
}
