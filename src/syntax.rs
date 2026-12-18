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

use crate::{start_codes, FrameMotion, MotionVectorPel};

#[derive(Debug, thiserror::Error)]
pub enum SyntaxError {
    #[error("invalid MPEG-2 elementary stream: {0}")]
    Bitstream(#[from] oxideav_mpeg12video::Error),
    #[error("MPEG-2 picture at {offset:#x} has no active sequence header")]
    MissingSequence { offset: usize },
}

#[derive(Debug, Clone)]
pub struct StreamSyntax {
    pub pictures: Vec<PictureSyntax>,
}

#[derive(Debug, Clone)]
pub struct PictureSyntax {
    pub index: usize,
    /// Zero-based GOP index in coded order.
    pub gop_index: usize,
    /// Zero-based display-order frame index, derived from explicit GOP
    /// boundaries plus the picture's GOP-relative temporal reference.
    pub display_index: usize,
    /// Picture bytes, excluding the following GOP/picture/sequence boundary.
    pub range: Range<usize>,
    /// Picture bytes plus the following start code, for the slice walker's
    /// end-of-picture lookahead.
    pub decode_range: Range<usize>,
    pub temporal_reference: u16,
    pub picture_coding_type: PictureCodingType,
    pub extension: PictureCodingExtension,
    pub width: usize,
    pub height: usize,
    pub chroma_format: ChromaFormat,
    pub progressive_sequence: bool,
    pub intra_weight: [[u8; 8]; 8],
    pub non_intra_weight: [[u8; 8]; 8],
    pub intra_chroma_weight: [[u8; 8]; 8],
    pub non_intra_chroma_weight: [[u8; 8]; 8],
    pub slices: Vec<SliceSyntax>,
}

#[derive(Debug, Clone)]
pub struct SliceSyntax {
    pub range: Range<usize>,
    pub mb_row: usize,
    pub quantiser_scale_code: u8,
    /// One frame-based motion per macroblock column, including expanded
    /// skipped macroblocks. `None` means the retail slice used field/16x8/
    /// dual-prime syntax and is outside the first writer profile.
    pub frame_motions: Option<Vec<FrameMotion>>,
}

/// Parse a complete MPEG-2 elementary stream down through its coefficient VLCs
/// and retain the picture/slice ranges and reconstructed retail frame motions.
pub fn parse_syntax(bytes: &[u8]) -> Result<StreamSyntax, SyntaxError> {
    let codes: Vec<_> = start_codes(bytes).collect();
    let mut active_sequence: Option<Mpeg2Sequence> = None;
    let mut active_matrices: Option<QuantiserMatrixState> = None;
    let mut pictures = Vec::new();
    let mut gop_epoch = 0usize;
    let mut saw_gop = false;
    let mut picture_epochs = Vec::new();

    for (code_index, &(offset, code)) in codes.iter().enumerate() {
        if code == 0xb8 {
            if saw_gop || !pictures.is_empty() {
                gop_epoch += 1;
            }
            saw_gop = true;
            continue;
        }
        if code == 0xb3 {
            let sequence = Mpeg2Sequence::from_buf(&bytes[offset..])?;
            active_matrices = Some(sequence_matrices(&sequence));
            active_sequence = Some(sequence);
            continue;
        }
        if code != 0x00 {
            continue;
        }
        let sequence = active_sequence
            .as_ref()
            .ok_or(SyntaxError::MissingSequence { offset })?;
        let boundary = codes[code_index + 1..]
            .iter()
            .find(|(_, code)| matches!(code, 0x00 | 0xb3 | 0xb7 | 0xb8))
            .map_or(bytes.len(), |(at, _)| *at);
        let decode_end = (boundary + 4).min(bytes.len());
        let picture_bytes = &bytes[offset..decode_end];
        let (header, extension) = Mpeg2PictureHeader::parse_with_extension(picture_bytes)?;
        let mb_width = usize::from(sequence.horizontal_size).div_ceil(16);
        let matrices = active_matrices
            .as_mut()
            .ok_or(SyntaxError::MissingSequence { offset })?;
        apply_quant_matrix_extensions(picture_bytes, sequence.extension.chroma_format, matrices)?;
        let matrices = *matrices;
        let slice_context = SliceContext::non_scalable(u32::from(sequence.vertical_size));
        let slice_codes: Vec<_> = codes[code_index + 1..]
            .iter()
            .take_while(|(at, _)| *at < boundary)
            .filter(|(_, code)| (1..=0xaf).contains(code))
            .copied()
            .collect();
        let mut slices = Vec::with_capacity(slice_codes.len());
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
            let frame_motions = (extension.picture_structure == PictureStructure::Frame
                && extension.frame_pred_frame_dct)
                .then(|| expand_frame_motions(header.picture_coding_type, mb_width, &walk, &motion))
                .transpose()?
                .flatten();
            slices.push(SliceSyntax {
                range: *slice_at..next,
                mb_row: slice_header.mb_row() as usize,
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
            intra_weight: matrices.intra_luma,
            non_intra_weight: matrices.non_intra_luma,
            intra_chroma_weight: matrices.intra_chroma,
            non_intra_chroma_weight: matrices.non_intra_chroma,
            slices,
        });
        picture_epochs.push(gop_epoch);
    }
    let display_indices = display_indices_from_gop_epochs(
        &pictures
            .iter()
            .zip(picture_epochs)
            .map(|(picture, epoch)| (epoch, picture.temporal_reference))
            .collect::<Vec<_>>(),
    );
    for (picture, display_index) in pictures.iter_mut().zip(display_indices) {
        picture.display_index = display_index;
    }
    Ok(StreamSyntax { pictures })
}

fn display_indices_from_gop_epochs(pictures: &[(usize, u16)]) -> Vec<usize> {
    let mut indices = Vec::with_capacity(pictures.len());
    let mut current_epoch = pictures.first().map(|(epoch, _)| *epoch);
    let mut display_base = 0usize;
    let mut group_max = 0usize;
    for &(epoch, temporal_reference) in pictures {
        if current_epoch.is_some_and(|current| current != epoch) {
            display_base += group_max + 1;
            group_max = 0;
            current_epoch = Some(epoch);
        }
        let relative = usize::from(temporal_reference);
        group_max = group_max.max(relative);
        indices.push(display_base + relative);
    }
    indices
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

fn sequence_matrices(sequence: &Mpeg2Sequence) -> QuantiserMatrixState {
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
    QuantiserMatrixState {
        intra_luma: intra,
        non_intra_luma: non_intra,
        intra_chroma: intra,
        non_intra_chroma: non_intra,
    }
}

fn apply_quant_matrix_extensions(
    picture: &[u8],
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

#[cfg(test)]
mod tests {
    use super::{display_indices_from_gop_epochs, parse_syntax, SyntaxError};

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
    fn explicit_gop_boundaries_map_open_gop_leading_b_frames() {
        // The second GOP is open: its future I anchor (tr=2) occurs in the
        // bitstream before the leading B pictures (tr=0,1).
        let coded = [
            (0, 0),
            (0, 3),
            (0, 1),
            (0, 2),
            (1, 2),
            (1, 0),
            (1, 1),
            (1, 5),
            (1, 3),
            (1, 4),
        ];
        assert_eq!(
            display_indices_from_gop_epochs(&coded),
            vec![0, 3, 1, 2, 6, 4, 5, 9, 7, 8]
        );
    }
}
