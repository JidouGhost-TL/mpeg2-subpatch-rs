use std::collections::BTreeMap;

use crate::limits::Limits;
use crate::start_codes;
use oxideav_mpeg12video::picture_header::{Mpeg2PictureHeader, PictureCodingType};
use oxideav_mpeg12video::sequence_extension::Mpeg2Sequence;
use oxideav_mpeg12video::slice_header::{SliceContext, SliceHeader};
use oxideav_mpeg12video::slice_macroblock_walk::{
    reconstruct_slice_motion_vectors, walk_slice_at, SliceWalkContext,
};

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CensusError {
    #[error("invalid MPEG-2 elementary stream: {0}")]
    Bitstream(#[from] oxideav_mpeg12video::Error),
    #[error("MPEG-2 picture at {offset:#x} has no active sequence header")]
    MissingSequence { offset: usize },
    #[error("MPEG-2 stream exceeds configured {limit} limit ({actual} > {max})")]
    LimitExceeded {
        limit: &'static str,
        actual: usize,
        max: usize,
    },
}

/// The six flags represented by MPEG-2 Tables B-2, B-3, and B-4.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct MacroblockMode {
    pub quant: bool,
    pub motion_forward: bool,
    pub motion_backward: bool,
    pub pattern: bool,
    pub intra: bool,
    pub spatial_temporal_weight: bool,
}

/// Syntax coverage observed while fully walking an elementary stream.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct StreamCensus {
    pub pictures: usize,
    pub intra_pictures: usize,
    pub predictive_pictures: usize,
    pub bidirectional_pictures: usize,
    pub slices: usize,
    pub coded_macroblocks: usize,
    pub signalled_skipped_macroblocks: usize,
    pub quantiser_overrides: usize,
    pub field_dct_macroblocks: usize,
    pub explicit_motion_type_macroblocks: usize,
    pub max_abs_horizontal_half_pel: i32,
    pub max_abs_vertical_half_pel: i32,
    pub modes: BTreeMap<MacroblockMode, usize>,
}

/// Fully parse every picture, slice, macroblock, coefficient block, and motion
/// vector in an MPEG-2 elementary stream, returning an aggregate syntax census,
/// using [`Limits::default`].
///
/// This is intentionally stricter than a start-code inventory: a stream only
/// contributes a mode after the block VLCs and reconstructed motion vectors
/// for that macroblock have also parsed successfully.
pub fn census(bytes: &[u8]) -> Result<StreamCensus, CensusError> {
    census_with_limits(bytes, Limits::default())
}

/// Perform a full syntax census with explicit resource [`Limits`].
pub fn census_with_limits(bytes: &[u8], limits: Limits) -> Result<StreamCensus, CensusError> {
    if bytes.len() > limits.max_input_bytes {
        return Err(CensusError::LimitExceeded {
            limit: "max_input_bytes",
            actual: bytes.len(),
            max: limits.max_input_bytes,
        });
    }
    let mut iter = start_codes(bytes).peekable();
    let mut active_sequence: Option<Mpeg2Sequence> = None;
    let mut result = StreamCensus::default();

    while let Some((offset, code)) = iter.next() {
        if code == 0xb3 {
            let sequence = Mpeg2Sequence::from_buf(&bytes[offset..])?;
            let width = usize::from(sequence.horizontal_size);
            let height = usize::from(sequence.vertical_size);
            if width > limits.max_width {
                return Err(CensusError::LimitExceeded {
                    limit: "max_width",
                    actual: width,
                    max: limits.max_width,
                });
            }
            if height > limits.max_height {
                return Err(CensusError::LimitExceeded {
                    limit: "max_height",
                    actual: height,
                    max: limits.max_height,
                });
            }
            active_sequence = Some(sequence);
            continue;
        }
        if code != 0x00 {
            continue;
        }
        if result.pictures >= limits.max_pictures {
            return Err(CensusError::LimitExceeded {
                limit: "max_pictures",
                actual: result.pictures + 1,
                max: limits.max_pictures,
            });
        }
        let sequence = active_sequence
            .as_ref()
            .ok_or(CensusError::MissingSequence { offset })?;
        let mut slice_codes = Vec::new();
        let mut seen_slices = result.slices;
        let boundary = loop {
            match iter.peek().copied() {
                Some((at, 0x00 | 0xb3 | 0xb7 | 0xb8)) => {
                    break at;
                }
                Some((at, next_code)) => {
                    iter.next();
                    if (1..=0xaf).contains(&next_code) {
                        seen_slices = seen_slices.saturating_add(1);
                        if seen_slices > limits.max_slices {
                            return Err(CensusError::LimitExceeded {
                                limit: "max_slices",
                                actual: seen_slices,
                                max: limits.max_slices,
                            });
                        }
                        slice_codes
                            .try_reserve(1)
                            .map_err(|_| CensusError::LimitExceeded {
                                limit: "max_slices",
                                actual: seen_slices,
                                max: limits.max_slices,
                            })?;
                        slice_codes.push((at, next_code));
                    }
                }
                None => break bytes.len(),
            }
        };
        let picture_end = (boundary + 4).min(bytes.len());
        let picture = &bytes[offset..picture_end];
        let (header, extension) = Mpeg2PictureHeader::parse_with_extension(picture)?;

        result.pictures += 1;
        match header.picture_coding_type {
            PictureCodingType::Intra => result.intra_pictures += 1,
            PictureCodingType::Predictive => result.predictive_pictures += 1,
            PictureCodingType::Bidirectional => result.bidirectional_pictures += 1,
            PictureCodingType::DcIntra => unreachable!("MPEG-2 parser rejects D pictures"),
        }

        let mb_width = usize::from(sequence.horizontal_size).div_ceil(16) as u32;
        let slice_context = SliceContext::non_scalable(u32::from(sequence.vertical_size));
        for (slice_index, (slice_at, _)) in slice_codes.iter().enumerate() {
            let next = slice_codes
                .get(slice_index + 1)
                .map_or(boundary, |(at, _)| *at);
            let slice_end = (next + 4).min(bytes.len());
            let slice = &bytes[*slice_at..slice_end];
            let slice_header = SliceHeader::parse(slice, slice_context)?;
            let context = SliceWalkContext::first_slice_with_block_decoding(
                mb_width,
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
            );
            let walk = walk_slice_at(slice, slice_header.body_bit_position, context)?;
            let motion = reconstruct_slice_motion_vectors(&walk, &context)?;
            result.slices += 1;
            result.coded_macroblocks += walk.macroblocks.len();

            for (macroblock, motion) in walk.macroblocks.iter().zip(&motion.records) {
                result.signalled_skipped_macroblocks +=
                    macroblock.skipped_macroblock_count as usize;
                result.quantiser_overrides += usize::from(macroblock.macroblock_quant_present);
                result.field_dct_macroblocks += usize::from(macroblock.dct_type == Some(true));
                result.explicit_motion_type_macroblocks +=
                    usize::from(macroblock.motion_type.is_some());
                let kind = &macroblock.macroblock_type;
                let mode = MacroblockMode {
                    quant: kind.macroblock_quant,
                    motion_forward: kind.macroblock_motion_forward,
                    motion_backward: kind.macroblock_motion_backward,
                    pattern: kind.macroblock_pattern,
                    intra: kind.macroblock_intra,
                    spatial_temporal_weight: kind.spatial_temporal_weight_code_flag,
                };
                *result.modes.entry(mode).or_default() += 1;
                for vector in motion
                    .reconstructed
                    .forward
                    .iter()
                    .chain(&motion.reconstructed.backward)
                    .flatten()
                {
                    result.max_abs_horizontal_half_pel = result
                        .max_abs_horizontal_half_pel
                        .max(vector.horizontal.vector_prime.abs());
                    result.max_abs_vertical_half_pel = result
                        .max_abs_vertical_half_pel
                        .max(vector.vertical.vector_prime.abs());
                }
            }
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_sequence_precedes_picture_payload_validation() {
        let bytes = [0xff, 0, 0, 1, 0x00, 0, 0, 1, 0xb3];
        assert!(matches!(
            census(&bytes),
            Err(CensusError::MissingSequence { offset: 1 })
        ));
    }

    #[test]
    fn malformed_active_sequence_precedes_later_picture() {
        let bytes = [0, 0, 1, 0xb3, 0, 0, 1, 0x00];
        assert!(matches!(census(&bytes), Err(CensusError::Bitstream(_))));
    }
}
