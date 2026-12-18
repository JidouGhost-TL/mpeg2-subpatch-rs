use oxideav_core::bits::BitWriter;
use oxideav_mpeg12video::coded_block_pattern::encode_cbp420;
use oxideav_mpeg12video::forward_dct::fdct_8x8;
use oxideav_mpeg12video::forward_quant::forward_quantise_block;
use oxideav_mpeg12video::frame_assembly::block_placement;
use oxideav_mpeg12video::idct::idct_8x8_from_i32;
use oxideav_mpeg12video::inter_reconstruction::predict_frame_macroblock_planes;
use oxideav_mpeg12video::motion_vector::encode_motion_component;
use oxideav_mpeg12video::mpeg2_block_dc::ColourComponent;
use oxideav_mpeg12video::mpeg2_dct_coeff::{
    encode_dct_coeff, encode_end_of_block, CoefficientPosition, TableSelection,
};
use oxideav_mpeg12video::mpeg2_dequantize::{
    inverse_quantise_block, quantiser_scale, BlockCoding, DEFAULT_NON_INTRA_WEIGHT,
};
use oxideav_mpeg12video::mpeg2_inverse_scan::inverse_scan_table;
use oxideav_mpeg12video::mpeg2_macroblock_blocks::{block_component, block_count};
use oxideav_mpeg12video::pmv::vector_range;
use oxideav_mpeg12video::sequence_extension::ChromaFormat;
use oxideav_mpeg12video::stream_writer::write_slice_header_in;

use crate::limits::{frame_planes_match_coded_geometry, quantiser_matrix_is_valid};
use crate::{EncodeError, FrameBuffer, FrameMotion, PictureCodingType, ReferenceFrames};

/// Picture state needed to rewrite one frame-predicted 4:2:0 inter slice.
#[derive(Debug, Clone, Copy)]
pub struct InterSliceParams<'a> {
    pub picture_coding_type: PictureCodingType,
    pub width: usize,
    pub height: usize,
    pub chroma_format: ChromaFormat,
    pub frame_pred_frame_dct: bool,
    pub q_scale_type: bool,
    pub alternate_scan: bool,
    pub forward_f_code_horizontal: u8,
    pub forward_f_code_vertical: u8,
    pub backward_f_code_horizontal: u8,
    pub backward_f_code_vertical: u8,
    /// Active §7.4.2.1 non-intra matrix in raster `[v][u]` order.
    pub non_intra_weight: &'a [[u8; 8]; 8],
}

impl InterSliceParams<'static> {
    pub fn defaults(picture_coding_type: PictureCodingType, width: usize, height: usize) -> Self {
        Self {
            picture_coding_type,
            width,
            height,
            chroma_format: ChromaFormat::Yuv420,
            frame_pred_frame_dct: true,
            q_scale_type: false,
            alternate_scan: false,
            forward_f_code_horizontal: 1,
            forward_f_code_vertical: 1,
            backward_f_code_horizontal: 1,
            backward_f_code_vertical: 1,
            non_intra_weight: &DEFAULT_NON_INTRA_WEIGHT,
        }
    }
}

/// Rewrite one complete macroblock row using `motions` as initial per-macroblock
/// candidates.
///
/// For each macroblock, the encoder evaluates the supplied candidate alongside
/// legal zero-motion and single-direction alternatives, choosing the candidate
/// with the lowest prediction squared error against `target`.
///
/// `reconstruction` must initially contain the picture produced by the source
/// slice bytes against the *patched* references. The function overwrites this
/// row with the samples its returned slice will reconstruct, allowing the
/// caller to carry the exact patched anchor into the next coded picture.
pub fn encode_inter_slice(
    target: &FrameBuffer,
    reconstruction: &mut FrameBuffer,
    references: ReferenceFrames<'_>,
    params: InterSliceParams<'_>,
    mb_row: usize,
    quantiser_scale_code: u8,
    motions: &[FrameMotion],
) -> Result<Vec<u8>, EncodeError> {
    encode_inter_slice_impl(
        target,
        reconstruction,
        references,
        params,
        mb_row,
        quantiser_scale_code,
        motions,
        true,
        SkipPolicy::AllInterPictures,
    )
}

pub(crate) fn encode_inter_slice_with_selected_motions(
    target: &FrameBuffer,
    reconstruction: &mut FrameBuffer,
    references: ReferenceFrames<'_>,
    params: InterSliceParams<'_>,
    mb_row: usize,
    quantiser_scale_code: u8,
    motions: &[FrameMotion],
) -> Result<Vec<u8>, EncodeError> {
    encode_inter_slice_impl(
        target,
        reconstruction,
        references,
        params,
        mb_row,
        quantiser_scale_code,
        motions,
        false,
        SkipPolicy::AllInterPictures,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SkipPolicy {
    /// Conformance-harness reference form: keep B-picture macroblocks
    /// explicit while retaining ordinary P-picture address gaps.
    #[cfg(test)]
    PredictiveOnly,
    /// Use H.262 address gaps in both inter-picture types, subject to the
    /// prediction-footprint check at each skipped macroblock.
    AllInterPictures,
}

impl SkipPolicy {
    fn allows(self, picture_type: PictureCodingType) -> bool {
        match picture_type {
            PictureCodingType::Predictive => true,
            PictureCodingType::Bidirectional => self == Self::AllInterPictures,
            PictureCodingType::Intra | PictureCodingType::DcIntra => false,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_inter_slice_impl(
    target: &FrameBuffer,
    reconstruction: &mut FrameBuffer,
    references: ReferenceFrames<'_>,
    params: InterSliceParams<'_>,
    mb_row: usize,
    quantiser_scale_code: u8,
    motions: &[FrameMotion],
    select_motions: bool,
    skip_policy: SkipPolicy,
) -> Result<Vec<u8>, EncodeError> {
    if !params.frame_pred_frame_dct {
        return Err(EncodeError::FieldDct);
    }
    if params.chroma_format != ChromaFormat::Yuv420
        || !frame_planes_match_coded_geometry(
            target,
            params.width,
            params.height,
            params.chroma_format,
            true,
        )
        || !frame_planes_match_coded_geometry(
            reconstruction,
            params.width,
            params.height,
            params.chroma_format,
            true,
        )
        || references.forward.is_some_and(|reference| {
            !frame_planes_match_coded_geometry(
                reference,
                params.width,
                params.height,
                params.chroma_format,
                true,
            )
        })
        || references.backward.is_some_and(|reference| {
            !frame_planes_match_coded_geometry(
                reference,
                params.width,
                params.height,
                params.chroma_format,
                true,
            )
        })
    {
        return Err(EncodeError::Geometry);
    }
    if !quantiser_matrix_is_valid(params.non_intra_weight) {
        return Err(EncodeError::ZeroQuantiserWeight);
    }
    if !matches!(
        params.picture_coding_type,
        PictureCodingType::Predictive | PictureCodingType::Bidirectional
    ) {
        return Err(EncodeError::PictureType);
    }
    let mb_width = params.width.div_ceil(16);
    let mb_rows = params.height.div_ceil(16);
    if mb_row >= mb_rows {
        return Err(EncodeError::Row {
            row: mb_row,
            rows: mb_rows,
        });
    }
    if motions.len() != mb_width {
        return Err(EncodeError::MotionCount {
            actual: motions.len(),
            expected: mb_width,
        });
    }
    let qscale = quantiser_scale(quantiser_scale_code, params.q_scale_type)?;
    let vertical_size = u32::try_from(params.height).map_err(|_| EncodeError::Geometry)?;
    let mb_row_u32 = u32::try_from(mb_row).map_err(|_| EncodeError::Geometry)?;
    let mut writer = BitWriter::new();
    write_slice_header_in(&mut writer, mb_row_u32, quantiser_scale_code, vertical_size);
    let mut forward_predictor = (0i32, 0i32);
    let mut backward_predictor = (0i32, 0i32);
    let mut previous_coded_motion = None;
    let mut pending_skips = 0usize;

    for (mb_col, &source_motion) in motions.iter().enumerate() {
        validate_motion_for_macroblock(params, mb_col, mb_row, source_motion)?;
        let (motion, mut encoded) = if select_motions {
            select_macroblock_motion(
                target,
                reconstruction,
                references,
                params,
                mb_col,
                mb_row,
                source_motion,
                qscale,
            )?
        } else {
            (
                source_motion,
                analyse_macroblock(
                    target,
                    reconstruction,
                    references,
                    params,
                    mb_col,
                    mb_row,
                    source_motion,
                    qscale,
                )?,
            )
        };

        let is_boundary = mb_col == 0 || mb_col + 1 == mb_width;
        // An address gap can carry a right-edge-safe B-picture vector into an
        // unsafe later column, so validate the implied prediction at every
        // skipped position rather than only where the vector was established.
        let skip_motion = (!is_boundary && skip_policy.allows(params.picture_coding_type))
            .then(|| {
                implied_skip_motion(
                    params.picture_coding_type,
                    previous_coded_motion,
                    forward_predictor,
                    backward_predictor,
                )
            })
            .flatten()
            .filter(|&motion| {
                frame_prediction_is_in_bounds(params.width, params.height, mb_col, mb_row, motion)
            });
        let skip = if let Some(skip_motion) = skip_motion {
            if skip_motion == motion {
                encoded.cbp == 0
            } else {
                let skip_encoded = analyse_macroblock(
                    target,
                    reconstruction,
                    references,
                    params,
                    mb_col,
                    mb_row,
                    skip_motion,
                    qscale,
                )?;
                if skip_encoded.cbp == 0 {
                    encoded = skip_encoded;
                    true
                } else {
                    false
                }
            }
        } else {
            false
        };
        if skip {
            // ISO/IEC 13818-2 (H.262) §7.6.6: evaluate the implicit
            // skip prediction as its own coding candidate. A skipped P
            // macroblock uses zero forward motion and resets its PMVs; a
            // skipped B macroblock inherits the previous coded direction
            // and reads its vectors from the unchanged PMVs. FFmpeg's
            // `mpeg12enc.c::mpeg1_encode_mb_internal` applies the same
            // zero-CBP test and likewise keeps the first and final slice
            // macroblocks coded so the address gap has a following
            // codeword.
            pending_skips += 1;
            if params.picture_coding_type == PictureCodingType::Predictive {
                forward_predictor = (0, 0);
                backward_predictor = (0, 0);
            }
            reconstruct_macroblock(
                reconstruction,
                mb_col,
                mb_row,
                &encoded.luma_prediction,
                &encoded.cb_prediction,
                &encoded.cr_prediction,
                &encoded.blocks,
            );
            continue;
        }

        let cbp = encoded.cbp;
        let blocks = encoded.blocks;
        write_macroblock_address_increment(&mut writer, pending_skips + 1);
        pending_skips = 0;
        write_macroblock_payload(
            &mut writer,
            params,
            motion,
            cbp,
            &blocks,
            &mut forward_predictor,
            &mut backward_predictor,
        )?;
        reconstruct_macroblock(
            reconstruction,
            mb_col,
            mb_row,
            &encoded.luma_prediction,
            &encoded.cb_prediction,
            &encoded.cr_prediction,
            &blocks,
        );
        previous_coded_motion = Some(motion);
    }
    writer.align_to_byte_zero();
    Ok(writer.finish())
}

fn implied_skip_motion(
    picture_type: PictureCodingType,
    previous_coded_motion: Option<FrameMotion>,
    forward_predictor: (i32, i32),
    backward_predictor: (i32, i32),
) -> Option<FrameMotion> {
    match picture_type {
        PictureCodingType::Predictive => {
            Some(FrameMotion::forward(crate::MotionVectorPel::new(0, 0)))
        }
        PictureCodingType::Bidirectional => previous_coded_motion.map(|previous| FrameMotion {
            forward: previous
                .forward
                .map(|_| crate::MotionVectorPel::new(forward_predictor.0, forward_predictor.1)),
            backward: previous
                .backward
                .map(|_| crate::MotionVectorPel::new(backward_predictor.0, backward_predictor.1)),
        }),
        PictureCodingType::Intra | PictureCodingType::DcIntra => None,
    }
}

/// H.262 §7.6.3.8 makes this a semantic bitstream restriction, not a
/// decoder error-concealment choice: reconstructed motion vectors must not
/// refer outside the coded picture. The check belongs at the *use site* of an
/// implicit B-picture vector because a vector valid for the previous coded
/// macroblock can cross the boundary after an address gap reuses it.
///
/// <https://www.itu.int/rec/T-REC-H.262-199507-S/en>
fn frame_prediction_is_in_bounds(
    width: usize,
    height: usize,
    mb_col: usize,
    mb_row: usize,
    motion: FrameMotion,
) -> bool {
    let coded_width = width.div_ceil(16) * 16;
    let coded_height = height.div_ceil(16) * 16;
    [motion.forward, motion.backward]
        .into_iter()
        .flatten()
        .all(|vector| {
            prediction_axis_is_in_bounds(mb_col, coded_width, vector.horizontal)
                && prediction_axis_is_in_bounds(mb_row, coded_height, vector.vertical)
        })
}

fn prediction_axis_is_in_bounds(mb_position: usize, coded_size: usize, half_pel: i32) -> bool {
    let integer_offset = half_pel.div_euclid(2);
    let interpolation_sample = half_pel.rem_euclid(2);
    let first = i64::try_from(mb_position * 16).expect("macroblock position fits i64")
        + i64::from(integer_offset);
    let last = first + 15 + i64::from(interpolation_sample);
    first >= 0 && last < i64::try_from(coded_size).expect("picture size fits i64")
}

pub(crate) fn select_inter_slice_motions(
    target: &FrameBuffer,
    reconstruction: &FrameBuffer,
    references: ReferenceFrames<'_>,
    params: InterSliceParams<'_>,
    mb_row: usize,
    motions: &[FrameMotion],
) -> Result<Vec<FrameMotion>, EncodeError> {
    if params.chroma_format != ChromaFormat::Yuv420
        || !frame_planes_match_coded_geometry(
            target,
            params.width,
            params.height,
            params.chroma_format,
            true,
        )
        || !frame_planes_match_coded_geometry(
            reconstruction,
            params.width,
            params.height,
            params.chroma_format,
            true,
        )
        || references.forward.is_some_and(|reference| {
            !frame_planes_match_coded_geometry(
                reference,
                params.width,
                params.height,
                params.chroma_format,
                true,
            )
        })
        || references.backward.is_some_and(|reference| {
            !frame_planes_match_coded_geometry(
                reference,
                params.width,
                params.height,
                params.chroma_format,
                true,
            )
        })
    {
        return Err(EncodeError::Geometry);
    }
    if !quantiser_matrix_is_valid(params.non_intra_weight) {
        return Err(EncodeError::ZeroQuantiserWeight);
    }
    let mb_width = params.width.div_ceil(16);
    if motions.len() != mb_width {
        return Err(EncodeError::MotionCount {
            actual: motions.len(),
            expected: mb_width,
        });
    }
    motions
        .iter()
        .enumerate()
        .map(|(mb_col, &source_motion)| {
            validate_motion_for_macroblock(params, mb_col, mb_row, source_motion)?;
            select_macroblock_motion_mode(
                target,
                reconstruction,
                references,
                params,
                mb_col,
                mb_row,
                source_motion,
            )
        })
        .collect()
}

struct MacroblockEncoding {
    luma_prediction: Vec<u8>,
    cb_prediction: Vec<u8>,
    cr_prediction: Vec<u8>,
    blocks: Vec<EncodedBlock>,
    cbp: u8,
}

#[allow(clippy::too_many_arguments)]
fn select_macroblock_motion(
    target: &FrameBuffer,
    reconstruction: &FrameBuffer,
    references: ReferenceFrames<'_>,
    params: InterSliceParams<'_>,
    mb_col: usize,
    mb_row: usize,
    source_motion: FrameMotion,
    qscale: u8,
) -> Result<(FrameMotion, MacroblockEncoding), EncodeError> {
    let motion = select_macroblock_motion_mode(
        target,
        reconstruction,
        references,
        params,
        mb_col,
        mb_row,
        source_motion,
    )?;
    let encoded = analyse_macroblock(
        target,
        reconstruction,
        references,
        params,
        mb_col,
        mb_row,
        motion,
        qscale,
    )?;
    Ok((motion, encoded))
}

#[allow(clippy::too_many_arguments)]
fn select_macroblock_motion_mode(
    target: &FrameBuffer,
    reconstruction: &FrameBuffer,
    references: ReferenceFrames<'_>,
    params: InterSliceParams<'_>,
    mb_col: usize,
    mb_row: usize,
    source_motion: FrameMotion,
) -> Result<FrameMotion, EncodeError> {
    let zero = crate::MotionVectorPel::new(0, 0);
    let mut candidates = Vec::with_capacity(7);
    candidates.push(source_motion);
    if params.picture_coding_type == PictureCodingType::Predictive {
        candidates.push(FrameMotion::forward(zero));
    } else {
        if let Some(forward) = source_motion.forward {
            candidates.push(FrameMotion::forward(forward));
        }
        if let Some(backward) = source_motion.backward {
            candidates.push(FrameMotion::backward(backward));
        }
        candidates.extend([
            FrameMotion::bidirectional(zero, zero),
            FrameMotion::forward(zero),
            FrameMotion::backward(zero),
        ]);
    }
    candidates.dedup();

    let mut best = None;
    for motion in candidates {
        let (luma, cb, cr) =
            predict_frame_macroblock_planes(reconstruction, references, mb_col, mb_row, motion)
                .map_err(EncodeError::Prediction)?;
        let error = prediction_squared_error(target, mb_col, mb_row, &luma, &cb, &cr);
        if best
            .as_ref()
            .is_none_or(|(best_error, _)| error < *best_error)
        {
            best = Some((error, motion));
        }
    }
    Ok(best.expect("at least the source motion is a candidate").1)
}

fn prediction_squared_error(
    target: &FrameBuffer,
    mb_col: usize,
    mb_row: usize,
    luma: &[u8],
    cb: &[u8],
    cr: &[u8],
) -> u64 {
    [
        (&target.y, luma, 16, mb_col * 16, mb_row * 16),
        (&target.cb, cb, 8, mb_col * 8, mb_row * 8),
        (&target.cr, cr, 8, mb_col * 8, mb_row * 8),
    ]
    .into_iter()
    .map(|(plane, prediction, width, origin_x, origin_y)| {
        let mut error = 0u64;
        for local_y in 0..width {
            for local_x in 0..width {
                let Some(sample) = plane.get(origin_x + local_x, origin_y + local_y) else {
                    continue;
                };
                let difference =
                    i32::from(sample) - i32::from(prediction[local_y * width + local_x]);
                error += u64::try_from(difference * difference).expect("square is non-negative");
            }
        }
        error
    })
    .sum()
}

fn write_macroblock_payload(
    writer: &mut BitWriter,
    params: InterSliceParams<'_>,
    motion: FrameMotion,
    cbp: u8,
    blocks: &[EncodedBlock],
    forward_predictor: &mut (i32, i32),
    backward_predictor: &mut (i32, i32),
) -> Result<(), EncodeError> {
    write_macroblock_type(writer, params.picture_coding_type, motion, cbp != 0);
    if let Some(vector) = motion.forward {
        write_motion(
            writer,
            vector.horizontal,
            vector.vertical,
            forward_predictor,
            params.forward_f_code_horizontal,
            params.forward_f_code_vertical,
        )?;
    }
    if let Some(vector) = motion.backward {
        write_motion(
            writer,
            vector.horizontal,
            vector.vertical,
            backward_predictor,
            params.backward_f_code_horizontal,
            params.backward_f_code_vertical,
        )?;
    }
    if cbp != 0 {
        encode_cbp420(writer, cbp);
        for block in blocks {
            if let Some(quantised) = &block.quantised {
                write_coefficients(writer, quantised, params.alternate_scan);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn analyse_macroblock(
    target: &FrameBuffer,
    reconstruction: &FrameBuffer,
    references: ReferenceFrames<'_>,
    params: InterSliceParams<'_>,
    mb_col: usize,
    mb_row: usize,
    motion: FrameMotion,
    qscale: u8,
) -> Result<MacroblockEncoding, EncodeError> {
    let (luma_prediction, cb_prediction, cr_prediction) =
        predict_frame_macroblock_planes(reconstruction, references, mb_col, mb_row, motion)
            .map_err(EncodeError::Prediction)?;
    let mut blocks = Vec::with_capacity(6);
    let mut cbp = 0u8;
    for block_index in 0..block_count(params.chroma_format) {
        let placement = block_placement(block_index, params.chroma_format, mb_col, mb_row, false)
            .ok_or(EncodeError::Geometry)?;
        let component =
            block_component(block_index, params.chroma_format).ok_or(EncodeError::Geometry)?;
        let (target_plane, prediction, prediction_width, origin_x, origin_y) = match component {
            ColourComponent::Y => (&target.y, &luma_prediction, 16, mb_col * 16, mb_row * 16),
            ColourComponent::Cb => (&target.cb, &cb_prediction, 8, mb_col * 8, mb_row * 8),
            ColourComponent::Cr => (&target.cr, &cr_prediction, 8, mb_col * 8, mb_row * 8),
        };
        let residual = gather_residual(
            target_plane,
            prediction,
            prediction_width,
            placement.base_x,
            placement.base_y,
            placement.base_x - origin_x,
            placement.base_y - origin_y,
        );
        let block = quantise_residual(
            &residual,
            qscale,
            params.non_intra_weight,
            params.alternate_scan,
        );
        if block.quantised.is_some() {
            cbp |= 1 << (5 - block_index);
        }
        blocks.push(block);
    }
    Ok(MacroblockEncoding {
        luma_prediction,
        cb_prediction,
        cr_prediction,
        blocks,
        cbp,
    })
}

/// Write ISO/IEC 13818-2 Annex B Table B-1, including +33 escapes.
#[allow(clippy::unusual_byte_groupings)]
fn write_macroblock_address_increment(writer: &mut BitWriter, mut increment: usize) {
    debug_assert!(increment > 0);
    while increment > 33 {
        writer.write_u32(0b0000_0001_000, 11);
        increment -= 33;
    }
    const VLC: [(u16, u8); 33] = [
        (0b1, 1),
        (0b011, 3),
        (0b010, 3),
        (0b0011, 4),
        (0b0010, 4),
        (0b00011, 5),
        (0b00010, 5),
        (0b0000_111, 7),
        (0b0000_110, 7),
        (0b0000_1011, 8),
        (0b0000_1010, 8),
        (0b0000_1001, 8),
        (0b0000_1000, 8),
        (0b0000_0111, 8),
        (0b0000_0110, 8),
        (0b0000_0101_11, 10),
        (0b0000_0101_10, 10),
        (0b0000_0101_01, 10),
        (0b0000_0101_00, 10),
        (0b0000_0100_11, 10),
        (0b0000_0100_10, 10),
        (0b0000_0100_011, 11),
        (0b0000_0100_010, 11),
        (0b0000_0100_001, 11),
        (0b0000_0100_000, 11),
        (0b0000_0011_111, 11),
        (0b0000_0011_110, 11),
        (0b0000_0011_101, 11),
        (0b0000_0011_100, 11),
        (0b0000_0011_011, 11),
        (0b0000_0011_010, 11),
        (0b0000_0011_001, 11),
        (0b0000_0011_000, 11),
    ];
    let (code, bits) = VLC[increment - 1];
    writer.write_u32(u32::from(code), u32::from(bits));
}

fn validate_motion_for_macroblock(
    params: InterSliceParams<'_>,
    mb_col: usize,
    mb_row: usize,
    motion: FrameMotion,
) -> Result<(), EncodeError> {
    validate_motion(params.picture_coding_type, motion)?;
    if let Some(forward) = motion.forward {
        validate_motion_component_range(forward.horizontal, params.forward_f_code_horizontal)?;
        validate_motion_component_range(forward.vertical, params.forward_f_code_vertical)?;
    }
    if let Some(backward) = motion.backward {
        validate_motion_component_range(backward.horizontal, params.backward_f_code_horizontal)?;
        validate_motion_component_range(backward.vertical, params.backward_f_code_vertical)?;
    }
    if !frame_prediction_is_in_bounds(params.width, params.height, mb_col, mb_row, motion) {
        return Err(EncodeError::MotionOutOfBounds { mb_col, mb_row });
    }
    Ok(())
}

fn validate_motion_component_range(value: i32, f_code: u8) -> Result<(), EncodeError> {
    let (low, high, _) = vector_range(f_code)?;
    if value < low || value > high {
        return Err(EncodeError::MotionOutOfRange {
            value: i64::from(value),
            f_code,
        });
    }
    Ok(())
}

fn validate_motion(
    picture_type: PictureCodingType,
    motion: FrameMotion,
) -> Result<(), EncodeError> {
    let legal = match picture_type {
        PictureCodingType::Intra => false,
        PictureCodingType::Predictive => motion.forward.is_some() && motion.backward.is_none(),
        PictureCodingType::Bidirectional => motion.forward.is_some() || motion.backward.is_some(),
        PictureCodingType::DcIntra => false,
    };
    if legal {
        Ok(())
    } else {
        Err(EncodeError::MotionMode)
    }
}

fn write_macroblock_type(
    writer: &mut BitWriter,
    picture_type: PictureCodingType,
    motion: FrameMotion,
    coded: bool,
) {
    match picture_type {
        PictureCodingType::Predictive => {
            writer.write_u32(1, if coded { 1 } else { 3 });
        }
        PictureCodingType::Bidirectional => {
            let (code, bits) = match (motion.forward.is_some(), motion.backward.is_some(), coded) {
                (true, true, false) => (0b10, 2),
                (true, true, true) => (0b11, 2),
                (false, true, false) => (0b010, 3),
                (false, true, true) => (0b011, 3),
                (true, false, false) => (0b0010, 4),
                (true, false, true) => (0b0011, 4),
                _ => unreachable!("motion mode was validated"),
            };
            writer.write_u32(code, bits);
        }
        PictureCodingType::Intra | PictureCodingType::DcIntra => {
            unreachable!("picture type was validated")
        }
    }
}

fn write_motion(
    writer: &mut BitWriter,
    horizontal: i32,
    vertical: i32,
    predictor: &mut (i32, i32),
    horizontal_f_code: u8,
    vertical_f_code: u8,
) -> Result<(), EncodeError> {
    let delta_h = i64::from(horizontal) - i64::from(predictor.0);
    let delta_v = i64::from(vertical) - i64::from(predictor.1);
    encode_motion_component(
        writer,
        wrap_delta(delta_h, horizontal_f_code)?,
        horizontal_f_code,
    );
    encode_motion_component(
        writer,
        wrap_delta(delta_v, vertical_f_code)?,
        vertical_f_code,
    );
    *predictor = (horizontal, vertical);
    Ok(())
}

fn wrap_delta(mut delta: i64, f_code: u8) -> Result<i32, EncodeError> {
    let (low, high, range) = vector_range(f_code)?;
    let low = i64::from(low);
    let high = i64::from(high);
    let range = i64::from(range);
    if delta < low {
        delta += range;
    } else if delta > high {
        delta -= range;
    }
    if delta < low || delta > high {
        return Err(EncodeError::MotionOutOfRange {
            value: delta,
            f_code,
        });
    }
    i32::try_from(delta).map_err(|_| EncodeError::MotionOutOfRange {
        value: delta,
        f_code,
    })
}

struct EncodedBlock {
    quantised: Option<[[i32; 8]; 8]>,
    reconstructed_residual: [[i16; 8]; 8],
}

fn gather_residual(
    target: &crate::Plane,
    prediction: &[u8],
    prediction_width: usize,
    base_x: usize,
    base_y: usize,
    local_x: usize,
    local_y: usize,
) -> [[i16; 8]; 8] {
    let mut residual = [[0i16; 8]; 8];
    for (y, row) in residual.iter_mut().enumerate() {
        for (x, sample) in row.iter_mut().enumerate() {
            let target = target
                .get(
                    (base_x + x).min(target.width().saturating_sub(1)),
                    (base_y + y).min(target.height().saturating_sub(1)),
                )
                .unwrap_or(0);
            *sample = i16::from(target)
                - i16::from(prediction[(local_y + y) * prediction_width + local_x + x]);
        }
    }
    residual
}

fn quantise_residual(
    residual: &[[i16; 8]; 8],
    qscale: u8,
    weight: &[[u8; 8]; 8],
    _alternate_scan: bool,
) -> EncodedBlock {
    let transformed = fdct_8x8(residual);
    let mut quantised =
        forward_quantise_block(&transformed, BlockCoding::NonIntra, weight, qscale, 1);
    // Table B-14/B-15 escape levels are bounded to the MPEG-2 12-bit
    // coefficient domain. Clamp before both writing and inverse quantising
    // so the encoder-side reference is reconstructed from exactly the
    // coefficients placed in the bitstream.
    for level in quantised.iter_mut().flatten() {
        *level = (*level).clamp(-2047, 2047);
    }
    if quantised
        .iter()
        .flatten()
        .all(|&coefficient| coefficient == 0)
    {
        EncodedBlock {
            quantised: None,
            reconstructed_residual: [[0; 8]; 8],
        }
    } else {
        let inverse = inverse_quantise_block(&quantised, BlockCoding::NonIntra, weight, qscale, 1);
        EncodedBlock {
            quantised: Some(quantised),
            reconstructed_residual: idct_8x8_from_i32(&inverse),
        }
    }
}

fn write_coefficients(writer: &mut BitWriter, quantised: &[[i32; 8]; 8], alternate_scan: bool) {
    let mut run = 0u8;
    let mut first = true;
    for &(v, u) in inverse_scan_table(alternate_scan) {
        let level = quantised[v as usize][u as usize];
        if level == 0 {
            run += 1;
        } else {
            encode_dct_coeff(
                writer,
                TableSelection::TableZero,
                if first {
                    CoefficientPosition::First
                } else {
                    CoefficientPosition::Next
                },
                run,
                level as i16,
            );
            run = 0;
            first = false;
        }
    }
    encode_end_of_block(writer, TableSelection::TableZero);
}

fn reconstruct_macroblock(
    frame: &mut FrameBuffer,
    mb_col: usize,
    mb_row: usize,
    luma_prediction: &[u8],
    cb_prediction: &[u8],
    cr_prediction: &[u8],
    blocks: &[EncodedBlock],
) {
    for (block_index, block) in blocks.iter().enumerate() {
        let placement = block_placement(block_index, ChromaFormat::Yuv420, mb_col, mb_row, false)
            .expect("4:2:0 block placement");
        let (plane, prediction, prediction_width, origin_x, origin_y) = match placement.component {
            ColourComponent::Y => (&mut frame.y, luma_prediction, 16, mb_col * 16, mb_row * 16),
            ColourComponent::Cb => (&mut frame.cb, cb_prediction, 8, mb_col * 8, mb_row * 8),
            ColourComponent::Cr => (&mut frame.cr, cr_prediction, 8, mb_col * 8, mb_row * 8),
        };
        let local_x = placement.base_x - origin_x;
        let local_y = placement.base_y - origin_y;
        for y in 0..8 {
            for x in 0..8 {
                let prediction =
                    i16::from(prediction[(local_y + y) * prediction_width + local_x + x]);
                let sample = (prediction + block.reconstructed_residual[y][x]).clamp(0, 255) as u8;
                plane.put_sample(placement.base_x + x, placement.base_y + y, sample);
            }
        }
    }
}

#[cfg(test)]
mod conformance_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{decode, MotionVectorPel};
    use oxideav_mpeg12video::frame_assembly::IntraPictureParams;
    use oxideav_mpeg12video::inter_encoder::encode_i_then_p_copy;
    use oxideav_mpeg12video::slice_header::{SliceContext, SliceHeader};
    use oxideav_mpeg12video::slice_macroblock_walk::{walk_slice_at, SliceWalkContext};

    #[test]
    fn predictive_slice_reconstruction_matches_decoder() {
        let mut source = FrameBuffer::new(32, 16, ChromaFormat::Yuv420);
        for y in 0..16 {
            for x in 0..32 {
                source.y.put_sample(x, y, (40 + x * 3 + y) as u8);
            }
        }
        for y in 0..8 {
            for x in 0..16 {
                source.cb.put_sample(x, y, 128);
                source.cr.put_sample(x, y, 128);
            }
        }
        let picture_params = IntraPictureParams::new(
            32,
            16,
            ChromaFormat::Yuv420,
            true,
            0,
            false,
            false,
            false,
            true,
        );
        let retail = encode_i_then_p_copy(&source, picture_params, 8).unwrap();
        let decoded = decode(&retail).unwrap();
        let reference = decoded[0].frame.clone();
        let mut target = reference.clone();
        for y in 8..16 {
            for x in 4..28 {
                let value = target.y.get(x, y).unwrap().saturating_add(24);
                target.y.put_sample(x, y, value);
            }
        }
        let mut reconstruction = reference.clone();
        let motions = vec![FrameMotion::forward(MotionVectorPel::new(0, 0)); 2];
        let replacement = encode_inter_slice(
            &target,
            &mut reconstruction,
            ReferenceFrames::forward_only(&reference),
            InterSliceParams::defaults(PictureCodingType::Predictive, 32, 16),
            0,
            8,
            &motions,
        )
        .unwrap();

        let picture_starts: Vec<_> = retail
            .windows(4)
            .enumerate()
            .filter_map(|(at, bytes)| (bytes == [0, 0, 1, 0]).then_some(at))
            .collect();
        let p_start = picture_starts[1];
        let slice_start = retail[p_start..]
            .windows(4)
            .position(|bytes| bytes == [0, 0, 1, 1])
            .map(|at| p_start + at)
            .unwrap();
        let slice_end = retail[slice_start + 4..]
            .windows(4)
            .position(|bytes| bytes[..3] == [0, 0, 1])
            .map(|at| slice_start + 4 + at)
            .unwrap();
        let mut patched = retail.clone();
        patched.splice(slice_start..slice_end, replacement);
        let patched_frames = decode(&patched).unwrap();
        assert_eq!(patched_frames[1].frame, reconstruction);
        assert_ne!(patched_frames[1].frame, reference);
    }

    #[test]
    fn bidirectional_transition_chooses_the_clean_reference() {
        let clean = FrameBuffer::new(32, 16, ChromaFormat::Yuv420);
        let mut subtitled = clean.clone();
        for y in 4..12 {
            for x in 3..29 {
                subtitled.y.put_sample(x, y, 235);
            }
        }
        let mut reconstruction = clean.clone();
        let retail =
            vec![
                FrameMotion::bidirectional(MotionVectorPel::new(0, 0), MotionVectorPel::new(0, 0));
                2
            ];

        let automatic = encode_inter_slice(
            &clean,
            &mut reconstruction,
            ReferenceFrames::bidirectional(&clean, &subtitled),
            InterSliceParams::defaults(PictureCodingType::Bidirectional, 32, 16),
            0,
            8,
            &retail,
        )
        .unwrap();

        assert_eq!(reconstruction, clean);

        let selected = select_inter_slice_motions(
            &clean,
            &clean,
            ReferenceFrames::bidirectional(&clean, &subtitled),
            InterSliceParams::defaults(PictureCodingType::Bidirectional, 32, 16),
            0,
            &retail,
        )
        .unwrap();
        let mut preselected_reconstruction = clean.clone();
        let preselected = encode_inter_slice_with_selected_motions(
            &clean,
            &mut preselected_reconstruction,
            ReferenceFrames::bidirectional(&clean, &subtitled),
            InterSliceParams::defaults(PictureCodingType::Bidirectional, 32, 16),
            0,
            8,
            &selected,
        )
        .unwrap();
        assert_eq!(preselected, automatic);
        assert_eq!(preselected_reconstruction, reconstruction);
    }

    #[test]
    fn bidirectional_zero_residual_macroblocks_use_an_address_gap() {
        let width = 4 * 16;
        let clean = FrameBuffer::new(width, 16, ChromaFormat::Yuv420);
        let mut reconstruction = clean.clone();
        let motion =
            FrameMotion::bidirectional(MotionVectorPel::new(0, 0), MotionVectorPel::new(0, 0));
        let motions = vec![motion; 4];
        let encoded = encode_inter_slice(
            &clean,
            &mut reconstruction,
            ReferenceFrames::bidirectional(&clean, &clean),
            InterSliceParams::defaults(PictureCodingType::Bidirectional, width, 16),
            0,
            8,
            &motions,
        )
        .unwrap();

        let header = SliceHeader::parse(&encoded, SliceContext::non_scalable(16)).unwrap();
        let walk = walk_slice_at(
            &encoded,
            header.body_bit_position,
            SliceWalkContext::first_slice(4, 0, PictureCodingType::Bidirectional, 8),
        )
        .unwrap();
        let addresses_and_gaps: Vec<_> = walk
            .macroblocks
            .iter()
            .map(|macroblock| {
                (
                    macroblock.macroblock_address,
                    macroblock.skipped_macroblock_count,
                )
            })
            .collect();
        assert_eq!(addresses_and_gaps, [(0, 0), (3, 2)]);
    }

    #[test]
    fn predictive_copy_uses_an_escaped_skip_run_and_keeps_boundaries_coded() {
        // Forty macroblocks force the 38-MB interior run through one
        // `macroblock_escape` (+33) followed by Table B-1 increment 6.
        // The first and last MB remain coded, as required for a slice.
        let width = 40 * 16;
        let height = 16;
        let mut source = FrameBuffer::new(width, height, ChromaFormat::Yuv420);
        for y in 0..height {
            for x in 0..width {
                source.y.put_sample(x, y, (32 + (x + y) % 160) as u8);
            }
        }
        for y in 0..8 {
            for x in 0..(width / 2) {
                source.cb.put_sample(x, y, 128);
                source.cr.put_sample(x, y, 128);
            }
        }
        let picture_params = IntraPictureParams::new(
            width,
            height,
            ChromaFormat::Yuv420,
            true,
            0,
            false,
            false,
            false,
            true,
        );
        let retail = encode_i_then_p_copy(&source, picture_params, 8).unwrap();
        let reference = decode(&retail).unwrap()[0].frame.clone();
        let mut reconstruction = reference.clone();
        let motions = vec![FrameMotion::forward(MotionVectorPel::new(0, 0)); 40];
        let replacement = encode_inter_slice(
            &reference,
            &mut reconstruction,
            ReferenceFrames::forward_only(&reference),
            InterSliceParams::defaults(PictureCodingType::Predictive, width, height),
            0,
            8,
            &motions,
        )
        .unwrap();

        let header =
            SliceHeader::parse(&replacement, SliceContext::non_scalable(height as u32)).unwrap();
        let walk = walk_slice_at(
            &replacement,
            header.body_bit_position,
            SliceWalkContext::first_slice(40, 0, PictureCodingType::Predictive, 8),
        )
        .unwrap();
        assert_eq!(walk.macroblocks.len(), 2, "only slice boundaries are coded");
        assert_eq!(walk.macroblocks[0].macroblock_address, 0);
        assert_eq!(walk.macroblocks[1].macroblock_address, 39);
        assert_eq!(walk.macroblocks[1].skipped_macroblock_count, 38);

        let picture_starts: Vec<_> = retail
            .windows(4)
            .enumerate()
            .filter_map(|(at, bytes)| (bytes == [0, 0, 1, 0]).then_some(at))
            .collect();
        let p_start = picture_starts[1];
        let slice_start = retail[p_start..]
            .windows(4)
            .position(|bytes| bytes == [0, 0, 1, 1])
            .map(|at| p_start + at)
            .unwrap();
        let slice_end = retail[slice_start + 4..]
            .windows(4)
            .position(|bytes| bytes[..3] == [0, 0, 1])
            .map(|at| slice_start + 4 + at)
            .unwrap();
        let mut patched = retail.clone();
        patched.splice(slice_start..slice_end, replacement);
        assert_eq!(decode(&patched).unwrap()[1].frame, reconstruction);
        assert_eq!(reconstruction, reference);
    }

    #[test]
    fn zero_non_intra_quantiser_weight_returns_structured_error() {
        let frame = FrameBuffer::new(16, 16, ChromaFormat::Yuv420);
        let mut reconstruction = frame.clone();
        let mut bad_matrix = DEFAULT_NON_INTRA_WEIGHT;
        bad_matrix[3][4] = 0;
        let mut params = InterSliceParams::defaults(PictureCodingType::Predictive, 16, 16);
        params.non_intra_weight = &bad_matrix;
        let motions = [FrameMotion::forward(MotionVectorPel::new(0, 0))];
        assert!(matches!(
            encode_inter_slice(
                &frame,
                &mut reconstruction,
                ReferenceFrames::forward_only(&frame),
                params,
                0,
                8,
                &motions,
            ),
            Err(EncodeError::ZeroQuantiserWeight)
        ));
    }

    #[test]
    fn out_of_range_and_out_of_bounds_explicit_motions_are_rejected() {
        let frame = FrameBuffer::new(32, 16, ChromaFormat::Yuv420);
        let mut reconstruction = frame.clone();
        let params = InterSliceParams::defaults(PictureCodingType::Predictive, 32, 16);

        // f_code = 1 allows [-16, 15]; 100 is out of f_code range.
        let out_of_range = [
            FrameMotion::forward(MotionVectorPel::new(100, 0)),
            FrameMotion::forward(MotionVectorPel::new(0, 0)),
        ];
        assert!(matches!(
            encode_inter_slice(
                &frame,
                &mut reconstruction,
                ReferenceFrames::forward_only(&frame),
                params,
                0,
                8,
                &out_of_range,
            ),
            Err(EncodeError::MotionOutOfRange { .. })
        ));

        // -2 half-pel at column 0 points left of x=0 (valid f_code=1, out of picture bounds).
        let out_of_bounds = [
            FrameMotion::forward(MotionVectorPel::new(-2, 0)),
            FrameMotion::forward(MotionVectorPel::new(0, 0)),
        ];
        assert!(matches!(
            encode_inter_slice(
                &frame,
                &mut reconstruction,
                ReferenceFrames::forward_only(&frame),
                params,
                0,
                8,
                &out_of_bounds,
            ),
            Err(EncodeError::MotionOutOfBounds {
                mb_col: 0,
                mb_row: 0
            })
        ));
    }
}
