use oxideav_core::bits::BitWriter;
use oxideav_mpeg12video::forward_dct::fdct_8x8;
use oxideav_mpeg12video::forward_quant::forward_quantise_block;
use oxideav_mpeg12video::frame_assembly::block_placement;
use oxideav_mpeg12video::mpeg2_block_dc::{encode_intra_dc, ColourComponent, DcComponent};
use oxideav_mpeg12video::mpeg2_dct_coeff::{
    encode_dct_coeff, encode_end_of_block, CoefficientPosition, TableSelection,
};
use oxideav_mpeg12video::mpeg2_dequantize::{
    intra_dc_mult, quantiser_scale, BlockCoding, DEFAULT_INTRA_WEIGHT,
};
use oxideav_mpeg12video::mpeg2_inverse_scan::inverse_scan_table;
use oxideav_mpeg12video::mpeg2_macroblock_blocks::{block_component, block_count};
use oxideav_mpeg12video::sequence_extension::ChromaFormat;
use oxideav_mpeg12video::stream_writer::write_slice_header_in;

use crate::limits::quantiser_matrix_is_valid;
use crate::{FrameBuffer, PictureCodingType};

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum EncodeError {
    #[error("invalid MPEG-2 encoder parameters: {0}")]
    Bitstream(#[from] oxideav_mpeg12video::Error),
    #[error("slice encoder supports frame_pred_frame_dct=1 only")]
    FieldDct,
    #[error("frame dimensions/chroma do not match the slice parameters")]
    Geometry,
    #[error("macroblock row {row} is outside the {rows}-row picture")]
    Row { row: usize, rows: usize },
    #[error("unsupported picture coding type for this slice encoder")]
    PictureType,
    #[error("motion mode is not legal for this picture type")]
    MotionMode,
    #[error("received {actual} macroblock motions, expected {expected}")]
    MotionCount { actual: usize, expected: usize },
    #[error("motion vector at macroblock ({mb_col}, {mb_row}) references samples outside the coded picture")]
    MotionOutOfBounds { mb_col: usize, mb_row: usize },
    #[error(
        "motion vector component {value} is outside the representable range for f_code={f_code}"
    )]
    MotionOutOfRange { value: i64, f_code: u8 },
    #[error("quantiser weight matrix contains a zero entry")]
    ZeroQuantiserWeight,
    #[error("MPEG-2 prediction failed: {0}")]
    Prediction(oxideav_mpeg12video::inter_reconstruction::InterError),
}

/// Picture state needed to encode one independently decodable intra slice.
#[derive(Debug, Clone, Copy)]
pub struct IntraSliceParams<'a> {
    pub picture_coding_type: PictureCodingType,
    pub width: usize,
    pub height: usize,
    pub chroma_format: ChromaFormat,
    pub frame_pred_frame_dct: bool,
    pub intra_dc_precision: u8,
    pub intra_vlc_format: bool,
    pub alternate_scan: bool,
    pub q_scale_type: bool,
    /// Active §7.4.2.1 intra matrix in raster `[v][u]` order.
    pub intra_weight: &'a [[u8; 8]; 8],
}

impl IntraSliceParams<'static> {
    pub fn defaults(
        picture_coding_type: PictureCodingType,
        width: usize,
        height: usize,
        chroma_format: ChromaFormat,
    ) -> Self {
        Self {
            picture_coding_type,
            width,
            height,
            chroma_format,
            frame_pred_frame_dct: true,
            intra_dc_precision: 0,
            intra_vlc_format: false,
            alternate_scan: false,
            q_scale_type: false,
            intra_weight: &DEFAULT_INTRA_WEIGHT,
        }
    }
}

/// Encode one macroblock row as an all-intra MPEG-2 slice.
///
/// The slice keeps the surrounding picture type: Table B-2's `1` intra code
/// is used in I pictures and Table B-3/B-4's `00011` in P/B pictures. This is
/// the conservative first rewrite primitive: it changes no picture/GOP header
/// and introduces no new reference dependency.
pub fn encode_intra_slice(
    frame: &FrameBuffer,
    params: IntraSliceParams<'_>,
    mb_row: usize,
    quantiser_scale_code: u8,
) -> Result<Vec<u8>, EncodeError> {
    if !params.frame_pred_frame_dct {
        return Err(EncodeError::FieldDct);
    }
    if params.width == 0
        || params.height == 0
        || frame.width != params.width
        || frame.height != params.height
        || frame.chroma_format != params.chroma_format
    {
        return Err(EncodeError::Geometry);
    }
    if !quantiser_matrix_is_valid(params.intra_weight) {
        return Err(EncodeError::ZeroQuantiserWeight);
    }
    let mb_width = params.width.div_ceil(16);
    let mb_rows = params.height.div_ceil(16);
    if mb_row >= mb_rows {
        return Err(EncodeError::Row {
            row: mb_row,
            rows: mb_rows,
        });
    }
    let quantiser_scale = quantiser_scale(quantiser_scale_code, params.q_scale_type)?;
    let dc_mult = intra_dc_mult(params.intra_dc_precision)?;
    let block_count = block_count(params.chroma_format);
    let mut predictors = DcPredictors::reset(params.intra_dc_precision);
    let mut writer = BitWriter::new();
    let vertical_size = u32::try_from(params.height).map_err(|_| EncodeError::Geometry)?;
    let mb_row_u32 = u32::try_from(mb_row).map_err(|_| EncodeError::Geometry)?;
    write_slice_header_in(&mut writer, mb_row_u32, quantiser_scale_code, vertical_size);

    for mb_col in 0..mb_width {
        writer.write_bit(true);
        match params.picture_coding_type {
            PictureCodingType::Intra => writer.write_bit(true),
            PictureCodingType::Predictive | PictureCodingType::Bidirectional => {
                writer.write_u32(0b00011, 5)
            }
            PictureCodingType::DcIntra => return Err(EncodeError::PictureType),
        }
        for block_index in 0..block_count {
            let placement =
                block_placement(block_index, params.chroma_format, mb_col, mb_row, false)
                    .ok_or(EncodeError::Geometry)?;
            let component =
                block_component(block_index, params.chroma_format).ok_or(EncodeError::Geometry)?;
            encode_block(
                &mut writer,
                frame,
                component,
                placement.base_x,
                placement.base_y,
                quantiser_scale,
                dc_mult,
                params.intra_weight,
                params.intra_vlc_format,
                params.alternate_scan,
                &mut predictors,
            );
        }
    }
    writer.align_to_byte_zero();
    Ok(writer.finish())
}

#[derive(Debug, Clone, Copy)]
struct DcPredictors {
    y: i32,
    cb: i32,
    cr: i32,
}

impl DcPredictors {
    fn reset(intra_dc_precision: u8) -> Self {
        let value = 128i32 << intra_dc_precision;
        Self {
            y: value,
            cb: value,
            cr: value,
        }
    }

    fn get(self, component: ColourComponent) -> i32 {
        match component {
            ColourComponent::Y => self.y,
            ColourComponent::Cb => self.cb,
            ColourComponent::Cr => self.cr,
        }
    }

    fn set(&mut self, component: ColourComponent, value: i32) {
        match component {
            ColourComponent::Y => self.y = value,
            ColourComponent::Cb => self.cb = value,
            ColourComponent::Cr => self.cr = value,
        }
    }
}

fn gather(
    frame: &FrameBuffer,
    component: ColourComponent,
    base_x: usize,
    base_y: usize,
) -> [[i16; 8]; 8] {
    let plane = match component {
        ColourComponent::Y => &frame.y,
        ColourComponent::Cb => &frame.cb,
        ColourComponent::Cr => &frame.cr,
    };
    let mut block = [[0i16; 8]; 8];
    for (y, row) in block.iter_mut().enumerate() {
        for (x, sample) in row.iter_mut().enumerate() {
            *sample = i16::from(
                plane
                    .get(
                        (base_x + x).min(plane.width().saturating_sub(1)),
                        (base_y + y).min(plane.height().saturating_sub(1)),
                    )
                    .unwrap_or(128),
            );
        }
    }
    block
}

#[allow(clippy::too_many_arguments)]
fn encode_block(
    writer: &mut BitWriter,
    frame: &FrameBuffer,
    component: ColourComponent,
    base_x: usize,
    base_y: usize,
    quantiser_scale: u8,
    dc_mult: i32,
    weight: &[[u8; 8]; 8],
    intra_vlc_format: bool,
    alternate_scan: bool,
    predictors: &mut DcPredictors,
) {
    let coefficients = fdct_8x8(&gather(frame, component, base_x, base_y));
    let quantised = forward_quantise_block(
        &coefficients,
        BlockCoding::Intra,
        weight,
        quantiser_scale,
        dc_mult,
    );
    let dc = quantised[0][0];
    let dc_component = match component {
        ColourComponent::Y => DcComponent::Luminance,
        ColourComponent::Cb | ColourComponent::Cr => DcComponent::Chrominance,
    };
    encode_intra_dc(writer, dc_component, dc - predictors.get(component));
    predictors.set(component, dc);

    let table = if intra_vlc_format {
        TableSelection::TableOne
    } else {
        TableSelection::TableZero
    };
    let mut run = 0u8;
    for &(v, u) in inverse_scan_table(alternate_scan).iter().skip(1) {
        let level = quantised[v as usize][u as usize];
        if level == 0 {
            run += 1;
        } else {
            encode_dct_coeff(
                writer,
                table,
                CoefficientPosition::Next,
                run,
                level.clamp(-2047, 2047) as i16,
            );
            run = 0;
        }
    }
    encode_end_of_block(writer, table);
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxideav_mpeg12video::frame_assembly::IntraPictureParams;
    use oxideav_mpeg12video::intra_encoder::encode_intra_picture;

    #[test]
    fn default_i_slice_matches_the_whole_picture_encoder() {
        let mut frame = FrameBuffer::new(32, 16, ChromaFormat::Yuv420);
        for y in 0..16 {
            for x in 0..32 {
                frame.y.put_sample(x, y, (x * 5 + y * 3) as u8);
            }
        }
        let whole_params = IntraPictureParams::new(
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
        let whole = encode_intra_picture(&frame, whole_params, 0, 8).unwrap();
        let start = whole.windows(4).position(|w| w == [0, 0, 1, 1]).unwrap();
        let end = whole[start + 4..]
            .windows(4)
            .position(|w| w[..3] == [0, 0, 1])
            .map(|relative| start + 4 + relative)
            .unwrap();
        let slice = encode_intra_slice(
            &frame,
            IntraSliceParams::defaults(PictureCodingType::Intra, 32, 16, ChromaFormat::Yuv420),
            0,
            8,
        )
        .unwrap();
        assert_eq!(slice, whole[start..end]);
    }

    #[test]
    fn p_and_b_use_the_shared_intra_codeword() {
        let frame = FrameBuffer::new(16, 16, ChromaFormat::Yuv420);
        let p = encode_intra_slice(
            &frame,
            IntraSliceParams::defaults(PictureCodingType::Predictive, 16, 16, ChromaFormat::Yuv420),
            0,
            8,
        )
        .unwrap();
        let b = encode_intra_slice(
            &frame,
            IntraSliceParams::defaults(
                PictureCodingType::Bidirectional,
                16,
                16,
                ChromaFormat::Yuv420,
            ),
            0,
            8,
        )
        .unwrap();
        assert_eq!(p, b);
    }

    #[test]
    fn zero_quantiser_weight_returns_structured_error() {
        let frame = FrameBuffer::new(16, 16, ChromaFormat::Yuv420);
        let mut bad_matrix = DEFAULT_INTRA_WEIGHT;
        bad_matrix[0][1] = 0;
        let mut params =
            IntraSliceParams::defaults(PictureCodingType::Intra, 16, 16, ChromaFormat::Yuv420);
        params.intra_weight = &bad_matrix;
        assert!(matches!(
            encode_intra_slice(&frame, params, 0, 8),
            Err(EncodeError::ZeroQuantiserWeight)
        ));
    }
}
