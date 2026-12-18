use oxideav_mpeg12video::picture_header::PictureCodingType;
use oxideav_mpeg12video::sequence_extension::{ChromaFormat, Mpeg2Sequence};

use crate::limits::{coded_mb_rows, Limits};
use crate::{start_codes, FrameBuffer};

/// One reconstructed frame in display order.
#[derive(Debug, Clone)]
pub struct DecodedFrame {
    pub frame: FrameBuffer,
    pub temporal_reference: u16,
    pub picture_coding_type: PictureCodingType,
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DecodeError {
    #[error("invalid MPEG-2 elementary stream: {0}")]
    Bitstream(#[from] oxideav_mpeg12video::Error),
    #[error("MPEG-2 stream exceeds configured {limit} limit ({actual} > {max})")]
    LimitExceeded {
        limit: &'static str,
        actual: usize,
        max: usize,
    },
}

/// Decode an MPEG-2 video elementary stream into display-order frames using
/// [`Limits::default`].
///
/// This accepts elementary stream bytes rather than container-wrapped packets
/// and materialises the entire decoded frame sequence in memory. Callers are
/// responsible for demultiplexing and retaining original packet ranges for
/// byte-local patching.
pub fn decode(bytes: &[u8]) -> Result<Vec<DecodedFrame>, DecodeError> {
    decode_with_limits(bytes, Limits::default())
}

/// Decode an MPEG-2 video elementary stream with explicit resource [`Limits`].
pub fn decode_with_limits(bytes: &[u8], limits: Limits) -> Result<Vec<DecodedFrame>, DecodeError> {
    preflight_decode_limits(bytes, limits)?;
    oxideav_mpeg12video::decode_video_sequence(bytes)
        .map(|frames| {
            frames
                .into_iter()
                .map(|decoded| DecodedFrame {
                    frame: decoded.frame,
                    temporal_reference: decoded.temporal_reference,
                    picture_coding_type: decoded.picture_coding_type,
                })
                .collect()
        })
        .map_err(Into::into)
}

fn preflight_decode_limits(bytes: &[u8], limits: Limits) -> Result<(), DecodeError> {
    if bytes.len() > limits.max_input_bytes {
        return Err(DecodeError::LimitExceeded {
            limit: "max_input_bytes",
            actual: bytes.len(),
            max: limits.max_input_bytes,
        });
    }
    let mut active_frame_bytes = 0usize;
    let mut pictures = 0usize;
    let mut slices = 0usize;
    let mut total_decoded_bytes = 0usize;
    for (offset, code) in start_codes(bytes) {
        if code == 0xb3 {
            let sequence = Mpeg2Sequence::from_buf(&bytes[offset..])?;
            let width = usize::from(sequence.horizontal_size);
            let height = usize::from(sequence.vertical_size);
            if width > limits.max_width {
                return Err(DecodeError::LimitExceeded {
                    limit: "max_width",
                    actual: width,
                    max: limits.max_width,
                });
            }
            if height > limits.max_height {
                return Err(DecodeError::LimitExceeded {
                    limit: "max_height",
                    actual: height,
                    max: limits.max_height,
                });
            }
            let coded_w = width.div_ceil(16).saturating_mul(16);
            let coded_h =
                coded_mb_rows(height, sequence.extension.progressive_sequence).saturating_mul(16);
            let luma = coded_w.saturating_mul(coded_h);
            let chroma = match sequence.extension.chroma_format {
                ChromaFormat::Yuv420 => (coded_w / 2).saturating_mul(coded_h / 2),
                ChromaFormat::Yuv422 => (coded_w / 2).saturating_mul(coded_h),
                ChromaFormat::Yuv444 => luma,
            };
            active_frame_bytes = luma.saturating_add(chroma.saturating_mul(2));
        } else if code == 0x00 {
            pictures += 1;
            if pictures > limits.max_pictures {
                return Err(DecodeError::LimitExceeded {
                    limit: "max_pictures",
                    actual: pictures,
                    max: limits.max_pictures,
                });
            }
            total_decoded_bytes = total_decoded_bytes.saturating_add(active_frame_bytes);
            if total_decoded_bytes > limits.max_decoded_bytes {
                return Err(DecodeError::LimitExceeded {
                    limit: "max_decoded_bytes",
                    actual: total_decoded_bytes,
                    max: limits.max_decoded_bytes,
                });
            }
        } else if (1..=0xaf).contains(&code) {
            slices = slices.saturating_add(1);
            if slices > limits.max_slices {
                return Err(DecodeError::LimitExceeded {
                    limit: "max_slices",
                    actual: slices,
                    max: limits.max_slices,
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncated_stream_is_an_error() {
        assert!(decode(&[0, 0, 1, 0xb3]).is_err());
    }

    #[test]
    fn decode_enforces_input_limit() {
        let limits = Limits {
            max_input_bytes: 2,
            ..Limits::default()
        };
        assert!(matches!(
            decode_with_limits(&[0, 0, 1, 0xb3], limits),
            Err(DecodeError::LimitExceeded {
                limit: "max_input_bytes",
                ..
            })
        ));
    }
}
