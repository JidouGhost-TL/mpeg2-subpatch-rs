use oxideav_mpeg12video::picture_header::PictureCodingType;

use crate::FrameBuffer;

/// One reconstructed frame in display order.
#[derive(Debug, Clone)]
pub struct DecodedFrame {
    pub frame: FrameBuffer,
    pub temporal_reference: u16,
    pub picture_coding_type: PictureCodingType,
}

#[derive(Debug, thiserror::Error)]
pub enum DecodeError {
    #[error("invalid MPEG-2 elementary stream: {0}")]
    Bitstream(#[from] oxideav_mpeg12video::Error),
}

/// Decode an MPEG-2 video elementary stream into display-order frames.
///
/// This accepts elementary stream bytes rather than container-wrapped packets.
/// Callers are responsible for demultiplexing and retaining original packet
/// ranges for byte-local patching.
pub fn decode(bytes: &[u8]) -> Result<Vec<DecodedFrame>, DecodeError> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncated_stream_is_an_error() {
        assert!(decode(&[0, 0, 1, 0xb3]).is_err());
    }
}
