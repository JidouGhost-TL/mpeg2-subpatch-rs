/// Resource and safety limits for parsing, decoding, and rewriting MPEG-2
/// elementary streams.
///
/// The crate currently operates on whole elementary streams and decoded frame
/// sequences in memory. Configure `Limits` when processing untrusted or very
/// large streams to bound memory consumption and optimization work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Limits {
    /// Maximum elementary-stream input size in bytes.
    pub max_input_bytes: usize,
    /// Maximum number of coded pictures in a stream.
    pub max_pictures: usize,
    /// Maximum picture width in pixels.
    pub max_width: usize,
    /// Maximum picture height in pixels for parsing and decoding.
    ///
    /// Note that the v0.1.0 writer profile additionally requires
    /// `height <= MAX_WRITER_HEIGHT` (2800).
    pub max_height: usize,
    /// Maximum total slices across a stream.
    pub max_slices: usize,
    /// Maximum estimated decoded frame-buffer bytes across a stream in
    /// [`crate::decode_with_limits`].
    pub max_decoded_bytes: usize,
    /// Maximum total bytes that GOP budgets may add to a stream.
    pub max_gop_expansion_bytes: usize,
    /// Maximum number of dynamic-programming states (`rows * (dp_capacity + 1)`)
    /// in the rate-distortion knapsack solver before falling back to a
    /// deterministic bounded greedy allocator.
    pub max_dp_states: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_input_bytes: 512 * 1024 * 1024,
            max_pictures: 250_000,
            max_width: 4096,
            max_height: 4096,
            max_slices: 10_000_000,
            max_decoded_bytes: 2 * 1024 * 1024 * 1024,
            max_gop_expansion_bytes: 64 * 1024 * 1024,
            max_dp_states: 2_000_000,
        }
    }
}

/// Maximum picture vertical size supported by the v0.1.0 writer profile
/// (`175` macroblock rows × `16` lines = `2800`, matching MPEG-2 single-byte
/// slice vertical positions `0x01..=0xaf`).
pub const MAX_WRITER_HEIGHT: usize = 2800;

/// Compute the number of coded macroblock rows for a sequence geometry,
/// matching ISO/IEC 13818-2 §6.3.3 (`mb_height`).
#[inline]
pub(crate) fn coded_mb_rows(height: usize, progressive_sequence: bool) -> usize {
    if progressive_sequence {
        height.div_ceil(16)
    } else {
        2 * height.div_ceil(32)
    }
}

/// Returns `true` if every entry in an 8×8 quantiser weight matrix is non-zero.
#[inline]
pub(crate) fn quantiser_matrix_is_valid(matrix: &[[u8; 8]; 8]) -> bool {
    matrix.iter().flatten().all(|&weight| weight != 0)
}
