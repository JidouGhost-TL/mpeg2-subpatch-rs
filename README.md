# mpeg2-subpatch

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

Slice-level MPEG-2 (`ISO/IEC 13818-2` / `ITU-T H.262`) residual rewriting and drift compensation in pure Rust (`#![forbid(unsafe_code)]`) for minimal-diff subtitle and overlay patching.

## Why slice-level residual rewriting?

Burning subtitles or overlays into an existing MPEG-2 video stream normally requires decoding and re-encoding the entire stream. Full re-encoding rewrites almost the entire video payload, breaks container-level fixed picture/GOP budgets, introduces generational quality loss across untouched frames, and produces large binary patches.

`mpeg2-subpatch` takes a different approach:

- **Retain original coding decisions**: parses the elementary stream's picture headers, quantiser matrices, slice ranges, and reconstructed motion vectors (`oxideav-mpeg12video`), leaving untouched pictures and untouched slice rows byte-for-byte identical.
- **Drift-cancelling residual rewriting**: when an I- or P-picture slice is modified, subsequent predicted pictures reference the modified pixels. `mpeg2-subpatch` computes the prediction closure and rewrites only the affected slices with drift-cancelling residuals (the operational form of Meng & Chang's compressed-domain equations) so untouched regions stay close to the original reconstruction. Note that drift compensation is lossy: quantisation and fixed carrier byte budgets mean a successfully rewritten frame is not guaranteed to be pixel-identical to the desired target.
- **Motion-aware inter-picture re-encoding**: compares original motion vectors with legal zero-motion, forward-only, backward-only, and bidirectional candidates, using H.262 §7.6.6.4 skipped-macroblock runs (with §7.6.3.8 reference-bounds checking) when the predicted residual quantises to zero.
- **Fixed-carrier and GOP-budgeted fitting**: packs rewritten slices back into their original byte ranges (with zero-byte start-code stuffing when shorter, or adaptive quantiser scaling / bounded rate-distortion whole-picture fallback when tighter), and optionally borrows unused container padding bytes via `GopBudget` without altering a GOP's overall byte footprint.

## Supported v0.1.0 writer profile

While `parse_syntax`, `decode`, and `census` accept broader MPEG-2 elementary streams, the v0.1.0 high-level slice writer enforces a strict, validated profile and returns a structured `WriterProfileError` for unsupported streams:

- Progressive sequences (`progressive_sequence == true`)
- 4:2:0 chroma (`ChromaFormat::Yuv420`)
- Frame-predicted frame pictures (`picture_structure == PictureStructure::Frame`, `frame_pred_frame_dct == true`)
- Picture height `<= 2800` (`MAX_WRITER_HEIGHT`, matching single-byte MPEG-2 slice vertical positions `0x01..=0xaf`)
- No concealment motion vectors (`concealment_motion_vectors == false`)
- Non-zero quantiser matrix weights
- Exactly one complete, ordered, non-overlapping slice per coded macroblock row

## Memory model and resource limits

`decode`, `parse_syntax`, and `rewrite_display_frames*` currently operate on whole elementary streams and decoded frame sequences in memory. For large or untrusted inputs, use the `*_with_limits` entry points (`parse_syntax_with_limits`, `decode_with_limits`, `census_with_limits`, `rewrite_display_frames_with_forced_rows_and_limits`, `rewrite_display_frames_with_gop_budgets_and_limits`) with a customized `Limits` struct to cap input bytes, picture/slice counts, dimensions, decoded frame memory, GOP expansion bytes, and rate-distortion DP states.

## Quick start

Add `mpeg2-subpatch` to your `Cargo.toml`:

```toml
[dependencies]
mpeg2-subpatch = "0.1"
```

Decode an MPEG-2 elementary stream, modify desired display-order frames, and rewrite only the changed slices:

```rust,no_run
use mpeg2_subpatch::{decode, parse_syntax, rewrite_display_frames_with_syntax};

fn patch_stream(source_m2v: &[u8]) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let syntax = parse_syntax(source_m2v)?;
    let mut desired: Vec<_> = decode(source_m2v)?
        .into_iter()
        .map(|decoded| decoded.frame)
        .collect();

    // Modify pixels in `desired` (for example, burning in a subtitle band
    // on selected display-order frames)...

    let rewritten = rewrite_display_frames_with_syntax(source_m2v, &syntax, &desired)?;
    if !rewritten.report.omitted_pictures.is_empty() {
        return Err(format!(
            "{} requested pictures could not fit their fixed carriers (consider GOP budgets)",
            rewritten.report.omitted_pictures.len()
        )
        .into());
    }
    println!(
        "rewrote {}/{} pictures ({} slices), {} bytes changed",
        rewritten.report.rewritten_pictures,
        rewritten.report.pictures,
        rewritten.report.rewritten_slices,
        rewritten.report.changed_bytes,
    );
    Ok(rewritten.bytes)
}
```

## Examples

The repository includes runnable CLI examples for inspecting and rewriting elementary streams:

- `decode`: decode an MPEG-2 elementary stream and print frame metadata and SHA-256 digest.
- `census`: inspect picture/slice/macroblock-mode counts and v0.1.0 writer-profile compatibility.
- `rewrite_noop`: verify that rewriting unchanged frames produces a byte-identical stream.
- `rewrite_bands`: apply a matched control-vs-subtitled raw `yuv420p` pixel delta within a slice band, emitting the patched `.m2v`, a JSON report, and a `SliceSelectionManifest` (with optional `GopBudgetManifest` support).

```sh
cargo run --release --example rewrite_bands -- \
  SOURCE.m2v CONTROL.yuv SUBTITLED.yuv \
  FIRST-SLICE LAST-SLICE \
  OUTPUT.m2v REPORT.json PATCH-MANIFEST.json [GOP-BUDGETS.json]
```

## References

- J. Meng and S.-F. Chang, *Embedding Visible Video Watermarks in the Compressed Domain*, ICIP 1998.
- ITU-T Recommendation H.262 / ISO/IEC 13818-2 (MPEG-2 Video), §7.6.3.8 and §7.6.6.4.

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.
