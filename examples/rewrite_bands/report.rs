use std::path::Path;

use serde::Serialize;
use sha2::{Digest, Sha256};

use super::args::Config;

#[derive(Serialize)]
pub(super) struct RewriteRunReport {
    schema: &'static str,
    tool: &'static str,
    tool_version: &'static str,
    source: ArtifactReport,
    control_yuv: ArtifactReport,
    subtitled_yuv: ArtifactReport,
    output: ArtifactReport,
    patch_mode: &'static str,
    video: VideoReport,
    pictures: usize,
    seed_display_frames: usize,
    seed_changed_samples: usize,
    seed_first_slice: usize,
    seed_last_slice: usize,
    rewritten_pictures: usize,
    rewritten_slices: usize,
    full_picture_fallbacks: usize,
    carrier_bytes: usize,
    encoded_bytes: usize,
    changed_bytes: usize,
    omitted_pictures: Vec<OmittedPictureReport>,
    gop_expansions: Vec<GopExpansionReport>,
    carriers: Vec<CarrierReport>,
}

#[derive(Serialize)]
struct ArtifactReport {
    path: String,
    bytes: u64,
    sha256: String,
}

#[derive(Serialize)]
struct VideoReport {
    width: usize,
    height: usize,
    pixel_format: &'static str,
    frames: usize,
    raw_frame_bytes: usize,
}

#[derive(Serialize)]
struct CarrierReport {
    picture_index: usize,
    display_index: usize,
    first_slice: usize,
    last_slice: usize,
    output_start: usize,
    output_end: usize,
    allocation_bytes: usize,
    encoded_bytes: usize,
    full_picture_fallback: bool,
    quantiser_scale_codes: Vec<u8>,
    rate_distortion_optimized: bool,
}

#[derive(Serialize)]
struct OmittedPictureReport {
    picture_index: usize,
    display_index: usize,
    allocation_bytes: usize,
    minimum_encoded_bytes: usize,
}

#[derive(Serialize)]
struct GopExpansionReport {
    gop_index: usize,
    picture_index: usize,
    source_insert_at: usize,
    output_insert_at: usize,
    extra_bytes: usize,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct SeedSummary {
    pub display_frames: usize,
    pub changed_samples: usize,
    pub first_slice: usize,
    pub last_slice: usize,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_report(
    config: &Config,
    rewritten: &mpeg2_subpatch::RewrittenStream,
    seed: SeedSummary,
    width: usize,
    height: usize,
    frame_bytes: usize,
    frames: usize,
    expected_raw_bytes: u64,
    source_bytes: u64,
    source_sha256: String,
    control_sha256: String,
    subtitled_sha256: String,
) -> RewriteRunReport {
    let carriers = rewritten
        .report
        .carriers
        .iter()
        .map(|carrier| CarrierReport {
            picture_index: carrier.picture_index,
            display_index: carrier.display_index,
            first_slice: carrier.first_mb_row + 1,
            last_slice: carrier.last_mb_row + 1,
            output_start: carrier.output_range.start,
            output_end: carrier.output_range.end,
            allocation_bytes: carrier.output_range.len(),
            encoded_bytes: carrier.encoded_bytes,
            full_picture_fallback: carrier.full_picture_fallback,
            quantiser_scale_codes: carrier.quantiser_scale_codes.clone(),
            rate_distortion_optimized: carrier.rate_distortion_optimized,
        })
        .collect();
    let omitted_pictures = rewritten
        .report
        .omitted_pictures
        .iter()
        .map(|picture| OmittedPictureReport {
            picture_index: picture.picture_index,
            display_index: picture.display_index,
            allocation_bytes: picture.allocation_bytes,
            minimum_encoded_bytes: picture.minimum_encoded_bytes,
        })
        .collect();
    let gop_expansions = rewritten
        .report
        .gop_expansions
        .iter()
        .map(|expansion| GopExpansionReport {
            gop_index: expansion.gop_index,
            picture_index: expansion.picture_index,
            source_insert_at: expansion.source_insert_at,
            output_insert_at: expansion.output_insert_at,
            extra_bytes: expansion.extra_bytes,
        })
        .collect();
    RewriteRunReport {
        schema: "mpeg2-subpatch-rewrite-v1",
        tool: "mpeg2-subpatch/rewrite_bands",
        tool_version: env!("CARGO_PKG_VERSION"),
        source: artifact(&config.source_path, source_bytes, source_sha256),
        control_yuv: artifact(&config.control_path, expected_raw_bytes, control_sha256),
        subtitled_yuv: artifact(&config.subtitled_path, expected_raw_bytes, subtitled_sha256),
        output: artifact(
            &config.output_path,
            rewritten.bytes.len() as u64,
            sha256_bytes(&rewritten.bytes),
        ),
        patch_mode: if rewritten.report.gop_expansions.is_empty() {
            "slice"
        } else {
            "gop"
        },
        video: VideoReport {
            width,
            height,
            pixel_format: "yuv420p",
            frames,
            raw_frame_bytes: frame_bytes,
        },
        pictures: rewritten.report.pictures,
        seed_display_frames: seed.display_frames,
        seed_changed_samples: seed.changed_samples,
        seed_first_slice: seed.first_slice,
        seed_last_slice: seed.last_slice,
        rewritten_pictures: rewritten.report.rewritten_pictures,
        rewritten_slices: rewritten.report.rewritten_slices,
        full_picture_fallbacks: rewritten.report.full_picture_fallbacks,
        carrier_bytes: rewritten.report.carrier_bytes,
        encoded_bytes: rewritten.report.encoded_bytes,
        changed_bytes: rewritten.report.changed_bytes,
        omitted_pictures,
        gop_expansions,
        carriers,
    }
}

fn artifact(path: &Path, bytes: u64, sha256: String) -> ArtifactReport {
    ArtifactReport {
        path: path.display().to_string(),
        bytes,
        sha256,
    }
}

pub(super) fn build_patch_manifest(
    report: &mpeg2_subpatch::RewriteReport,
) -> Result<mpeg2_subpatch::SliceSelectionManifest, Box<dyn std::error::Error>> {
    let pictures = report
        .carriers
        .iter()
        .map(|carrier| {
            Ok(mpeg2_subpatch::SlicePictureSelection {
                picture_index: carrier.picture_index,
                first_slice: u8::try_from(carrier.first_mb_row + 1)?,
                last_slice: u8::try_from(carrier.last_mb_row + 1)?,
            })
        })
        .collect::<Result<Vec<_>, std::num::TryFromIntError>>()?;
    Ok(mpeg2_subpatch::SliceSelectionManifest::new(pictures)?)
}

pub(super) fn json_bytes(value: &impl Serialize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}

pub(super) fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    digest_hex(hasher.finalize())
}

pub(super) fn digest_hex(digest: impl AsRef<[u8]>) -> String {
    use std::fmt::Write as _;

    digest
        .as_ref()
        .iter()
        .fold(String::with_capacity(64), |mut output, byte| {
            write!(output, "{byte:02x}").expect("writing to String cannot fail");
            output
        })
}
