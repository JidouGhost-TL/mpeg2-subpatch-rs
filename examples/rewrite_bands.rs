use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use sha2::{Digest, Sha256};

#[path = "rewrite_bands/args.rs"]
mod args;
#[path = "rewrite_bands/delta.rs"]
mod delta;
#[path = "rewrite_bands/report.rs"]
mod report;
#[path = "rewrite_bands/validation.rs"]
mod validation;

use args::{parse_args, USAGE};
use delta::{apply_raw_frame_delta_in_band, scan_raw_frame_delta_in_band};
use report::{
    build_patch_manifest, build_report, digest_hex, json_bytes, sha256_bytes, SeedSummary,
};
use validation::{checked_area, validate_constant_syntax_geometry, validate_syntax_display_map};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let Some(config) = parse_args(std::env::args_os().skip(1).collect())? else {
        println!("{USAGE}");
        return Ok(());
    };
    let output_paths = [
        config.output_path.as_path(),
        config.report_path.as_path(),
        config.patch_manifest_path.as_path(),
    ];
    preflight_new_outputs(&output_paths)?;

    let source = std::fs::read(&config.source_path)?;
    let mut control = File::open(&config.control_path)?;
    let mut subtitled = File::open(&config.subtitled_path)?;
    eprintln!("parsing source syntax");
    let syntax = mpeg2_subpatch::parse_syntax(&source)?;
    let frame_count = syntax.pictures().len();
    let coded_by_display = validate_syntax_display_map(&syntax)?;
    let (width, height, chroma_format) = validate_constant_syntax_geometry(&syntax)?;
    if chroma_format != mpeg2_subpatch::ChromaFormat::Yuv420 {
        return Err("raw delta input currently requires 4:2:0 video".into());
    }
    let chroma_width = width.div_ceil(2);
    let chroma_height = height.div_ceil(2);
    let y_bytes = checked_area(width, height, "visible luma")?;
    let chroma_bytes = checked_area(chroma_width, chroma_height, "visible chroma")?;
    let frame_bytes = y_bytes
        .checked_add(
            chroma_bytes
                .checked_mul(2)
                .ok_or("raw chroma frame size overflows usize")?,
        )
        .ok_or("raw frame size overflows usize")?;
    let frame_bytes_u64 = u64::try_from(frame_bytes)?;
    let expected_raw_bytes = frame_bytes_u64
        .checked_mul(u64::try_from(frame_count)?)
        .ok_or("raw stream size overflows u64")?;
    if control.metadata()?.len() != expected_raw_bytes
        || subtitled.metadata()?.len() != expected_raw_bytes
    {
        return Err(format!(
            "raw control/subtitle inputs must each be {expected_raw_bytes} bytes ({width}x{height} yuv420p, {frame_count} frames)"
        )
        .into());
    }
    let macroblock_rows = height.div_ceil(16);
    if macroblock_rows > usize::from(mpeg2_subpatch::MAX_SLICE_VERTICAL_POSITION) {
        return Err(format!(
            "picture has {macroblock_rows} slice rows, exceeding the patch manifest limit {}",
            mpeg2_subpatch::MAX_SLICE_VERTICAL_POSITION
        )
        .into());
    }
    if config.last_slice > macroblock_rows {
        return Err(format!(
            "fixed slice band {}..={} exceeds {macroblock_rows} picture rows",
            config.first_slice, config.last_slice
        )
        .into());
    }

    eprintln!("scanning raw YUV deltas in O(1) frame memory");
    let mut forced_rows = Vec::new();
    let mut active_display_frames = HashSet::new();
    let mut seed_display_frames = 0usize;
    let mut seed_changed_samples = 0usize;
    let mut control_frame = vec![0u8; frame_bytes];
    let mut subtitled_frame = vec![0u8; frame_bytes];
    let mut control_hash = Sha256::new();
    let mut subtitled_hash = Sha256::new();
    for (display_index, &coded_index) in coded_by_display.iter().enumerate() {
        control.read_exact(&mut control_frame)?;
        subtitled.read_exact(&mut subtitled_frame)?;
        control_hash.update(&control_frame);
        subtitled_hash.update(&subtitled_frame);
        let changed_samples = scan_raw_frame_delta_in_band(
            width,
            height,
            chroma_width,
            chroma_height,
            &control_frame,
            &subtitled_frame,
            display_index,
            config.first_slice,
            config.last_slice,
        )?;
        if changed_samples != 0 {
            active_display_frames.insert(display_index);
            forced_rows.extend((config.first_slice..=config.last_slice).map(|slice| {
                mpeg2_subpatch::ForcedSliceRow {
                    display_index,
                    mb_row: slice - 1,
                }
            }));
            if seed_display_frames == 0 {
                let picture = &syntax.pictures()[coded_index];
                eprintln!(
                    "first active display={} coded_picture={} type={:?} rows={}..={}",
                    display_index,
                    picture.index(),
                    picture.picture_coding_type(),
                    config.first_slice,
                    config.last_slice,
                );
            }
            seed_display_frames += 1;
            seed_changed_samples += changed_samples;
        }
    }
    if seed_display_frames == 0 {
        return Err("control and subtitled YUV inputs have no differences".into());
    }
    eprintln!(
        "detected {seed_changed_samples} changed samples in {seed_display_frames} display frames"
    );

    let gop_budgets = if let Some(path) = &config.gop_budgets_path {
        let manifest: mpeg2_subpatch::GopBudgetManifest =
            serde_json::from_slice(&std::fs::read(path)?)?;
        manifest.validate()?;
        eprintln!(
            "retrying fixed-picture overflows against {} GOP budgets",
            manifest.gops.len()
        );
        manifest.gops
    } else {
        Vec::new()
    };

    eprintln!("rewriting and replay-verifying pictures in O(1) frame memory");
    let mut overlay_error: Option<Box<dyn std::error::Error>> = None;
    let rewritten = mpeg2_subpatch::rewrite_with_overlay_and_gop_budgets(
        &source,
        &syntax,
        &forced_rows,
        &gop_budgets,
        mpeg2_subpatch::Limits::default(),
        |display_index, frame| {
            if overlay_error.is_some() || !active_display_frames.contains(&display_index) {
                return;
            }
            let offset = display_index as u64 * frame_bytes_u64;
            let result = (|| -> Result<(), Box<dyn std::error::Error>> {
                control.seek(SeekFrom::Start(offset))?;
                control.read_exact(&mut control_frame)?;
                subtitled.seek(SeekFrom::Start(offset))?;
                subtitled.read_exact(&mut subtitled_frame)?;
                apply_raw_frame_delta_in_band(
                    frame,
                    &control_frame,
                    &subtitled_frame,
                    display_index,
                    config.first_slice,
                    config.last_slice,
                )?;
                Ok(())
            })();
            if let Err(err) = result {
                overlay_error = Some(err);
            }
        },
    )?;
    if let Some(err) = overlay_error {
        return Err(err);
    }
    let patch_manifest = build_patch_manifest(&rewritten.report)?;
    let report = build_report(
        &config,
        &rewritten,
        SeedSummary {
            display_frames: seed_display_frames,
            changed_samples: seed_changed_samples,
            first_slice: config.first_slice,
            last_slice: config.last_slice,
        },
        width,
        height,
        frame_bytes,
        frame_count,
        expected_raw_bytes,
        u64::try_from(source.len())?,
        sha256_bytes(&source),
        digest_hex(control_hash.finalize()),
        digest_hex(subtitled_hash.finalize()),
    );
    let report_bytes = json_bytes(&report)?;
    let manifest_bytes = json_bytes(&patch_manifest)?;
    write_new_outputs(&[
        (config.output_path.as_path(), &rewritten.bytes),
        (config.report_path.as_path(), &report_bytes),
        (config.patch_manifest_path.as_path(), &manifest_bytes),
    ])?;
    println!(
        "pictures={} rewritten_pictures={} rewritten_slices={} full_picture_fallbacks={} omitted_pictures={} carriers={} carrier_bytes={} encoded_bytes={} changed_bytes={}",
        rewritten.report.pictures,
        rewritten.report.rewritten_pictures,
        rewritten.report.rewritten_slices,
        rewritten.report.full_picture_fallbacks,
        rewritten.report.omitted_pictures.len(),
        rewritten.report.carriers.len(),
        rewritten.report.carrier_bytes,
        rewritten.report.encoded_bytes,
        rewritten.report.changed_bytes,
    );
    Ok(())
}

fn preflight_new_outputs(paths: &[&Path]) -> Result<(), Box<dyn std::error::Error>> {
    let mut seen = HashSet::new();
    for path in paths {
        if !seen.insert(*path) {
            return Err(format!("duplicate output path: {}", path.display()).into());
        }
        if path.exists() {
            return Err(format!("refusing to overwrite existing path: {}", path.display()).into());
        }
    }
    Ok(())
}

fn write_new_outputs(outputs: &[(&Path, &[u8])]) -> Result<(), Box<dyn std::error::Error>> {
    for (path, bytes) in outputs {
        let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
        file.write_all(bytes)?;
    }
    Ok(())
}
