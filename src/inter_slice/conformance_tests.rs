use super::*;
use crate::{decode, MotionVectorPel};
use oxideav_mpeg12video::frame_assembly::IntraPictureParams;
use oxideav_mpeg12video::inter_encoder::encode_i_p_b;
use oxideav_mpeg12video::slice_header::{SliceContext, SliceHeader};
use oxideav_mpeg12video::slice_macroblock_walk::{walk_slice_at, SliceWalkContext};
use std::io::Write;
use std::process::{Command, Stdio};

fn patterned_frame(width: usize, height: usize, luma: impl Fn(usize, usize) -> u8) -> FrameBuffer {
    let mut frame = FrameBuffer::new(width, height, ChromaFormat::Yuv420);
    for y in 0..height {
        for x in 0..width {
            frame.y.put_sample(x, y, luma(x, y));
        }
    }
    for y in 0..height.div_ceil(2) {
        for x in 0..width.div_ceil(2) {
            frame.cb.put_sample(x, y, 96 + ((x + y) % 48) as u8);
            frame.cr.put_sample(x, y, 160 - ((x * 3 + y) % 48) as u8);
        }
    }
    frame
}

fn prediction_target(
    width: usize,
    height: usize,
    references: ReferenceFrames<'_>,
    motions: &[FrameMotion],
) -> FrameBuffer {
    let geometry = FrameBuffer::new(width, height, ChromaFormat::Yuv420);
    let mut target = geometry.clone();
    for (mb_col, &motion) in motions.iter().enumerate() {
        let (luma, cb, cr) =
            predict_frame_macroblock_planes(&geometry, references, mb_col, 0, motion)
                .expect("form synthetic prediction");
        for y in 0..16 {
            for x in 0..16 {
                target.y.put_sample(mb_col * 16 + x, y, luma[y * 16 + x]);
            }
        }
        for y in 0..8 {
            for x in 0..8 {
                target.cb.put_sample(mb_col * 8 + x, y, cb[y * 8 + x]);
                target.cr.put_sample(mb_col * 8 + x, y, cr[y * 8 + x]);
            }
        }
    }
    target
}

fn replace_b_picture_slice(stream: &[u8], replacement: &[u8]) -> Vec<u8> {
    let picture_starts: Vec<_> = stream
        .windows(4)
        .enumerate()
        .filter_map(|(at, bytes)| (bytes == [0, 0, 1, 0]).then_some(at))
        .collect();
    assert_eq!(picture_starts.len(), 3, "synthetic stream is I, P, B");
    let b_start = picture_starts[2];
    let slice_start = stream[b_start..]
        .windows(4)
        .position(|bytes| bytes == [0, 0, 1, 1])
        .map(|at| b_start + at)
        .expect("B-picture slice start");
    let slice_end = stream[slice_start + 4..]
        .windows(4)
        .position(|bytes| bytes[..3] == [0, 0, 1])
        .map(|at| slice_start + 4 + at)
        .expect("start code after B-picture slice");
    let mut patched = stream.to_vec();
    patched.splice(slice_start..slice_end, replacement.iter().copied());
    patched
}

fn ffmpeg_decode_yuv420(stream: &[u8]) -> Option<Vec<u8>> {
    if Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_err()
    {
        eprintln!("skip independent B-skip check: ffmpeg is unavailable");
        return None;
    }
    let mut child = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-threads",
            "1",
            "-cpuflags",
            "0",
            "-f",
            "mpegvideo",
            "-i",
            "pipe:0",
            "-vsync",
            "0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ffmpeg");
    child
        .stdin
        .take()
        .expect("ffmpeg stdin")
        .write_all(stream)
        .expect("write MPEG-2 stream to ffmpeg");
    let output = child.wait_with_output().expect("wait for ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg rejected synthetic MPEG-2 stream: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Some(output.stdout)
}

#[test]
fn bidirectional_skip_is_equivalent_across_oxideav_and_ffmpeg() {
    // Construct an I/P anchor pair, then replace its B-picture slice with
    // two encodings of the same zero-residual predictions: one spells out
    // every macroblock and one uses §7.6.6.4 address gaps. The direction
    // transition in the middle proves a skip inherits both the previous
    // coded direction and the corresponding unchanged PMV bank.
    let width = 6 * 16;
    let height = 16;
    let params = IntraPictureParams::new(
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
    let i_source = patterned_frame(width, height, |x, y| (24 + (x * 3 + y * 5) % 96) as u8);
    let p_source = patterned_frame(width, height, |x, y| (232 - (x * 5 + y * 3) % 96) as u8);
    let b_seed = patterned_frame(width, height, |x, y| (80 + (x * 7 + y * 11) % 96) as u8);
    let retail = encode_i_p_b(&i_source, &b_seed, &p_source, params, 4, 1, 1)
        .expect("encode synthetic I/P/B stream");
    let retail_frames = decode(&retail).expect("decode synthetic anchors");
    assert_eq!(retail_frames.len(), 3);
    let forward = &retail_frames[0].frame;
    let backward = &retail_frames[2].frame;

    let fwd = MotionVectorPel::new(2, 0);
    let bwd_bi = MotionVectorPel::new(4, 0);
    let bwd_only = MotionVectorPel::new(-2, 0);
    let motions = vec![
        FrameMotion::bidirectional(fwd, bwd_bi),
        FrameMotion::bidirectional(fwd, bwd_bi),
        FrameMotion::bidirectional(fwd, bwd_bi),
        FrameMotion::backward(bwd_only),
        FrameMotion::backward(bwd_only),
        FrameMotion::backward(bwd_only),
    ];
    let references = ReferenceFrames::bidirectional(forward, backward);
    let target = prediction_target(width, height, references, &motions);
    let inter_params = InterSliceParams::defaults(PictureCodingType::Bidirectional, width, height);

    let mut explicit_reconstruction = FrameBuffer::new(width, height, ChromaFormat::Yuv420);
    let explicit = encode_inter_slice_impl(
        &target,
        &mut explicit_reconstruction,
        references,
        inter_params,
        0,
        4,
        &motions,
        false,
        SkipPolicy::PredictiveOnly,
    )
    .expect("encode explicit B-picture slice");
    let mut skipped_reconstruction = FrameBuffer::new(width, height, ChromaFormat::Yuv420);
    let skipped = encode_inter_slice_impl(
        &target,
        &mut skipped_reconstruction,
        references,
        inter_params,
        0,
        4,
        &motions,
        false,
        SkipPolicy::AllInterPictures,
    )
    .expect("encode skipped B-picture slice");
    assert_eq!(skipped_reconstruction, explicit_reconstruction);
    assert!(skipped.len() < explicit.len());

    let header = SliceHeader::parse(&skipped, SliceContext::non_scalable(height as u32))
        .expect("parse skipped B-picture slice");
    let walk = walk_slice_at(
        &skipped,
        header.body_bit_position,
        SliceWalkContext::first_slice(6, 0, PictureCodingType::Bidirectional, 4),
    )
    .expect("walk skipped B-picture slice");
    let addresses_and_gaps: Vec<_> = walk
        .macroblocks
        .iter()
        .map(|mb| (mb.macroblock_address, mb.skipped_macroblock_count))
        .collect();
    assert_eq!(addresses_and_gaps, [(0, 0), (3, 2), (5, 1)]);

    let explicit_stream = replace_b_picture_slice(&retail, &explicit);
    let skipped_stream = replace_b_picture_slice(&retail, &skipped);
    let explicit_frames = decode(&explicit_stream).expect("replay explicit B-picture stream");
    let skipped_frames = decode(&skipped_stream).expect("replay skipped B-picture stream");
    assert_eq!(skipped_frames[1].frame, explicit_frames[1].frame);
    assert_eq!(skipped_frames[1].frame, skipped_reconstruction);

    let Some(explicit_yuv) = ffmpeg_decode_yuv420(&explicit_stream) else {
        return;
    };
    let skipped_yuv = ffmpeg_decode_yuv420(&skipped_stream).expect("ffmpeg was available");
    assert_eq!(skipped_yuv.len(), explicit_yuv.len());
    if let Some((offset, (&explicit_sample, &skipped_sample))) = explicit_yuv
        .iter()
        .zip(&skipped_yuv)
        .enumerate()
        .find(|(_, (explicit, skipped))| explicit != skipped)
    {
        let frame_bytes = width * height * 3 / 2;
        panic!(
            "FFmpeg B-skip reconstruction differs from the explicit form at raw offset \
             {offset} (frame {}, in-frame byte {}): explicit={explicit_sample}, \
             skipped={skipped_sample}",
            offset / frame_bytes,
            offset % frame_bytes,
        );
    }
}

#[test]
fn bidirectional_skip_does_not_reuse_motion_across_the_reference_border() {
    let width = 7 * 16;
    let height = 16;
    let forward = patterned_frame(width, height, |x, y| (x * 5 + y * 7) as u8);
    let backward = patterned_frame(width, height, |x, y| 255 - (x * 3 + y * 11) as u8);
    let references = ReferenceFrames::bidirectional(&forward, &backward);
    let zero = MotionVectorPel::new(0, 0);
    let right = MotionVectorPel::new(40, 0);

    // The vector is legal when explicitly established at column four, but an
    // address gap must not reuse it at column five: that would request luma
    // samples through x=115 from a 112-wide coded reference picture.
    let selected = vec![
        FrameMotion::forward(zero),
        FrameMotion::forward(zero),
        FrameMotion::forward(zero),
        FrameMotion::forward(zero),
        FrameMotion::forward(right),
        FrameMotion::forward(zero),
        FrameMotion::forward(zero),
    ];
    let mut target_motions = selected.clone();
    target_motions[5] = FrameMotion::forward(right);
    let target = prediction_target(width, height, references, &target_motions);
    let mut reconstruction = FrameBuffer::new(width, height, ChromaFormat::Yuv420);
    let params = InterSliceParams {
        forward_f_code_horizontal: 4,
        ..InterSliceParams::defaults(PictureCodingType::Bidirectional, width, height)
    };
    let slice = encode_inter_slice_impl(
        &target,
        &mut reconstruction,
        references,
        params,
        0,
        4,
        &selected,
        false,
        SkipPolicy::AllInterPictures,
    )
    .expect("encode boundary-safe B-picture slice");

    let header = SliceHeader::parse(&slice, SliceContext::non_scalable(height as u32))
        .expect("parse boundary-safe B-picture slice");
    let walk = walk_slice_at(
        &slice,
        header.body_bit_position,
        SliceWalkContext::first_slice_with_block_decoding(
            width.div_ceil(16) as u32,
            0,
            PictureCodingType::Bidirectional,
            4,
            oxideav_mpeg12video::picture_header::PictureStructure::Frame,
            true,
            4,
            1,
            1,
            1,
            false,
            ChromaFormat::Yuv420,
            false,
            false,
            0,
            false,
        ),
    )
    .expect("walk boundary-safe B-picture slice");
    let addresses_and_gaps: Vec<_> = walk
        .macroblocks
        .iter()
        .map(|mb| (mb.macroblock_address, mb.skipped_macroblock_count))
        .collect();
    assert_eq!(addresses_and_gaps, [(0, 0), (4, 3), (5, 0), (6, 0)]);
    assert!(frame_prediction_is_in_bounds(
        width,
        height,
        4,
        0,
        selected[4]
    ));
    assert!(!frame_prediction_is_in_bounds(
        width,
        height,
        5,
        0,
        selected[4]
    ));
}
