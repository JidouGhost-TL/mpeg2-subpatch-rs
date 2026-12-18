use mpeg2_subpatch::{
    census, decode, parse_syntax, rewrite_display_frames, rewrite_display_frames_with_gop_budgets,
    ChromaFormat, CodecError, FrameBuffer, GopBudget, InterError, Limits, ManifestError,
    PictureCodingExtension, PictureCodingType, PictureStructure, RewriteError, WriterProfileError,
    MAX_WRITER_HEIGHT,
};
use oxideav_mpeg12video::frame_assembly::IntraPictureParams;
use oxideav_mpeg12video::inter_encoder::{encode_i_p_b, encode_i_then_p, encode_i_then_p_copy};
use oxideav_mpeg12video::intra_encoder::encode_intra_picture;

fn sample_frame(width: usize, height: usize, chroma: ChromaFormat, seed: usize) -> FrameBuffer {
    let mut frame = FrameBuffer::new(width, height, chroma);
    for y in 0..height {
        for x in 0..width {
            frame
                .y
                .put_sample(x, y, ((x * 11 + y * 5 + seed) & 0xff) as u8);
        }
    }
    let (cw, ch) = frame.visible_chroma_dims();
    for y in 0..ch {
        for x in 0..cw {
            frame.cb.put_sample(x, y, (100 + (seed % 40)) as u8);
            frame.cr.put_sample(x, y, (150 - (seed % 40)) as u8);
        }
    }
    frame
}

fn assert_fixed_carrier_invariants(source: &[u8], rewritten: &mpeg2_subpatch::RewrittenStream) {
    assert_eq!(rewritten.bytes.len(), source.len());
    let mut prev_end = 0usize;
    for carrier in &rewritten.report.carriers {
        assert!(carrier.output_range.start >= prev_end);
        assert!(carrier.output_range.start < carrier.output_range.end);
        assert!(carrier.output_range.end <= rewritten.bytes.len());
        assert!(carrier.encoded_bytes <= carrier.output_range.len());
        prev_end = carrier.output_range.end;
    }
    for (idx, (&src, &dst)) in source.iter().zip(&rewritten.bytes).enumerate() {
        if src != dst {
            assert!(
                rewritten
                    .report
                    .carriers
                    .iter()
                    .any(|c| c.output_range.contains(&idx)),
                "changed byte at offset {idx} is not covered by any reported carrier"
            );
        }
    }
    assert_eq!(
        parse_syntax(&rewritten.bytes).unwrap().pictures().len(),
        parse_syntax(source).unwrap().pictures().len()
    );
}

#[test]
fn two_independently_expanded_gops_report_exact_source_and_output_coordinates() {
    let params = IntraPictureParams::new(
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
    let gop0 =
        encode_i_then_p_copy(&sample_frame(32, 16, ChromaFormat::Yuv420, 0), params, 8).unwrap();
    let gop1 =
        encode_i_then_p_copy(&sample_frame(32, 16, ChromaFormat::Yuv420, 7), params, 8).unwrap();

    // Concatenate two independent sequences (each ends with 0x000001b7, which
    // starts a new GOP epoch in parse_syntax).
    let mut source = Vec::with_capacity(gop0.len() + gop1.len());
    source.extend_from_slice(&gop0);
    source.extend_from_slice(&gop1);

    let syntax = parse_syntax(&source).unwrap();
    assert_eq!(syntax.pictures().len(), 4);
    let gop0_idx = syntax.pictures()[1].gop_index();
    let gop1_idx = syntax.pictures()[3].gop_index();
    assert_ne!(gop0_idx, gop1_idx);

    let mut desired: Vec<_> = decode(&source)
        .unwrap()
        .into_iter()
        .map(|d| d.frame)
        .collect();
    // Force both P-copy pictures (display indices 1 and 3) to overflow their tiny carriers.
    for display_idx in [1usize, 3] {
        for y in 0..16 {
            for x in 0..32 {
                desired[display_idx]
                    .y
                    .put_sample(x, y, if (x + y) % 2 == 0 { 16 } else { 235 });
            }
        }
    }

    let fixed = rewrite_display_frames(&source, &desired).unwrap();
    assert_eq!(fixed.report.omitted_pictures.len(), 2);
    let extra0 = fixed.report.omitted_pictures[0].minimum_encoded_bytes
        - fixed.report.omitted_pictures[0].allocation_bytes;
    let extra1 = fixed.report.omitted_pictures[1].minimum_encoded_bytes
        - fixed.report.omitted_pictures[1].allocation_bytes;

    let rewritten = rewrite_display_frames_with_gop_budgets(
        &source,
        &syntax,
        &desired,
        &[],
        &[
            GopBudget {
                gop_index: gop0_idx,
                extra_bytes: extra0,
            },
            GopBudget {
                gop_index: gop1_idx,
                extra_bytes: extra1,
            },
        ],
    )
    .unwrap();

    assert!(rewritten.report.omitted_pictures.is_empty());
    assert_eq!(rewritten.bytes.len(), source.len() + extra0 + extra1);
    assert_eq!(rewritten.report.gop_expansions.len(), 2);

    let exp0 = rewritten.report.gop_expansions[0];
    let exp1 = rewritten.report.gop_expansions[1];
    assert_eq!(exp0.picture_index, 1);
    assert_eq!(exp0.source_insert_at, syntax.pictures()[1].range().end);
    assert_eq!(exp0.output_insert_at, exp0.source_insert_at);
    assert_eq!(exp0.extra_bytes, extra0);

    assert_eq!(exp1.picture_index, 3);
    assert_eq!(exp1.source_insert_at, syntax.pictures()[3].range().end);
    // Second expansion's output_insert_at is shifted by extra0 relative to source_insert_at.
    assert_eq!(exp1.output_insert_at, exp1.source_insert_at + extra0);
    assert_eq!(exp1.extra_bytes, extra1);

    assert_eq!(decode(&rewritten.bytes).unwrap().len(), 4);
}

#[test]
fn fixed_carrier_invariants_hold_for_predictive_and_bidirectional_rewrites() {
    let params = IntraPictureParams::new(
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
    let p_stream = encode_i_then_p(
        &sample_frame(32, 16, ChromaFormat::Yuv420, 0),
        &sample_frame(32, 16, ChromaFormat::Yuv420, 15),
        params,
        3,
        2,
    )
    .unwrap();
    let mut desired_p: Vec<_> = decode(&p_stream)
        .unwrap()
        .into_iter()
        .map(|d| d.frame)
        .collect();
    for y in 4..12 {
        for x in 8..24 {
            desired_p[1].y.put_sample(x, y, 220);
        }
    }
    let rewritten_p = rewrite_display_frames(&p_stream, &desired_p).unwrap();
    assert_fixed_carrier_invariants(&p_stream, &rewritten_p);

    let b_stream = encode_i_p_b(
        &sample_frame(32, 16, ChromaFormat::Yuv420, 0),
        &sample_frame(32, 16, ChromaFormat::Yuv420, 10),
        &sample_frame(32, 16, ChromaFormat::Yuv420, 20),
        params,
        8,
        3,
        2,
    )
    .unwrap();
    let mut desired_b: Vec<_> = decode(&b_stream)
        .unwrap()
        .into_iter()
        .map(|d| d.frame)
        .collect();
    for y in 6..14 {
        for x in 4..28 {
            let s = desired_b[1].y.get(x, y).unwrap().saturating_add(15);
            desired_b[1].y.put_sample(x, y, s);
        }
    }
    let rewritten_b = rewrite_display_frames(&b_stream, &desired_b).unwrap();
    assert_fixed_carrier_invariants(&b_stream, &rewritten_b);
}

#[test]
fn non_progressive_sequence_is_parsed_broadly_but_rejected_by_writer() {
    let frame = sample_frame(32, 32, ChromaFormat::Yuv420, 3);
    let non_progressive_params = IntraPictureParams::new(
        32,
        32,
        ChromaFormat::Yuv420,
        true,
        0,
        false,
        false,
        false,
        false, // progressive_sequence = false
    );
    let stream = encode_intra_picture(&frame, non_progressive_params, 0, 8).unwrap();

    // parse_syntax and census still succeed on non-progressive streams.
    let syntax = parse_syntax(&stream).unwrap();
    assert_eq!(syntax.pictures().len(), 1);
    assert!(!syntax.pictures()[0].progressive_sequence());
    assert!(!syntax.pictures()[0].is_writer_compatible());
    assert_eq!(census(&stream).unwrap().pictures, 1);

    // Writer rejects it with a structured WriterProfileError.
    let desired: Vec<_> = decode(&stream)
        .unwrap()
        .into_iter()
        .map(|d| d.frame)
        .collect();
    assert!(matches!(
        rewrite_display_frames(&stream, &desired),
        Err(RewriteError::Profile(
            WriterProfileError::NonProgressiveSequence { picture: 0 }
        ))
    ));
}

#[test]
fn yuv422_stream_is_rejected_by_writer_profile() {
    let frame = sample_frame(32, 16, ChromaFormat::Yuv422, 5);
    let params = IntraPictureParams::new(
        32,
        16,
        ChromaFormat::Yuv422,
        true,
        0,
        false,
        false,
        false,
        true,
    );
    let stream = encode_intra_picture(&frame, params, 0, 8).unwrap();
    let syntax = parse_syntax(&stream).unwrap();
    assert!(!syntax.pictures()[0].is_writer_compatible());

    let desired: Vec<_> = decode(&stream)
        .unwrap()
        .into_iter()
        .map(|d| d.frame)
        .collect();
    assert!(matches!(
        rewrite_display_frames(&stream, &desired),
        Err(RewriteError::Profile(
            WriterProfileError::UnsupportedChromaFormat {
                picture: 0,
                chroma_format: ChromaFormat::Yuv422,
            }
        ))
    ));
}

#[test]
fn public_reexports_are_accessible_from_crate_root() {
    let _ = MAX_WRITER_HEIGHT;
    let _ = Limits::default();
    let _ = ChromaFormat::Yuv420;
    let _ = PictureCodingType::Intra;
    let _ = PictureStructure::Frame;
    let _: Option<PictureCodingExtension> = None;
    let _: Option<CodecError> = None;
    let _: Option<InterError> = None;
    let _: Option<ManifestError> = None;
}
