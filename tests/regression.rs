use mpeg2_subpatch::{
    census, census_with_limits, decode, decode_with_limits, encode_inter_slice, encode_intra_slice,
    parse_syntax, parse_syntax_with_limits, rewrite_display_frames,
    rewrite_display_frames_with_forced_rows_and_limits, rewrite_display_frames_with_gop_budgets,
    rewrite_display_frames_with_gop_budgets_and_limits, rewrite_with_overlay,
    rewrite_with_overlay_and_gop_budgets, rewrite_with_overlay_and_limits, CensusError,
    ChromaFormat, CodecError, DecodeError, EncodeError, FrameBuffer, FrameMotion, GopBudget,
    InterError, InterSliceParams, IntraSliceParams, Limits, ManifestError, MotionVectorPel,
    PictureCodingExtension, PictureCodingType, PictureStructure, Plane, ReferenceFrames,
    RewriteError, SyntaxError, WriterProfileError, MAX_WRITER_HEIGHT,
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
    assert_eq!(gop0_idx, 0);
    assert_eq!(gop1_idx, 1);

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

#[test]
fn dense_start_codes_under_small_limits_return_structured_limit_errors() {
    // Prefix with a valid 32x16 sequence header + picture start, then flood
    // with thousands of slice start codes (0x00 0x00 0x01 0x01).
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
    let mut dense =
        encode_intra_picture(&sample_frame(32, 16, ChromaFormat::Yuv420, 1), params, 0, 8).unwrap();
    // Strip trailing sequence end so the slice codes belong to picture 0.
    if dense.ends_with(&[0, 0, 1, 0xb7]) {
        dense.truncate(dense.len() - 4);
    }
    for _ in 0..4096 {
        dense.extend_from_slice(&[0x00, 0x00, 0x01, 0x01]);
    }

    let mut limits = Limits::default();
    limits.max_slices = 2;
    assert!(matches!(
        parse_syntax_with_limits(&dense, limits),
        Err(SyntaxError::LimitExceeded {
            limit: "max_slices",
            ..
        })
    ));
    assert!(matches!(
        census_with_limits(&dense, limits),
        Err(CensusError::LimitExceeded {
            limit: "max_slices",
            ..
        })
    ));
    assert!(matches!(
        decode_with_limits(&dense, limits),
        Err(DecodeError::LimitExceeded {
            limit: "max_slices",
            ..
        })
    ));
}

#[test]
fn rewrite_enforces_restrictive_limits_against_previously_parsed_syntax() {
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
    let stream =
        encode_i_then_p_copy(&sample_frame(32, 16, ChromaFormat::Yuv420, 0), params, 8).unwrap();
    let syntax = parse_syntax(&stream).unwrap();
    let desired: Vec<_> = decode(&stream)
        .unwrap()
        .into_iter()
        .map(|d| d.frame)
        .collect();

    let mut lim_input = Limits::default();
    lim_input.max_input_bytes = stream.len() - 1;
    let mut lim_pictures = Limits::default();
    lim_pictures.max_pictures = 1;
    let mut lim_slices = Limits::default();
    lim_slices.max_slices = 1;
    let mut lim_width = Limits::default();
    lim_width.max_width = 16;
    let mut lim_height = Limits::default();
    lim_height.max_height = 8;

    for (limits, expected_limit) in [
        (lim_input, "max_input_bytes"),
        (lim_pictures, "max_pictures"),
        (lim_slices, "max_slices"),
        (lim_width, "max_width"),
        (lim_height, "max_height"),
    ] {
        assert!(matches!(
            rewrite_display_frames_with_forced_rows_and_limits(&stream, &syntax, &desired, &[], limits),
            Err(RewriteError::LimitExceeded { limit, .. }) if limit == expected_limit
        ));
        assert!(matches!(
            rewrite_display_frames_with_gop_budgets_and_limits(&stream, &syntax, &desired, &[], &[], limits),
            Err(RewriteError::LimitExceeded { limit, .. }) if limit == expected_limit
        ));
    }
}

#[test]
fn undersized_frame_buffer_plane_returns_structured_geometry_error() {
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
    let stream =
        encode_i_then_p_copy(&sample_frame(32, 16, ChromaFormat::Yuv420, 0), params, 8).unwrap();
    let mut desired: Vec<_> = decode(&stream)
        .unwrap()
        .into_iter()
        .map(|d| d.frame)
        .collect();

    // Keep valid 32x16 metadata on the P-picture target, but replace its luma
    // plane with an undersized 4x4 Plane (which previously panicked inside
    // rate-distortion fallback).
    desired[1].y = Plane::new(4, 4);
    assert!(matches!(
        rewrite_display_frames(&stream, &desired),
        Err(RewriteError::FrameGeometry {
            picture: 1,
            display: 1
        })
    ));

    // Low-level encoders also reject undersized planes with EncodeError::Geometry.
    assert!(matches!(
        encode_intra_slice(
            &desired[1],
            IntraSliceParams::defaults(PictureCodingType::Intra, 32, 16, ChromaFormat::Yuv420),
            0,
            8,
        ),
        Err(EncodeError::Geometry)
    ));
    let mut recon = desired[0].clone();
    let motions = [
        FrameMotion::forward(MotionVectorPel::new(0, 0)),
        FrameMotion::forward(MotionVectorPel::new(0, 0)),
    ];
    assert!(matches!(
        encode_inter_slice(
            &desired[1],
            &mut recon,
            ReferenceFrames::forward_only(&desired[0]),
            InterSliceParams::defaults(PictureCodingType::Predictive, 32, 16),
            0,
            8,
            &motions,
        ),
        Err(EncodeError::Geometry)
    ));
}

#[test]
fn sequence_end_plus_explicit_gop_header_coalesces_to_contiguous_gop_indices() {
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
        encode_i_then_p_copy(&sample_frame(32, 16, ChromaFormat::Yuv420, 11), params, 8).unwrap();
    assert!(gop0.ends_with(&[0x00, 0x00, 0x01, 0xb7]));

    // Insert an explicit 8-byte MPEG-2 group_of_pictures_header (0x000001b8)
    // immediately before the first picture of the second sequence.
    let gop1_first_pic = gop1
        .windows(4)
        .position(|w| w == [0x00, 0x00, 0x01, 0x00])
        .unwrap();
    let gop_header: [u8; 8] = [0x00, 0x00, 0x01, 0xb8, 0x00, 0x08, 0x00, 0x40];

    let mut source = Vec::with_capacity(gop0.len() + gop1.len() + gop_header.len());
    source.extend_from_slice(&gop0);
    source.extend_from_slice(&gop1[..gop1_first_pic]);
    source.extend_from_slice(&gop_header);
    source.extend_from_slice(&gop1[gop1_first_pic..]);

    let syntax = parse_syntax(&source).unwrap();
    assert_eq!(syntax.pictures().len(), 4);
    assert_eq!(syntax.pictures()[0].gop_index(), 0);
    assert_eq!(syntax.pictures()[1].gop_index(), 0);
    assert_eq!(syntax.pictures()[2].gop_index(), 1);
    assert_eq!(syntax.pictures()[3].gop_index(), 1);
    assert_eq!(
        syntax
            .pictures()
            .iter()
            .map(|p| p.display_index())
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );

    // Overflow picture 3 (in GOP 1) and apply a GopBudget specifically to GOP 1.
    let mut desired: Vec<_> = decode(&source)
        .unwrap()
        .into_iter()
        .map(|d| d.frame)
        .collect();
    for y in 0..16 {
        for x in 0..32 {
            desired[3]
                .y
                .put_sample(x, y, if (x + y) % 2 == 0 { 16 } else { 235 });
        }
    }
    let fixed = rewrite_display_frames(&source, &desired).unwrap();
    assert_eq!(fixed.report.omitted_pictures.len(), 1);
    let extra = fixed.report.omitted_pictures[0].minimum_encoded_bytes
        - fixed.report.omitted_pictures[0].allocation_bytes;

    let rewritten = rewrite_display_frames_with_gop_budgets(
        &source,
        &syntax,
        &desired,
        &[],
        &[GopBudget {
            gop_index: 1,
            extra_bytes: extra,
        }],
    )
    .unwrap();
    assert!(rewritten.report.omitted_pictures.is_empty());
    assert_eq!(rewritten.report.gop_expansions.len(), 1);
    assert_eq!(rewritten.report.gop_expansions[0].gop_index, 1);
    assert_eq!(decode(&rewritten.bytes).unwrap().len(), 4);
}

#[test]
fn undersized_inter_reference_planes_return_geometry_error() {
    use mpeg2_subpatch::{
        encode_inter_slice, EncodeError, FrameMotion, InterSliceParams, MotionVectorPel,
        PictureCodingType, ReferenceFrames,
    };

    let valid = FrameBuffer::new(32, 16, ChromaFormat::Yuv420);
    let mut recon = valid.clone();
    let mut bad_fwd_chroma = valid.clone();
    bad_fwd_chroma.cb = Plane::new(8, 8); // expected 16x8 for 32x16 4:2:0

    let mut bad_bwd_luma = valid.clone();
    bad_bwd_luma.y = Plane::new(16, 16); // expected 32x16

    let weight = [[16u8; 8]; 8];
    let p_params = InterSliceParams {
        width: 32,
        height: 16,
        chroma_format: ChromaFormat::Yuv420,
        picture_coding_type: PictureCodingType::Predictive,
        forward_f_code_horizontal: 1,
        forward_f_code_vertical: 1,
        backward_f_code_horizontal: 15,
        backward_f_code_vertical: 15,
        frame_pred_frame_dct: true,
        q_scale_type: false,
        alternate_scan: false,
        non_intra_weight: &weight,
    };
    let motions = [FrameMotion::forward(MotionVectorPel::new(0, 0)); 2];
    let err = encode_inter_slice(
        &valid,
        &mut recon,
        ReferenceFrames {
            forward: Some(&bad_fwd_chroma),
            backward: None,
        },
        p_params,
        0,
        8,
        &motions,
    )
    .unwrap_err();
    assert!(matches!(err, EncodeError::Geometry), "got {err:?}");

    let b_params = InterSliceParams {
        picture_coding_type: PictureCodingType::Bidirectional,
        backward_f_code_horizontal: 1,
        backward_f_code_vertical: 1,
        ..p_params
    };
    let b_motions =
        [FrameMotion::bidirectional(MotionVectorPel::new(0, 0), MotionVectorPel::new(0, 0)); 2];
    let err = encode_inter_slice(
        &valid,
        &mut recon,
        ReferenceFrames {
            forward: Some(&valid),
            backward: Some(&bad_bwd_luma),
        },
        b_params,
        0,
        8,
        &b_motions,
    )
    .unwrap_err();
    assert!(matches!(err, EncodeError::Geometry), "got {err:?}");
}

#[test]
fn extreme_geometry_dimensions_return_error_without_overflow() {
    use mpeg2_subpatch::{encode_intra_slice, EncodeError, IntraSliceParams, PictureCodingType};

    let mut frame = FrameBuffer::new(16, 16, ChromaFormat::Yuv420);
    frame.width = usize::MAX;
    frame.height = usize::MAX;
    let params = IntraSliceParams::defaults(
        PictureCodingType::Intra,
        usize::MAX,
        usize::MAX,
        ChromaFormat::Yuv420,
    );
    let err = encode_intra_slice(&frame, params, 0, 8).unwrap_err();
    assert!(matches!(err, EncodeError::Geometry), "got {err:?}");
}

#[test]
fn streaming_overlay_matches_display_frames_bit_for_bit_on_i_p_b_and_drift_cancellation() {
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
    let stream = encode_i_p_b(
        &sample_frame(32, 16, ChromaFormat::Yuv420, 0),
        &sample_frame(32, 16, ChromaFormat::Yuv420, 10),
        &sample_frame(32, 16, ChromaFormat::Yuv420, 20),
        params,
        8,
        3,
        2,
    )
    .unwrap();
    let clean_frames: Vec<_> = decode(&stream)
        .unwrap()
        .into_iter()
        .map(|d| d.frame)
        .collect();
    assert_eq!(clean_frames.len(), 3);

    // Cue-start on I (display 0), steady-cue on B (display 1), cue-end on P (display 2).
    // If patched reconstruction were passed to the callback instead of the clean source
    // frame, display 1 would double-burn and display 2 would fail to cancel drift.
    let apply_cue = |display_index: usize, frame: &mut FrameBuffer| {
        if display_index == 0 || display_index == 1 {
            for y in 4..12 {
                for x in 6..26 {
                    let sample = frame.y.get(x, y).unwrap().saturating_add(24);
                    frame.y.put_sample(x, y, sample);
                }
            }
        }
    };

    let mut desired = clean_frames.clone();
    for (display_index, frame) in desired.iter_mut().enumerate() {
        apply_cue(display_index, frame);
    }

    let batched = rewrite_display_frames(&stream, &desired).unwrap();
    let streaming = rewrite_with_overlay(&stream, |display_index, frame| {
        // Verify callback receives the clean unpatched source frame, never drifted pixels.
        assert_eq!(frame.y.samples(), clean_frames[display_index].y.samples());
        assert_eq!(frame.cb.samples(), clean_frames[display_index].cb.samples());
        assert_eq!(frame.cr.samples(), clean_frames[display_index].cr.samples());
        apply_cue(display_index, frame);
    })
    .unwrap();

    assert_eq!(streaming.bytes, batched.bytes);
    assert_eq!(streaming.report, batched.report);
    assert!(streaming.report.rewritten_pictures >= 2);
    assert!(streaming.report.changed_bytes > 0);
    assert_eq!(decode(&streaming.bytes).unwrap().len(), 3);

    // Also verify no-op streaming rewrite is byte-identical.
    let noop = rewrite_with_overlay(&stream, |_, _| {}).unwrap();
    assert_eq!(noop.bytes, stream);
    assert_eq!(noop.report.changed_bytes, 0);
    assert_eq!(noop.report.rewritten_pictures, 0);
}

#[test]
fn streaming_overlay_matches_display_frames_bit_for_bit_on_multi_gop_expansion() {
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

    // Two concatenated sequences separated by 0x000001b7 (sequence_end_code).
    let mut source = Vec::with_capacity(gop0.len() + gop1.len());
    source.extend_from_slice(&gop0);
    source.extend_from_slice(&gop1);
    let syntax = parse_syntax(&source).unwrap();

    let apply_overflow_pattern = |display_index: usize, frame: &mut FrameBuffer| {
        if display_index == 1 || display_index == 3 {
            for y in 0..16 {
                for x in 0..32 {
                    frame
                        .y
                        .put_sample(x, y, if (x + y) % 2 == 0 { 16 } else { 235 });
                }
            }
        }
    };

    let mut desired: Vec<_> = decode(&source)
        .unwrap()
        .into_iter()
        .map(|d| d.frame)
        .collect();
    for (display_index, frame) in desired.iter_mut().enumerate() {
        apply_overflow_pattern(display_index, frame);
    }

    let fixed = rewrite_with_overlay(&source, apply_overflow_pattern).unwrap();
    assert_eq!(fixed.report.omitted_pictures.len(), 2);
    let budgets = vec![
        GopBudget {
            gop_index: 0,
            extra_bytes: fixed.report.omitted_pictures[0].minimum_encoded_bytes
                - fixed.report.omitted_pictures[0].allocation_bytes,
        },
        GopBudget {
            gop_index: 1,
            extra_bytes: fixed.report.omitted_pictures[1].minimum_encoded_bytes
                - fixed.report.omitted_pictures[1].allocation_bytes,
        },
    ];

    let batched = rewrite_display_frames_with_gop_budgets_and_limits(
        &source,
        &syntax,
        &desired,
        &[],
        &budgets,
        Limits::default(),
    )
    .unwrap();

    let mut callback_invocations = 0usize;
    let streaming = rewrite_with_overlay_and_gop_budgets(
        &source,
        &syntax,
        &[],
        &budgets,
        Limits::default(),
        |display_index, frame| {
            callback_invocations += 1;
            apply_overflow_pattern(display_index, frame);
        },
    )
    .unwrap();

    assert_eq!(streaming.bytes, batched.bytes);
    assert_eq!(streaming.report, batched.report);
    assert!(streaming.report.omitted_pictures.is_empty());
    assert_eq!(streaming.report.gop_expansions.len(), 2);
    // Callback must have been called across both the initial pass and the expanded retry pass.
    assert!(callback_invocations >= 8);
}

#[test]
fn streaming_overlay_rejects_corrupted_plane_geometry_from_callback() {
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
    let stream =
        encode_i_then_p_copy(&sample_frame(32, 16, ChromaFormat::Yuv420, 0), params, 8).unwrap();
    let syntax = parse_syntax(&stream).unwrap();

    let err = rewrite_with_overlay_and_limits(
        &stream,
        &syntax,
        &[],
        Limits::default(),
        |display_index, frame| {
            if display_index == 0 {
                frame.y = Plane::new(16, 16);
            }
        },
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            RewriteError::FrameGeometry {
                picture: 0,
                display: 0
            }
        ),
        "expected FrameGeometry error, got {err:?}"
    );
}
