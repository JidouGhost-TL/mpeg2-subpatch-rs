use super::validation::checked_area;

#[allow(clippy::too_many_arguments)]
pub(super) fn scan_raw_frame_delta_in_band(
    width: usize,
    height: usize,
    chroma_width: usize,
    chroma_height: usize,
    control: &[u8],
    subtitled: &[u8],
    display_index: usize,
    first_slice: usize,
    last_slice: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
    if first_slice == 0 || first_slice > last_slice {
        return Err("invalid slice band".into());
    }
    let first_row = first_slice - 1;
    let last_row = last_slice - 1;
    let y_bytes = checked_area(width, height, "visible luma")?;
    let chroma_bytes = checked_area(chroma_width, chroma_height, "visible chroma")?;
    let frame_bytes = y_bytes + 2 * chroma_bytes;
    if control.len() != frame_bytes || subtitled.len() != frame_bytes {
        return Err(format!(
            "raw delta frame has {}/{} control/subtitle bytes, expected {frame_bytes}",
            control.len(),
            subtitled.len()
        )
        .into());
    }
    let mut changed = scan_raw_plane_delta_in_band(
        width,
        height,
        &control[..y_bytes],
        &subtitled[..y_bytes],
        display_index,
        "Y",
        first_row * 16,
        (last_row + 1) * 16,
        16,
    )?;
    changed += scan_raw_plane_delta_in_band(
        chroma_width,
        chroma_height,
        &control[y_bytes..y_bytes + chroma_bytes],
        &subtitled[y_bytes..y_bytes + chroma_bytes],
        display_index,
        "Cb",
        first_row * 8,
        (last_row + 1) * 8,
        8,
    )?;
    changed += scan_raw_plane_delta_in_band(
        chroma_width,
        chroma_height,
        &control[y_bytes + chroma_bytes..],
        &subtitled[y_bytes + chroma_bytes..],
        display_index,
        "Cr",
        first_row * 8,
        (last_row + 1) * 8,
        8,
    )?;
    Ok(changed)
}

#[allow(clippy::too_many_arguments)]
fn scan_raw_plane_delta_in_band(
    raw_width: usize,
    raw_height: usize,
    control: &[u8],
    subtitled: &[u8],
    display_index: usize,
    plane_name: &'static str,
    start: usize,
    end: usize,
    lines_per_slice: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
    let raw_bytes = checked_area(raw_width, raw_height, "raw plane")?;
    if control.len() != raw_bytes || subtitled.len() != control.len() {
        return Err(format!("raw {plane_name} plane does not match visible geometry").into());
    }
    let end = end.min(raw_height);
    let mut changed = 0usize;
    for (offset, (&control, &subtitled)) in control.iter().zip(subtitled).enumerate() {
        if control == subtitled {
            continue;
        }
        let y = offset / raw_width;
        if !(start..end).contains(&y) {
            let slice = y / lines_per_slice + 1;
            return Err(format!(
                "display frame {display_index} subtitle delta reaches {plane_name} pixel row {y} (one-based MPEG slice {slice}), outside fixed slice band"
            )
            .into());
        }
        changed += 1;
    }
    Ok(changed)
}

pub(super) fn apply_raw_frame_delta_in_band(
    target: &mut mpeg2_subpatch::FrameBuffer,
    control: &[u8],
    subtitled: &[u8],
    display_index: usize,
    first_slice: usize,
    last_slice: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
    if first_slice == 0 || first_slice > last_slice {
        return Err("invalid slice band".into());
    }
    let first_row = first_slice - 1;
    let last_row = last_slice - 1;
    let (chroma_width, chroma_height) = target.visible_chroma_dims();
    let y_bytes = checked_area(target.width, target.height, "visible luma")?;
    let chroma_bytes = checked_area(chroma_width, chroma_height, "visible chroma")?;
    let frame_bytes = y_bytes + 2 * chroma_bytes;
    if control.len() != frame_bytes || subtitled.len() != frame_bytes {
        return Err(format!(
            "raw delta frame has {}/{} control/subtitle bytes, expected {frame_bytes}",
            control.len(),
            subtitled.len()
        )
        .into());
    }
    let mut changed = apply_raw_plane_delta_in_band(
        &mut target.y,
        target.width,
        target.height,
        &control[..y_bytes],
        &subtitled[..y_bytes],
        display_index,
        "Y",
        first_row * 16,
        (last_row + 1) * 16,
        16,
    )?;
    changed += apply_raw_plane_delta_in_band(
        &mut target.cb,
        chroma_width,
        chroma_height,
        &control[y_bytes..y_bytes + chroma_bytes],
        &subtitled[y_bytes..y_bytes + chroma_bytes],
        display_index,
        "Cb",
        first_row * 8,
        (last_row + 1) * 8,
        8,
    )?;
    changed += apply_raw_plane_delta_in_band(
        &mut target.cr,
        chroma_width,
        chroma_height,
        &control[y_bytes + chroma_bytes..],
        &subtitled[y_bytes + chroma_bytes..],
        display_index,
        "Cr",
        first_row * 8,
        (last_row + 1) * 8,
        8,
    )?;
    Ok(changed)
}

#[allow(clippy::too_many_arguments)]
fn apply_raw_plane_delta_in_band(
    target: &mut mpeg2_subpatch::Plane,
    raw_width: usize,
    raw_height: usize,
    control: &[u8],
    subtitled: &[u8],
    display_index: usize,
    plane_name: &'static str,
    start: usize,
    end: usize,
    lines_per_slice: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
    if raw_width > target.width() || raw_height > target.height() {
        return Err(format!("visible raw {plane_name} plane exceeds decoded storage").into());
    }
    let raw_bytes = checked_area(raw_width, raw_height, "raw plane")?;
    if control.len() != raw_bytes || subtitled.len() != control.len() {
        return Err(format!("raw {plane_name} plane does not match visible geometry").into());
    }
    let end = end.min(raw_height);
    let mut changed = 0usize;
    for (offset, (&control, &subtitled)) in control.iter().zip(subtitled).enumerate() {
        if control == subtitled {
            continue;
        }
        let x = offset % raw_width;
        let y = offset / raw_width;
        if !(start..end).contains(&y) {
            let slice = y / lines_per_slice + 1;
            return Err(format!(
                "display frame {display_index} subtitle delta reaches {plane_name} pixel row {y} (one-based MPEG slice {slice}), outside fixed slice band"
            )
            .into());
        }
        let retail = i16::from(target.get(x, y).expect("validated plane geometry"));
        let delta = i16::from(subtitled) - i16::from(control);
        target.put_sample(x, y, (retail + delta).clamp(0, 255) as u8);
        changed += 1;
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxideav_mpeg12video::sequence_extension::ChromaFormat;

    fn raw_frame(width: usize, height: usize, value: u8) -> Vec<u8> {
        let chroma_width = width.div_ceil(2);
        let chroma_height = height.div_ceil(2);
        vec![value; width * height + 2 * chroma_width * chroma_height]
    }

    #[test]
    fn display_order_delta_detection_applies_only_active_band_frames() {
        let mut target = mpeg2_subpatch::FrameBuffer::new(32, 32, ChromaFormat::Yuv420);
        let control = raw_frame(32, 32, 100);
        let mut subtitled = control.clone();
        subtitled[20 * 32 + 7] = 112;
        let changed =
            apply_raw_frame_delta_in_band(&mut target, &control, &subtitled, 17, 2, 2).unwrap();
        assert_eq!(changed, 1);
        assert_eq!(target.y.get(7, 20), Some(12));
        assert_eq!(target.y.get(7, 19), Some(0));
    }

    #[test]
    fn visible_yuv_geometry_leaves_macroblock_padding_untouched() {
        let mut target = mpeg2_subpatch::FrameBuffer::new(30, 18, ChromaFormat::Yuv420);
        assert_eq!((target.y.width(), target.y.height()), (32, 32));
        let control = raw_frame(30, 18, 100);
        let mut subtitled = control.clone();
        subtitled[17 * 30 + 29] = 112;
        let cb_offset = 30 * 18;
        subtitled[cb_offset + 8 * 15 + 14] = 105;
        let changed =
            apply_raw_frame_delta_in_band(&mut target, &control, &subtitled, 3, 2, 2).unwrap();
        assert_eq!(changed, 2);
        assert_eq!(target.y.get(29, 17), Some(12));
        assert_eq!(target.cb.get(14, 8), Some(5));
        assert_eq!(target.y.get(30, 17), Some(0));
        assert_eq!(target.y.get(0, 18), Some(0));
    }

    #[test]
    fn subtitle_delta_outside_fixed_band_reports_pixel_and_slice_rows() {
        let mut target = mpeg2_subpatch::FrameBuffer::new(32, 32, ChromaFormat::Yuv420);
        let control = raw_frame(32, 32, 100);
        let mut subtitled = control.clone();
        subtitled[15 * 32 + 7] = 112;
        let error =
            apply_raw_frame_delta_in_band(&mut target, &control, &subtitled, 17, 2, 2).unwrap_err();
        let error = error.to_string();
        assert!(error.contains("display frame 17"));
        assert!(error.contains("Y pixel row 15"));
        assert!(error.contains("one-based MPEG slice 1"));
    }

    #[test]
    fn signed_deltas_clamp_at_both_sample_limits() {
        let mut target = mpeg2_subpatch::FrameBuffer::new(16, 16, ChromaFormat::Yuv420);
        target.y.put_sample(0, 0, 10);
        target.y.put_sample(1, 0, 250);
        let control = raw_frame(16, 16, 100);
        let mut subtitled = control.clone();
        subtitled[0] = 0;
        subtitled[1] = 200;
        assert_eq!(
            apply_raw_frame_delta_in_band(&mut target, &control, &subtitled, 0, 1, 1).unwrap(),
            2
        );
        assert_eq!(target.y.get(0, 0), Some(0));
        assert_eq!(target.y.get(1, 0), Some(255));
    }

    #[test]
    fn raw_frame_length_must_match_exactly() {
        let mut target = mpeg2_subpatch::FrameBuffer::new(16, 16, ChromaFormat::Yuv420);
        let control = raw_frame(16, 16, 100);
        let mut short = control.clone();
        short.pop();
        assert!(apply_raw_frame_delta_in_band(&mut target, &short, &control, 0, 1, 1).is_err());
        let mut long = control.clone();
        long.push(0);
        assert!(apply_raw_frame_delta_in_band(&mut target, &long, &control, 0, 1, 1).is_err());
    }
}
