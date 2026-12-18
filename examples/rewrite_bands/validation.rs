pub(super) fn checked_area(
    width: usize,
    height: usize,
    name: &'static str,
) -> Result<usize, Box<dyn std::error::Error>> {
    width
        .checked_mul(height)
        .ok_or_else(|| format!("{name} dimensions overflow usize").into())
}

pub(super) fn validate_constant_geometry(
    decoded: &[mpeg2_subpatch::DecodedFrame],
) -> Result<(), Box<dyn std::error::Error>> {
    let Some(first) = decoded.first().map(|decoded| &decoded.frame) else {
        return Err("source stream decoded no frames".into());
    };
    for (display_index, decoded) in decoded.iter().enumerate().skip(1) {
        let frame = &decoded.frame;
        if frame.width != first.width
            || frame.height != first.height
            || frame.chroma_format != first.chroma_format
            || frame.y.width() != first.y.width()
            || frame.y.height() != first.y.height()
            || frame.cb.width() != first.cb.width()
            || frame.cb.height() != first.cb.height()
            || frame.cr.width() != first.cr.width()
            || frame.cr.height() != first.cr.height()
        {
            return Err(format!(
                "display frame {display_index} changes video geometry; matched raw YUV rewriting requires one constant geometry"
            )
            .into());
        }
    }
    Ok(())
}

fn validate_display_indices(
    indices: impl IntoIterator<Item = usize>,
    frame_count: usize,
) -> Result<Vec<usize>, Box<dyn std::error::Error>> {
    let mut coded_by_display = vec![None; frame_count];
    for (coded_index, display_index) in indices.into_iter().enumerate() {
        let slot = coded_by_display.get_mut(display_index).ok_or_else(|| {
            format!(
                "coded picture {coded_index} maps to display index {display_index}, outside 0..{frame_count}"
            )
        })?;
        if let Some(previous) = slot.replace(coded_index) {
            return Err(format!(
                "coded pictures {previous} and {coded_index} both map to display index {display_index}"
            )
            .into());
        }
    }
    coded_by_display
        .into_iter()
        .enumerate()
        .map(|(display_index, coded)| {
            coded.ok_or_else(|| {
                format!("no coded picture maps to display index {display_index}").into()
            })
        })
        .collect()
}

pub(super) fn validate_display_map(
    syntax: &mpeg2_subpatch::StreamSyntax,
    decoded: &[mpeg2_subpatch::DecodedFrame],
) -> Result<Vec<usize>, Box<dyn std::error::Error>> {
    if syntax.pictures().len() != decoded.len() {
        return Err(format!(
            "syntax has {} coded pictures but decoder returned {} display frames",
            syntax.pictures().len(),
            decoded.len()
        )
        .into());
    }
    let coded_by_display = validate_display_indices(
        syntax
            .pictures()
            .iter()
            .map(|picture| picture.display_index()),
        decoded.len(),
    )?;
    for (display_index, decoded) in decoded.iter().enumerate() {
        let picture = &syntax.pictures()[coded_by_display[display_index]];
        if decoded.temporal_reference != picture.temporal_reference()
            || decoded.picture_coding_type != picture.picture_coding_type()
        {
            return Err(format!(
                "display frame {display_index} disagrees with coded picture {}: decoder temporal/type {}/{:?}, syntax {}/{:?}",
                picture.index(),
                decoded.temporal_reference,
                decoded.picture_coding_type,
                picture.temporal_reference(),
                picture.picture_coding_type(),
            )
            .into());
        }
    }
    Ok(coded_by_display)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_indices_must_be_a_complete_permutation() {
        assert_eq!(validate_display_indices([2, 0, 1], 3).unwrap(), [1, 2, 0]);
        assert!(validate_display_indices([0, 0, 2], 3).is_err());
        assert!(validate_display_indices([0, 1], 3).is_err());
        assert!(validate_display_indices([0, 1, 3], 3).is_err());
    }
}
