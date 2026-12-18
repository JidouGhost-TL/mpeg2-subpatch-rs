pub(super) fn checked_area(
    width: usize,
    height: usize,
    name: &'static str,
) -> Result<usize, Box<dyn std::error::Error>> {
    width
        .checked_mul(height)
        .ok_or_else(|| format!("{name} dimensions overflow usize").into())
}

pub(super) fn validate_constant_syntax_geometry(
    syntax: &mpeg2_subpatch::StreamSyntax,
) -> Result<(usize, usize, mpeg2_subpatch::ChromaFormat), Box<dyn std::error::Error>> {
    let Some(first) = syntax.pictures().first() else {
        return Err("source stream contains no coded pictures".into());
    };
    for picture in syntax.pictures().iter().skip(1) {
        if picture.width() != first.width()
            || picture.height() != first.height()
            || picture.chroma_format() != first.chroma_format()
            || picture.progressive_sequence() != first.progressive_sequence()
        {
            return Err(format!(
                "display frame {} changes video geometry; matched raw YUV rewriting requires one constant geometry",
                picture.display_index()
            )
            .into());
        }
    }
    Ok((first.width(), first.height(), first.chroma_format()))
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

pub(super) fn validate_syntax_display_map(
    syntax: &mpeg2_subpatch::StreamSyntax,
) -> Result<Vec<usize>, Box<dyn std::error::Error>> {
    validate_display_indices(
        syntax
            .pictures()
            .iter()
            .map(|picture| picture.display_index()),
        syntax.pictures().len(),
    )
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
