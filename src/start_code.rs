/// Iterate over H.262 elementary-stream start codes as `(offset, code)` pairs.
///
/// This recognizes only the byte prefix. Packet framing, resynchronization and
/// the meaning of each code remain with the caller.
#[inline]
pub fn start_codes(bytes: &[u8]) -> impl Iterator<Item = (usize, u8)> + '_ {
    bytes.windows(4).enumerate().filter_map(|(offset, window)| {
        (window[0] == 0 && window[1] == 0 && window[2] == 1).then_some((offset, window[3]))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn owner_local_scan(bytes: &[u8]) -> Vec<(usize, u8)> {
        bytes
            .windows(4)
            .enumerate()
            .filter_map(|(offset, window)| {
                (window[..3] == [0, 0, 1]).then_some((offset, window[3]))
            })
            .collect()
    }

    #[test]
    fn shared_iterator_matches_both_previous_owner_scans() {
        let cases: &[&[u8]] = &[
            &[],
            &[0, 0, 1],
            &[0, 0, 1, 0],
            &[0, 0, 0, 1, 0xb3],
            &[0, 0, 1, 0xb3, 0, 0, 1, 0, 0, 0, 1, 0xb7],
            &[0xff, 0, 0, 1, 0xb8, 0, 0, 0, 1, 0xaf, 0xff],
        ];
        for bytes in cases {
            assert_eq!(
                start_codes(bytes).collect::<Vec<_>>(),
                owner_local_scan(bytes)
            );
        }
    }

    #[test]
    fn empty_short_and_terminal_prefixes_are_exact() {
        for bytes in [&[][..], &[0][..], &[0, 0][..], &[0, 0, 1][..]] {
            assert!(start_codes(bytes).next().is_none());
        }
        assert_eq!(
            start_codes(&[0, 0, 1, 0xb7]).collect::<Vec<_>>(),
            [(0, 0xb7)]
        );
        assert_eq!(
            start_codes(&[9, 0, 0, 1, 0xb7]).collect::<Vec<_>>(),
            [(1, 0xb7)]
        );
    }

    #[test]
    fn adjacent_codes_keep_both_boundaries() {
        assert_eq!(
            start_codes(&[0, 0, 1, 0xb3, 0, 0, 1, 0x00]).collect::<Vec<_>>(),
            [(0, 0xb3), (4, 0x00)]
        );
    }

    #[test]
    fn every_code_byte_is_retained() {
        for code in 0..=u8::MAX {
            assert_eq!(
                start_codes(&[0, 0, 1, code]).collect::<Vec<_>>(),
                [(0, code)]
            );
        }
    }
}
