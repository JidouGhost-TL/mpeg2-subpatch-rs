use std::ffi::OsString;
use std::path::PathBuf;

pub(super) const USAGE: &str = "usage: rewrite_bands SOURCE.m2v CONTROL.yuv SUBTITLED.yuv FIRST-SLICE LAST-SLICE OUTPUT.m2v REPORT.json PATCH-MANIFEST.json [GOP-BUDGETS.json]\n\nFIRST-SLICE and LAST-SLICE are inclusive, one-based MPEG slice rows.\nThe command discovers changed display frames from the matched YUV420p inputs and rejects any changed sample outside that band. GOP-BUDGETS enables variable picture sizes within fixed container GOP byte budgets.";

#[derive(Debug)]
pub(super) struct Config {
    pub source_path: PathBuf,
    pub control_path: PathBuf,
    pub subtitled_path: PathBuf,
    pub first_slice: usize,
    pub last_slice: usize,
    pub output_path: PathBuf,
    pub report_path: PathBuf,
    pub patch_manifest_path: PathBuf,
    pub gop_budgets_path: Option<PathBuf>,
}

pub(super) fn parse_args(
    args: Vec<OsString>,
) -> Result<Option<Config>, Box<dyn std::error::Error>> {
    if args.len() == 1 && (args[0] == "-h" || args[0] == "--help") {
        return Ok(None);
    }
    let mut args = args.into_iter();
    let source_path = PathBuf::from(required_arg(&mut args, "source MPEG-2 stream")?);
    let control_path = PathBuf::from(required_arg(&mut args, "no-subtitle control YUV")?);
    let subtitled_path = PathBuf::from(required_arg(&mut args, "subtitled YUV")?);
    let first_slice = parse_slice_argument(args.next(), "first slice")?;
    let last_slice = parse_slice_argument(args.next(), "last slice")?;
    let output_path = PathBuf::from(required_arg(&mut args, "output MPEG-2 stream")?);
    let report_path = PathBuf::from(required_arg(&mut args, "rewrite report")?);
    let patch_manifest_path = PathBuf::from(required_arg(&mut args, "patch manifest")?);
    let gop_budgets_path = args.next().map(PathBuf::from);
    if args.next().is_some() {
        return Err(format!("too many arguments\n\n{USAGE}").into());
    }
    if first_slice == 0 || first_slice > last_slice {
        return Err(format!(
            "invalid inclusive one-based slice band {first_slice}..={last_slice}\n\n{USAGE}"
        )
        .into());
    }
    if last_slice > usize::from(mpeg2_subpatch::MAX_SLICE_VERTICAL_POSITION) {
        return Err(format!(
            "last slice {last_slice} exceeds the supported MPEG vertical-position limit {}\n\n{USAGE}",
            mpeg2_subpatch::MAX_SLICE_VERTICAL_POSITION
        )
        .into());
    }
    Ok(Some(Config {
        source_path,
        control_path,
        subtitled_path,
        first_slice,
        last_slice,
        output_path,
        report_path,
        patch_manifest_path,
        gop_budgets_path,
    }))
}

fn required_arg(
    args: &mut impl Iterator<Item = OsString>,
    name: &'static str,
) -> Result<OsString, Box<dyn std::error::Error>> {
    args.next()
        .ok_or_else(|| format!("missing {name}\n\n{USAGE}").into())
}

fn parse_slice_argument(
    argument: Option<OsString>,
    name: &'static str,
) -> Result<usize, Box<dyn std::error::Error>> {
    let argument = argument.ok_or_else(|| format!("missing {name}\n\n{USAGE}"))?;
    argument
        .to_str()
        .ok_or_else(|| format!("{name} is not UTF-8\n\n{USAGE}"))?
        .parse()
        .map_err(|_| format!("{name} is not an integer\n\n{USAGE}").into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn help_and_invalid_bands_are_self_describing() {
        assert!(parse_args(vec![OsString::from("--help")])
            .unwrap()
            .is_none());
        let error = parse_args(Vec::new()).unwrap_err().to_string();
        assert!(error.contains("usage: rewrite_bands"));
        let args = ["a", "b", "c", "0", "45", "d", "e", "f"]
            .into_iter()
            .map(OsString::from)
            .collect();
        let error = parse_args(args).unwrap_err().to_string();
        assert!(error.contains("inclusive one-based"));
    }
}
