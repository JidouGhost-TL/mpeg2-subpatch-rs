use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .ok_or("usage: rewrite_noop MPEG2_ES")?;
    let bytes = std::fs::read(&path)?;
    let desired: Vec<_> = mpeg2_subpatch::decode(&bytes)?
        .into_iter()
        .map(|decoded| decoded.frame)
        .collect();
    let rewritten = mpeg2_subpatch::rewrite_display_frames(&bytes, &desired)?;
    if rewritten.bytes != bytes {
        return Err("no-op rewrite changed the elementary stream".into());
    }
    println!("{:#?}", rewritten.report);
    Ok(())
}
