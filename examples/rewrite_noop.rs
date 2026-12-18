use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .ok_or("usage: rewrite_noop MPEG2_ES")?;
    let bytes = std::fs::read(&path)?;
    let rewritten = mpeg2_subpatch::rewrite_with_overlay(&bytes, |_, _| {})?;
    if rewritten.bytes != bytes {
        return Err("no-op rewrite changed the elementary stream".into());
    }
    println!("{:#?}", rewritten.report);
    Ok(())
}
