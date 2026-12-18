use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .ok_or("usage: census MPEG2_ES")?;
    let bytes = std::fs::read(&path)?;
    let census = mpeg2_subpatch::census(&bytes)?;
    println!("{census:#?}");
    let syntax = mpeg2_subpatch::parse_syntax(&bytes)?;
    let compatible = syntax
        .pictures
        .iter()
        .flat_map(|picture| &picture.slices)
        .filter(|slice| slice.frame_motions.is_some())
        .count();
    println!(
        "writer-compatible frame slices: {compatible}/{}",
        census.slices
    );
    Ok(())
}
