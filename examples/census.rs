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
    let compatible_pictures = syntax
        .pictures()
        .iter()
        .filter(|picture| picture.is_writer_compatible())
        .count();
    let compatible_slices: usize = syntax
        .pictures()
        .iter()
        .filter(|picture| picture.is_writer_compatible())
        .map(|picture| picture.slices().len())
        .sum();
    println!(
        "writer-compatible pictures: {compatible_pictures}/{}",
        syntax.pictures().len()
    );
    println!(
        "writer-compatible frame slices: {compatible_slices}/{}",
        census.slices
    );
    Ok(())
}
