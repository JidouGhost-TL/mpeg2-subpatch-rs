use std::path::PathBuf;

use sha2::{Digest, Sha256};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .ok_or("usage: decode MPEG2_ES")?;
    let bytes = std::fs::read(&path)?;
    let frames = mpeg2_subpatch::decode(&bytes)?;
    let mut sequence_hash = Sha256::new();
    for (index, decoded) in frames.iter().enumerate() {
        sequence_hash.update(decoded.frame.y.samples());
        sequence_hash.update(decoded.frame.cb.samples());
        sequence_hash.update(decoded.frame.cr.samples());
        println!(
            "{index}\t{:?}\t{}\t{}x{}",
            decoded.picture_coding_type,
            decoded.temporal_reference,
            decoded.frame.width,
            decoded.frame.height
        );
    }
    println!("sha256\t{:x}", sequence_hash.finalize());
    Ok(())
}
