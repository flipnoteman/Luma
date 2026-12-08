//! Hashes this crate's sources into `LUMA_CORE_SRC_REVISION`: part of the key of the structural kernel index (`hal::kidx`), whose
//! markers name a kernel by the program it was generated from, so a build whose generators differ never reads another's marker.

use std::path::Path;

fn walk(dir: &Path, files: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            walk(&path, files);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            files.push(path);
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=src");
    let mut files = Vec::new();
    walk(Path::new("src"), &mut files);
    files.sort();
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for file in files {
        let bytes = std::fs::read(&file).unwrap_or_default();
        for &byte in file.to_string_lossy().as_bytes().iter().chain(&[0]).chain(&bytes).chain(&[0]) {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    println!("cargo:rustc-env=LUMA_CORE_SRC_REVISION={hash:016x}");
}
