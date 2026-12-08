//! This file answers one question: How does a patch or receipt writer avoid truncating an existing file?
//! It provides: Exclusive creation for both model files and small receipts.
//! Read order: File creation, then the helper for writing bytes.
//! Why this file exists: A base model can be reached by several paths, including hard links.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;

pub fn create_new(path: &Path) -> Result<File, String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create directory '{}': {e}", parent.display()))?;
    }
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("create new file '{}': {e}", path.display()))
}

pub fn write_new(path: &Path, contents: &[u8]) -> Result<(), String> {
    create_new(path)?
        .write_all(contents)
        .map_err(|e| format!("write '{}': {e}", path.display()))
}
