use anyhow::{Context, Result};
use pdfium_render::prelude::*;
use std::env;
use std::path::PathBuf;

pub fn initialize_pdfium() -> Result<Pdfium> {
    let library_name = Pdfium::pdfium_platform_library_name();
    let mut candidates = Vec::new();

    if let Ok(path) = env::var("PDFIUM_LIB_PATH") {
        candidates.push(PathBuf::from(path));
    }

    if let Ok(dir) = env::var("PDFIUM_LIB_DIR") {
        candidates.push(PathBuf::from(dir).join(&library_name));
    }

    if let Ok(exe_path) = env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            candidates.push(exe_dir.join(&library_name));
            candidates.push(exe_dir.join("pdfium").join(&library_name));
            candidates.push(exe_dir.join("bin").join(&library_name));
        }
    }

    if let Ok(current_dir) = env::current_dir() {
        candidates.push(current_dir.join(&library_name));
        candidates.push(current_dir.join("pdfium").join(&library_name));
        candidates.push(current_dir.join("pdfium").join("bin").join(&library_name));
        candidates.push(current_dir.join("bin").join(&library_name));
    }

    for candidate in candidates.iter().filter(|path| path.exists()) {
        match Pdfium::bind_to_library(candidate) {
            Ok(bindings) => {
                println!("Using PDFium from: {}", candidate.display());
                return Ok(Pdfium::new(bindings));
            }
            Err(error) => {
                return Err(anyhow::Error::new(error)).context(format!(
                    "Found PDFium at '{}' but failed to load it. This usually means required dependent DLLs are missing.",
                    candidate.display()
                ));
            }
        }
    }

    match Pdfium::bind_to_system_library() {
        Ok(bindings) => {
            println!("Using PDFium from system library path.");
            Ok(Pdfium::new(bindings))
        }
        Err(error) => {
            let searched_paths = candidates
                .iter()
                .map(|path| format!(" - {}", path.display()))
                .collect::<Vec<_>>()
                .join("\n");

            Err(anyhow::Error::new(error)).context(format!(
                "Failed to bind PDFium.\nPlace '{}' next to the executable, in the project root, or set PDFIUM_LIB_PATH / PDFIUM_LIB_DIR.\nSearched these local paths:\n{}",
                library_name.to_string_lossy(),
                searched_paths
            ))
        }
    }
}
