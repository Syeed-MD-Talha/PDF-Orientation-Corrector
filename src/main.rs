mod app;

use anyhow::Result;
use app::config::{INPUT_DIR, OUTPUT_DIR};
use app::pdfium_loader::initialize_pdfium;
use app::pipeline::{
    collect_pdf_files, default_worker_count, join_workers, process_pdf,
    spawn_workers,
};
use std::fs;
use std::path::PathBuf;

fn main() -> Result<()> {
    println!("Loading ONNX model...");

    let worker_count = default_worker_count();

    println!("Starting {} worker threads...", worker_count);

    println!("Initializing PDFium...");

    let pdfium = initialize_pdfium()?;

    let input_dir = PathBuf::from(INPUT_DIR);
    let output_dir = PathBuf::from(OUTPUT_DIR);

    fs::create_dir_all(&output_dir)?;

    let pdf_files = collect_pdf_files(&input_dir)?;

    if pdf_files.is_empty() {
        println!("No PDF files found.");
        return Ok(());
    }

    let (sender, workers) = spawn_workers(worker_count);

    for pdf_path in pdf_files {
        process_pdf(&pdfium, &pdf_path, &output_dir, &sender)?;
    }

    drop(sender);
    join_workers(workers)?;

    println!("Done.");

    Ok(())
}
