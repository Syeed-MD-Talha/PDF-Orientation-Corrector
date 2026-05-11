use crate::app::config::{INFERENCE_BATCH_SIZE, MODEL_PATH};
use crate::app::orientation::{predict_orientation_batch, rotate_image};
use anyhow::{Context, Result};
use image::DynamicImage;
use ort::session::Session;
use pdfium_render::prelude::*;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;

pub fn load_session() -> Result<Session> {
    Session::builder()?
        .commit_from_file(MODEL_PATH)
        .context("Failed to load ONNX model")
}

pub fn default_worker_count() -> usize {
    thread::available_parallelism()
        .map(|parallelism| parallelism.get().saturating_sub(1).max(1))
        .unwrap_or(1)
}

pub fn collect_pdf_files(input_dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();

    for entry in fs::read_dir(input_dir)? {
        let entry = entry?;
        let path = entry.path();

        if path.is_file() {
            if let Some(ext) = path.extension() {
                if ext.to_string_lossy().to_lowercase() == "pdf" {
                    files.push(path);
                }
            }
        }
    }

    Ok(files)
}

pub fn spawn_workers(
    worker_count: usize,
) -> (
    mpsc::Sender<PageJob>,
    Vec<thread::JoinHandle<Result<()>>>,
) {
    let (sender, receiver) = mpsc::channel::<PageJob>();
    let receiver = Arc::new(Mutex::new(receiver));
    let mut workers = Vec::with_capacity(worker_count);

    for worker_id in 0..worker_count {
        let receiver = Arc::clone(&receiver);

        workers.push(thread::spawn(move || -> Result<()> {
            let mut session = load_session()?;

            loop {
                let first_job = {
                    let receiver = receiver
                        .lock()
                        .map_err(|_| anyhow::anyhow!("Worker receiver lock poisoned"))?;

                    match receiver.recv() {
                        Ok(job) => job,
                        Err(_) => break,
                    }
                };

                let mut jobs = vec![first_job];

                loop {
                    if jobs.len() >= INFERENCE_BATCH_SIZE {
                        break;
                    }

                    let next_job = {
                        let receiver = receiver
                            .lock()
                            .map_err(|_| anyhow::anyhow!("Worker receiver lock poisoned"))?;

                        receiver.try_recv().ok()
                    };

                    match next_job {
                        Some(job) => jobs.push(job),
                        None => break,
                    }
                }

                process_page_batch(worker_id + 1, &mut session, jobs)?;
            }

            Ok(())
        }));
    }

    (sender, workers)
}

pub fn process_pdf(
    pdfium: &Pdfium,
    pdf_path: &Path,
    output_dir: &Path,
    sender: &mpsc::Sender<PageJob>,
) -> Result<()> {
    println!("\nProcessing PDF: {}", pdf_path.display());

    let document = pdfium
        .load_pdf_from_file(pdf_path, None)
        .context("Failed to load PDF")?;

    let pdf_name = pdf_path
        .file_stem()
        .unwrap()
        .to_string_lossy()
        .to_string();

    let pdf_output_dir = output_dir.join(&pdf_name);

    fs::create_dir_all(&pdf_output_dir)?;

    for (page_index, page) in document.pages().iter().enumerate() {
        println!("Page {}", page_index + 1);

        let rendered = page.render_with_config(
            &PdfRenderConfig::new()
                .set_target_width(2000)
                .render_form_data(true),
        )?;

        let bitmap = rendered.as_image();
        let dynamic = DynamicImage::ImageRgb8(bitmap.to_rgb8());

        let output_path = pdf_output_dir.join(format!(
            "page_{:03}.png",
            page_index + 1
        ));

        sender
            .send(PageJob {
                pdf_name: pdf_name.clone(),
                page_number: page_index + 1,
                image: dynamic,
                output_path,
            })
            .context("Failed to queue page for worker processing")?;
    }

    Ok(())
}

pub fn join_workers(
    workers: Vec<thread::JoinHandle<Result<()>>>,
) -> Result<()> {
    for worker in workers {
        worker
            .join()
            .map_err(|_| anyhow::anyhow!("A worker thread panicked"))??;
    }

    Ok(())
}

pub struct PageJob {
    pub pdf_name: String,
    pub page_number: usize,
    pub image: DynamicImage,
    pub output_path: PathBuf,
}

fn process_page_batch(
    worker_id: usize,
    session: &mut Session,
    jobs: Vec<PageJob>,
) -> Result<()> {
    let batch_size = jobs.len();

    println!(
        "Worker {} processing batch of {} page(s)",
        worker_id,
        batch_size
    );

    let images = jobs
        .iter()
        .map(|job| job.image.clone())
        .collect::<Vec<_>>();

    let predictions = predict_orientation_batch(session, &images)?;

    if predictions.len() != batch_size {
        anyhow::bail!(
            "Prediction count {} did not match batch size {}",
            predictions.len(),
            batch_size
        );
    }

    for (job, (angle, confidence)) in jobs.into_iter().zip(predictions) {
        println!(
            "Worker {} result for {} page {} | angle: {} | confidence: {:.3}",
            worker_id,
            job.pdf_name,
            job.page_number,
            angle,
            confidence
        );

        let corrected = rotate_image(job.image, angle);
        corrected.save(&job.output_path)?;

        println!(
            "Worker {} saved: {}",
            worker_id,
            job.output_path.display()
        );
    }

    Ok(())
}
