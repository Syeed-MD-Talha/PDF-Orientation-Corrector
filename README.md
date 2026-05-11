# PDF Orientation Corrector

Rust CLI tool for detecting page orientation from rendered PDF pages and saving corrected PNG outputs.

## What It Does

- Loads PDF files from a local input folder
- Renders each page with PDFium
- Runs batched ONNX inference on page images
- Predicts one of `0`, `90`, `180`, or `270` degree rotations
- Saves corrected page images to the output folder

## Current Behavior

- Input folder: `pdfs/`
- Output folder: `output/`
- Model path: `models/orientation_model_v2_0.9882.onnx`
- Batch size: `16`
- Image size for inference: `384 x 384`

## Project Structure

```text
src/
  main.rs
  app/
    config.rs
    mod.rs
    orientation.rs
    pdfium_loader.rs
    pipeline.rs
```

## Requirements

- Rust stable
- Windows x64 recommended
- Windows x64 environment for the bundled `pdfium.dll`

## Setup

### 1. Clone and enter the project

```powershell
git clone <your-repo-url>
cd test_project
```

### 2. Bundled runtime assets

This repository includes:

- `models/orientation_model_v2_0.9882.onnx`
- `pdfium.dll`

So a fresh clone already contains the model and the PDFium runtime needed by the app.

## Running

Put your PDF files in:

```text
pdfs/
```

Then run:

```powershell
cargo run --release
```

Corrected page images will be written to:

```text
output/<pdf-name>/page_001.png
```

## Notes

- The repo includes the ONNX model and `pdfium.dll` needed to run the app.
- The app uses worker threads and batched inference to improve throughput.
- PDF rendering is still driven through PDFium, while model inference runs in batches.

## Dependencies

- `pdfium-render` for PDF rendering
- `ort` for ONNX Runtime inference
- `image` for image processing
- `anyhow` for error handling
