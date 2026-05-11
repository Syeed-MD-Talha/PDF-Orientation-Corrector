use crate::app::config::{IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE, LABELS};
use anyhow::{Context, Result};
use image::{DynamicImage, GenericImageView};
use ort::{inputs, session::Session, value::Tensor};

pub fn predict_orientation_batch(
    session: &mut Session,
    images: &[DynamicImage],
) -> Result<Vec<(i32, f32)>> {

    if images.is_empty() {
        return Ok(Vec::new());
    }

    let input_tensor = preprocess_batch(images)?;

    let outputs = session.run(inputs![input_tensor])?;

    let output = outputs
        .values()
        .next()
        .context("No model output")?;

    let (_shape, logits) = output.try_extract_tensor::<f32>()?;
    let classes_per_item = LABELS.len();

    if logits.len() % classes_per_item != 0 {
        anyhow::bail!(
            "Unexpected output size {} for {} classes",
            logits.len(),
            classes_per_item
        );
    }

    let mut predictions = Vec::with_capacity(images.len());

    for sample_logits in logits.chunks_exact(classes_per_item) {
        
        let probabilities = softmax(sample_logits);

        let (class_index, confidence) = probabilities
            .iter()
            .copied()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                a.partial_cmp(b)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .context("No probabilities")?;

        predictions.push((LABELS[class_index], confidence));
    }

    Ok(predictions)
}

pub fn rotate_image(image: DynamicImage, angle: i32) -> DynamicImage {
    match angle.rem_euclid(360) {
        0 => image,
        90 => image.rotate90(),
        180 => image.rotate180(),
        270 => image.rotate270(),
        _ => image,
    }
}

fn preprocess_batch(images: &[DynamicImage]) -> Result<Tensor<f32>> {
    let batch_size = images.len();
    let sample_size = 3 * INPUT_SIZE * INPUT_SIZE;
    let mut data = vec![0f32; batch_size * sample_size];

    for (batch_index, image) in images.iter().enumerate() {
        let resized = resize_shortest_side(image, INPUT_SIZE as u32);
        let cropped = center_crop(&resized, INPUT_SIZE as u32);
        let rgb = cropped.to_rgb8();
        let batch_offset = batch_index * sample_size;

        for y in 0..INPUT_SIZE {
            for x in 0..INPUT_SIZE {
                let pixel = rgb.get_pixel(x as u32, y as u32);

                for c in 0..3 {
                    let value = pixel[c] as f32 / 255.0;
                    let normalized =
                        (value - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
                    let channel_offset = c * INPUT_SIZE * INPUT_SIZE;
                    let index = batch_offset
                        + channel_offset
                        + y * INPUT_SIZE
                        + x;

                    data[index] = normalized;
                }
            }
        }
    }

    Ok(Tensor::from_array((
        [batch_size, 3, INPUT_SIZE, INPUT_SIZE],
        data,
    ))?)
}

fn resize_shortest_side(
    image: &DynamicImage,
    size: u32,
) -> DynamicImage {
    let (width, height) = image.dimensions();
    let scale = size as f32 / width.min(height) as f32;
    let new_width = (width as f32 * scale).round() as u32;
    let new_height = (height as f32 * scale).round() as u32;

    image.resize_exact(
        new_width,
        new_height,
        image::imageops::FilterType::Triangle,
    )
}

fn center_crop(
    image: &DynamicImage,
    size: u32,
) -> DynamicImage {
    let (width, height) = image.dimensions();
    let left = (width - size) / 2;
    let top = (height - size) / 2;

    image.crop_imm(left, top, size, size)
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);

    let exps: Vec<f32> = logits
        .iter()
        .map(|v| (v - max).exp())
        .collect();

    let sum: f32 = exps.iter().sum();

    exps.into_iter().map(|v| v / sum).collect()
}
