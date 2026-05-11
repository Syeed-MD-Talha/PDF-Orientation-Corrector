pub const INPUT_DIR: &str = "pdfs";
pub const OUTPUT_DIR: &str = "output";
pub const MODEL_PATH: &str = "models/orientation_model_v2_0.9882.onnx";
pub const INFERENCE_BATCH_SIZE: usize = 16;

pub const INPUT_SIZE: usize = 384;

pub const LABELS: [i32; 4] = [0, 180, 270, 90];

pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
