# Sorghum disease — phone model

`sorghum_student_fp32.onnx` classifies one sorghum photo as Anthracnose and Red Rot, Cereal Grain Molds, Healthy, Rust, Loose Smut.
Student `efficientnet_lite0` (3.4 M parameters).

## Preparing the photo (must match training)
1. Read the photo and apply its EXIF rotation.
2. Resize the **whole** photo to 224 x 224. Do not crop or pad.
3. float32 array [1, 3, 224, 224]: channels first, R, G, B, values = pixel / 255. No normalisation; the model does it.

## Output
`probabilities`: 5 numbers in the order ['Anthracnose_and_Red_Rot', 'Cereal_Grain_Molds', 'Healthy', 'Rust', 'Loose_Smut']. The answer is the largest; its value is the confidence.

## When to ask the server
If the largest probability is below **0.99**, send the photo to the server model (C6, with CLAHE and DeepLabV3 ROI).

## Test results (500 test images; one image = 0.2 points)
| Test | Phone model | Server model (C6) |
|---|---|---|
| clean | 99.40% | 99.40% |
| field | 87.80% | 90.40% |
