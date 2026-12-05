# Pigeon pea leaf disease — phone model

`pigeonpea_student_fp32.onnx` classifies one pigeon pea leaf photo as Healthy, Leaf Spot, Leaf Webber, Sterility Mosaic.
Student `efficientnet_lite0` (3.4 M parameters).

## Preparing the photo (must match training)
1. Read the photo and apply its EXIF rotation (phone cameras store portrait photos rotated).
2. Resize the **whole** photo to 224 x 224, bilinear. Stretch it; do not crop or pad.
3. Make a float32 array [1, 3, 224, 224]: channels first, in the order R, G, B, values = pixel / 255.
4. No mean/std normalisation; the model does it.

## Output
`probabilities`: 4 numbers in the order ['Healthy', 'Leaf_Spot', 'Leaf_webber', 'Sterilic_mosaic']. The answer is the largest; its value is the confidence.

## When to ask the server
If the largest probability is below **0.50**, send the photo to the server model (C6) and show its answer.
If there is no internet, show the phone's answer marked as uncertain and send it when the phone is online again.

## Running it
ONNX Runtime Mobile: Android (`com.microsoft.onnxruntime:onnxruntime-android`), iOS (`onnxruntime-objc`),
Flutter (`onnxruntime` package on pub.dev), React Native (`onnxruntime-react-native`).

## Test results (97 test images; one image is about 1 point)
| Test | Phone model | Server model (C6) |
|---|---|---|
| Clean | 93.81% | 91.75% |
| Field (original test) | 88.66% | 89.69% |
| Field (new test) | 89.69% | 91.75% |
