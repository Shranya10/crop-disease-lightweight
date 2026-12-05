# Lightweight phone models for Pigeon Pea and Sorghum disease detection

ECE F366 Laboratory Project, BITS Pilani Hyderabad.
Shranya Sachdeva (2023AAPS0186H), with Manas Gupta (2023A3PS0380H) and Sanskar Satish Paradeshi.
Faculty: Dr. Ponnalagu R N. Supervisor: Ms. Rajani Bhandari.

A small model that runs offline on a phone is distilled from the heavy C6 server model (teacher). When the phone model is not confident, the photo goes to the server model.

## Contents
| Path | What it is |
|---|---|
| `notebooks/pigeon_pea_lightweight.ipynb` | Pigeon pea: teacher C6 (EfficientNet-B0 + ViT-Tiny, RGB + HSV, CLAHE + GrabCut) → student models, knowledge distillation, ONNX + INT8 export, fallback threshold. |
| `notebooks/sorghum_lightweight.ipynb` | Sorghum: teacher C6 (full DeepLine pipeline: CLAHE, DeepLabV3 ROI, RGB + HSV + LAB) → student models, same procedure. |
| `phone_model/pigeonpea/`, `phone_model/sorghum/` | How to prepare a photo for the phone model, model info, the confidence threshold for sending a photo to the server, and the result tables. |

Both notebooks run on Kaggle (GPU T4 x2, Internet on): *Save Version → Save & Run All*.

## Method
- Students compared: MobileNetV3-Large, EfficientNet-Lite0, MobileNetV4-Conv-Small, each trained with plain cross-entropy (CE) and with knowledge distillation (KD, T = 4, α = 0.7).
- Teacher and student see the same augmented image (paired augmentation). The student takes a plain RGB photo resized to 224×224 (no CLAHE, segmentation or colour-space channels needed on the phone).
- Selected model: EfficientNet-Lite0 (3.4 M parameters), exported to ONNX (FP32 and INT8) for ONNX Runtime Mobile.
- Cloud fallback: if the top probability is below the threshold (pigeon pea 0.50, sorghum 0.99), the photo is sent to the server C6 model.

## Results (accuracy %)
**Pigeon pea** (97 test images)

| Model | Params (M) | Clean | Field (original) | Field (new) |
|---|---|---|---|---|
| C6 teacher (server) | 10.29 | 91.75 | 89.69 | 91.75 |
| EfficientNet-Lite0 CE (phone, selected) | 3.38 | 93.81 | 88.66 | 89.69 |
| EfficientNet-Lite0 KD | 3.38 | 92.78 | 91.75 | 92.78 |

**Sorghum** (500 test images)

| Model | Params (M) | Clean | Field |
|---|---|---|---|
| C6 (full) teacher (server) | 9.12 | 99.4 | 90.4 |
| EfficientNet-Lite0 CE (phone, selected) | 3.38 | 99.4 | 87.8 |
| EfficientNet-Lite0 KD | 3.38 | 100.0 | 90.4 |

Full tables for all students are in `phone_model/*/student_summary.csv`. Trained weights (`.pth`, `.onnx`) are not stored in this repository because of their size; the notebooks regenerate them.

The companion repository with the GAN work is `crop-disease-gan`.
