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
| `phone_model/pigeonpea/`, `phone_model/sorghum/` | The phone models (`*_student_fp32.onnx`, `*_student_int8.onnx`), how to prepare a photo, model info, the confidence threshold for sending a photo to the server, and the result tables. |
| `demo_app/` | Browser demo of the phone app: pick a crop, take or upload a leaf photo, and the model runs on the device (ONNX Runtime Web). Sample leaf photos included. |
| `docs/App_Workflow_Diagram.png` | Workflow: which model is used at which stage, phone vs server, and where data is kept. |

Both notebooks run on Kaggle (GPU T4 x2, Internet on): *Save Version → Save & Run All*.

## Workflow

![App workflow](docs/App_Workflow_Diagram.png)

## Running the demo app

Serve the repository folder and open the demo (the page needs a local web server, not a double-click):

```bash
python -m http.server 8000
# then open http://localhost:8000/demo_app/
```

On a phone, open the same address over the local network, or host the folder (for example with GitHub Pages).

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

Full tables for all students are in `phone_model/*/student_summary.csv`. The heavy server (C6) checkpoints are not stored here because of their size; the notebooks regenerate them.

The companion repository with the GAN work is `crop-disease-gan`.
