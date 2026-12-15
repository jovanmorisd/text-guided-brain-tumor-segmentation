# Text-Guided Brain Tumor Segmentation

Can a radiology report help a segmentation model find a brain tumor? This project tests that. It segments tumors in FLAIR MRI slices (BraTS 2020) and conditions a U-Net on CLIP embeddings of each patient's radiology report. It then compares the result with the same U-Net without text.

- Code: [text_guided_brain_tumor_segmentation.ipynb](text_guided_brain_tumor_segmentation.ipynb)
- Report: [DL_Report.pdf](DL_Report.pdf)
- Slides: [DL_ppt.pdf](DL_ppt.pdf)

![Architecture](Images/architecture_diagram.png)

## Model

- **Image encoder:** ResNet34 U-Net with skip connections, input 224x224
- **Text encoder:** OpenCLIP ViT-B/32 (`laion2b_s34b_b79k`), frozen, followed by a small projection MLP
- **Fusion:** FiLM layers (`gamma(t) * F + beta(t)`) at the bottleneck and every decoder block, 5 injection points in all
- **Loss:** Dice (1.0) + BCE (0.5) + InfoNCE image-text contrastive loss (0.3)
- **Training:** AdamW (encoder lr 5e-5, decoder lr 5e-4), batch 16, 30 epochs, AMP, gradient clipping, dropout 0.15
- **Size:** 179M parameters in total; most of these are the frozen CLIP model

## Data

- **Images:** [FLAIR BraTS 2020](https://www.kaggle.com/datasets/hussainnasirkhan/flair-brats2020), 258 training and 86 validation volumes. The masks are reduced to tumor vs background.
- **Text:** TextBraTS radiology descriptions, one per patient, all 344 volumes matched

Neither dataset is in this repo.

## Results

Evaluated on 5,801 tumor-containing validation slices from 86 volumes:

| Model | Dice | IoU | Precision | Recall | HD95 |
|---|---|---|---|---|---|
| Baseline U-Net (image only) | **0.8218** | **0.7411** | 0.8538 | **0.8346** | 27.71 |
| Text-Guided U-Net | 0.8152 | 0.7324 | **0.8602** | 0.8258 | **26.51** |

Text guidance did not improve Dice; it came out 0.0066 lower. It gave slightly better precision and boundary distance (HD95). The likely reasons:

- CLIP was trained on natural images and captions, not on radiology language.
- One report describes the whole volume, but the model sees one 2-D slice at a time.
- The contrastive loss competes with the segmentation loss.

The next steps would be a medical text encoder (e.g. BioViL), slice-level text, and cross-attention instead of FiLM.

| Baseline predictions | Text-guided predictions |
|---|---|
| ![](Images/base_pred.png) | ![](Images/text_pred.png) |

The `Images/` folder also has the training curves, Grad-CAM maps, t-SNE of the embeddings, the Dice distribution and the failure cases.

## Running

The notebook was written for Kaggle with a GPU. Add both datasets as Kaggle inputs and update `IMAGE_BASE` and `TEXT_DIR` in the `Config` cell. The first cell installs `open_clip_torch`, `segmentation-models-pytorch`, `rouge-score` and `nltk`.

## Team

- Jovan Moris D
- Dharani Sivakumar
