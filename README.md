# Medical Image Segmentation Experiment System

This repository contains a local experiment management system and related
medical image segmentation experiment code.

## Repository Layout

```text
medseg-system/
  Local medical image segmentation experiment management and evaluation system.
  It provides data manifest generation, validation, metric evaluation,
  experiment logging, model ranking, report export, a local dashboard, and
  training-task management.

transunet-experiment/
  Rebuilt experiment workspace for ViT/TransUNet-style medical image
  segmentation experiments, including configs, scripts, network wrappers,
  dataset reconstruction notes, tests, and third-party boundary notes.

third-party/TransUNet-official-reference/
  Reference copy used for comparison and restoration notes. It is not claimed
  as original project code.
```

## Quick Start

Run the local management system:

```powershell
cd medseg-system
python -m unittest discover -s tests
python -m vit_medseg_lab.cli demo --output-dir work
python -m vit_medseg_lab.cli serve --directory work --port 8765
```

Then open:

```text
http://127.0.0.1:8765/dashboard.html
```

Run the experiment workspace checks:

```powershell
cd transunet-experiment
python -m unittest discover -s tests
```

## Notes

- Large datasets, model weights, virtual environments, logs, and generated
  training outputs are intentionally excluded from Git.
- Public datasets, pretrained weights, deep learning frameworks, and external
  model algorithms remain subject to their own licenses and terms.
- The project code here focuses on experiment organization, data preparation,
  model training orchestration, metric evaluation, comparison, and reporting.
