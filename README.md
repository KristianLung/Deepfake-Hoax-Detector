# Deepfake-Hoax-Detector

A machine learning system for detecting AI-generated (deepfake) faces.

## Contents

This repository contains:

- Machine learning model code
- Model storage logic
- Application (Streamlit UI) (NOT DONE)

## Not Included

This repository **does not** include:

- The dataset (`data/` folder)
- Trained H5 model files (`models/` folder)

## Setup

To create a working H5 model:

1. Create a `models/` folder and a `data/` folder in the same file path as the project.
2. Place the dataset in the `data/` folder (structured as `data/train/` and `data/test/`).
3. Run the training script:

```bash
python train.py
```

This will produce a trained model at `models/deepfake_xception.h5`.
---

Thanks son ✌️
