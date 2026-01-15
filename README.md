# RAVDESS Multimodal Emotion Recognition (Audio + Video, PyTorch)

A PyTorch project for multimodal emotion recognition on the RAVDESS dataset, comparing **audio-only**, **video-only**, and **audio-visual fusion** baselines across multiple iterations (v1/v2/v3).

## Highlights
- **Audio features**: (e.g., MFCC / OpenSMILE / log-mel) + classifier
- **Video features**: (e.g., frame-level CNN embeddings) + classifier
- **Fusion**: early/late fusion using concatenated features
- **Reproducible pipeline**: data prep → feature extraction → training → evaluation
- Metrics: Accuracy, Macro-F1, Confusion Matrix

## Results (example)
| Setting | Accuracy | Macro-F1 |
|---|---:|---:|
| Audio-only (v1) | xx.x% | x.xx |
| Video-only (v1) | xx.x% | x.xx |
| Fusion (v3) | **xx.x%** | **x.xx** |

> See `figures/` for confusion matrices and training curves.

## Project Structure
- `src/`
  - `prepare_data.py`: split / labels / metadata preparation
  - `extract_features.py`: audio + video feature extraction
  - `train_baseline.py`, `train_baseline_v2.py`, `train_baseline_v3.py`: training & evaluation scripts
- `features/`: generated feature files (not included in repo)
- `figures/`: plots and confusion matrices
- `results/`: exported metrics

## Setup
```bash
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
pip install -r requirements.txt
