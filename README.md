# 🍊 Orange Defect Detection — GreenPod Labs

**Data Science Project Submission**  
Vusa Jyothi Sai Manikumar | B.E. CSE (AI & Robotics), SIST Chennai

---

## Problem Statement

Build a computer vision pipeline to detect and classify orange defect types using at least two different approaches.

**Classes:** `fresh` · `blackspot` · `canker` · `grenning`

---

## Approaches

| Approach | Method | F1-Score |
|---|---|---|
| Classical | HSV Colour Histogram + LBP Texture → SVM (RBF) | **98.0%** |
| Deep Learning | MobileNetV2 Transfer Learning | 93.9% |

---

## Dataset Structure

```
Orange Dataset/
├── train/
│   ├── fresh/        (281 images)
│   ├── blackspot/    (184 images)
│   ├── canker/       (179 images)
│   └── grenning/     (347 images)
└── test/
    ├── fresh/        (33 images)
    ├── blackspot/    (22 images)
    ├── canker/       (22 images)
    └── grenning/     (22 images)
```

Total: 991 train / 99 test | Imbalance ratio: 1.94x (balanced)

---

## Results

### Model Comparison
| Metric | Classical SVM | MobileNetV2 |
|---|---|---|
| Accuracy | 98.0% | 93.9% |
| Precision | 98.0% | 94.5% |
| Recall | 98.0% | 93.9% |
| F1-Score | 98.0% | 93.9% |

### Spoilage Percentage
| Defect | Spoilage % |
|---|---|
| blackspot | 92.5% |
| canker | 47.8% |
| grenning | 2.8% |

---

## Setup & Usage

```bash
# 1. Clone the repo
git clone https://github.com/mani-52/greenpod-assignment.git
cd greenpod-assignment

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the pipeline
python orange_defect_pipeline.py "path/to/Orange Dataset"
```

---

## Output Files

| File | Description |
|---|---|
| `eda_class_distribution.png` | Train vs test class counts |
| `confusion_Classical_SVM.png` | SVM confusion matrix |
| `confusion_MobileNetV2.png` | MobileNetV2 confusion matrix |
| `training_history.png` | Training accuracy & loss curves |
| `model_comparison.png` | Side-by-side metric comparison |
| `spoilage_blackspot/canker/grenning.png` | Spoilage overlay per defect |
| `spoilage_summary.png` | Spoilage % bar chart |
| `example_run.png` | Single image inference demo |

---

## Requirements

```
numpy
opencv-python
scikit-learn
scikit-image
tensorflow
matplotlib
seaborn
joblib
```

---

## Contact

**Vusa Jyothi Sai Manikumar**  
manikumar98780@gmail.com | [LinkedIn](https://www.linkedin.com/in/manikumar-vusa)
