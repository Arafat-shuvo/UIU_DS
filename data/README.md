# Dataset & Data Directory Guide

This directory documents how datasets should be acquired, stored, validated, and prepared for the projects in this repository. **Dataset files are not committed to Git.** Keep only documentation, small metadata files, and (when appropriate) tiny synthetic examples in version control.

## 1. Directory layout

Create this layout locally when you start working with real datasets:

```text
data/
├── README.md
├── raw/                 # Original, immutable downloads
│   └── <dataset_name>/
├── interim/             # Temporary transformations / extracted files
├── processed/           # Cleaned, model-ready data
├── external/            # Third-party reference data
└── metadata/            # Dataset cards, source URLs, licenses, schemas
```

The `.gitignore` excludes files inside `data/raw/` and `data/processed/`. Do not remove those protections just to upload a large dataset. The directory structure can be created with:

~~~bash
mkdir -p data/{raw,interim,processed,external,metadata}
~~~

## 2. Dataset policy

- Download data from the original publisher or an authorized repository.
- Read the dataset license, terms of use, citation requirements, and redistribution restrictions before using it.
- Never commit private, personally identifiable, confidential, patient-level, or access-controlled data.
- Do not upload API keys, credentials, signed download URLs, or private access tokens.
- Preserve the original downloaded file in `raw/`; never overwrite it during cleaning.
- Store scripts/notebooks that transform data in the relevant project folder, not manually edited copies of the raw data.
- Record the exact source URL, access date, version, license, checksum, and citation in a dataset card.
- If a dataset cannot legally be redistributed, provide acquisition instructions and a source link instead of the data itself.

## 3. Dataset sources

Use the dataset publisher's own page where possible. These are discovery starting points, not blanket permission to download or redistribute every dataset:

| Source | Typical use | Link |
|---|---|---|
| UCI Machine Learning Repository | Tabular ML and benchmark datasets | https://archive.ics.uci.edu/ |
| OpenML | Reproducible ML datasets and tasks | https://www.openml.org/ |
| Kaggle Datasets | Community datasets; check each dataset's license | https://www.kaggle.com/datasets |
| World Bank Open Data | Development and economic indicators | https://data.worldbank.org/ |
| Google Dataset Search | Discover datasets from publishers | https://datasetsearch.research.google.com/ |
| PhysioNet | Biomedical signals and clinical research datasets; access may be credentialed | https://physionet.org/ |
| Hugging Face Datasets | NLP, audio, image, and tabular datasets | https://huggingface.co/datasets |
| scikit-learn datasets | Small built-in educational datasets | https://scikit-learn.org/stable/datasets.html |

For healthcare datasets, check ethics approval, data-use agreements, de-identification requirements, and institutional rules before access or publication.

## 4. Current project dataset requirements

The current starter projects intentionally generate synthetic data or load a built-in benchmark. They do not require manually downloading a CSV before running.

| Project | Current data source | External data needed? | Notes |
|---|---|---:|---|
| `01_student_performance_regression` | Synthetic student-like records generated in `train.py` | No | Replace with an authorized real dataset only after reviewing its license and schema. |
| `02_medical_diagnosis` | scikit-learn Wisconsin Diagnostic Breast Cancer dataset via `load_breast_cancer` | No manual download | Educational benchmark only; not a clinical diagnostic tool. |
| `03_customer_segmentation` | Synthetic customer records generated in `train.py` | No | Example writes `customer_segments.csv` and a plot to the current working directory. |
| `04_sales_forecasting` | Synthetic daily sales generated in `train.py` | No | Example writes forecast CSV and plot to the current working directory. |
| `05_customer_churn` | Synthetic customer records generated in `train.py` | No | Replace with a licensed churn dataset for a real-world extension. |

Synthetic data is useful for learning the workflow, but it does not establish real-world performance or business/clinical validity.

## 5. Download and storage workflow

1. Open the original dataset page and confirm the license and terms.
2. Download the original archive/file into `data/raw/<dataset_name>/`.
3. Keep the original filename and do not edit the raw file.
4. Extract archives into `data/interim/<dataset_name>/` if needed.
5. Write a reproducible preprocessing script that reads raw data and writes processed data.
6. Save processed outputs under `data/processed/<dataset_name>/`.
7. Record columns, target definition, units, missing-value conventions, split strategy, and random seed.
8. Verify row counts, duplicate IDs, missingness, label distribution, and possible target leakage before modeling.

Example for a CSV dataset:

~~~python
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
raw_path = ROOT / "data" / "raw" / "my_dataset" / "source.csv"
processed_dir = ROOT / "data" / "processed" / "my_dataset"
processed_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(raw_path)
print("Shape:", df.shape)
print("Missing values:", df.isna().sum().sort_values(ascending=False).head(20))
print("Duplicate rows:", df.duplicated().sum())

# Add project-specific, documented cleaning here.
df.to_csv(processed_dir / "dataset.csv", index=False)
~~~

Run scripts from the repository root so relative paths resolve consistently. For larger projects, prefer paths derived from `Path(__file__)` as above.

## 6. Dataset card template

Create `data/metadata/<dataset_name>.md` for every external dataset:

~~~markdown
# Dataset Card: <dataset_name>

- **Publisher / owner:**
- **Source URL:**
- **Downloaded on (YYYY-MM-DD):**
- **Dataset version / release:**
- **License and permitted use:**
- **Required citation:**
- **File names and formats:**
- **Number of rows / samples:**
- **Features and units:**
- **Target / label definition:**
- **Missing-value conventions:**
- **Known limitations / biases:**
- **Privacy / ethics / access restrictions:**
- **SHA-256 checksum:**
- **Preprocessing script:**
- **Train / validation / test split:**
- **Random seed:**
~~~

To calculate a SHA-256 checksum:

~~~bash
sha256sum data/raw/<dataset_name>/<filename>
~~~

## 7. Reproducibility and modeling safeguards

- Split by patient, customer, subject, or time whenever the data structure requires it; do not randomly split correlated records across sets.
- Fit imputers, scalers, encoders, feature selection, and resampling only on training folds through a pipeline.
- Keep validation data for model selection and the test set untouched until final evaluation.
- For imbalanced classification, report precision, recall, F1, ROC-AUC, and especially PR-AUC where appropriate; include class counts.
- For forecasting, use chronological splits and ensure every rolling/lag feature uses past observations only.
- For medical data, report patient-level separation, external validation where possible, subgroup performance, and limitations.
- Do not publish patient-level examples or outputs that could reveal an individual's identity.

## 8. Troubleshooting

**File not found:** confirm the file is under `data/raw/<dataset_name>/` and that the script is run from the repository root.

**CSV encoding issue:** inspect the publisher's encoding documentation; try an explicit encoding only after confirming the file format.

**Large files:** keep them out of Git. Use the publisher's download mechanism or an approved data-hosting service, and document the exact retrieval steps.

**Access denied:** follow the publisher's registration, credential, or data-use agreement process. Never commit credentials to this repository.

---

For project-specific feature definitions and evaluation, see the README inside each folder under `projects/`.
