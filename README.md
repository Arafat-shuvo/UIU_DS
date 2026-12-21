# UIU Data Science

A project-driven Data Science curriculum: Python → NumPy → Statistics → pandas → EDA/Visualization → SQL → Machine Learning → Time Series → NLP → Deep Learning → Explainable AI → Deployment.

## Roadmap
1. Python programming, functions, OOP, files
2. NumPy: arrays, vectorization, broadcasting, linear algebra
3. Statistics: distributions, sampling, confidence intervals, hypothesis tests
4. pandas: cleaning, missing data, joins, groupby, reshaping
5. EDA and visualization: Matplotlib, Seaborn, analytical storytelling
6. SQL: SELECT, filtering, JOIN, GROUP BY, CTE, window functions
7. ML: regression, classification, clustering, pipelines
8. Model selection: cross-validation, metrics, hyperparameter tuning
9. Time series: temporal splits, lag features, forecasting
10. NLP: text preprocessing, TF-IDF, classification
11. Deep Learning: tensors, autograd, MLP, training loops
12. XAI: permutation importance, SHAP concepts, limitations
13. Deployment/MLOps: APIs, serialization, tests, tracking, monitoring

## Structure
- 01_python, 02_numpy, 03_statistics, 04_pandas, 05_visualization, 06_sql
- 07_machine_learning, 08_time_series, 09_nlp, 10_deep_learning, 11_explainable_ai
- `projects/` contains five end-to-end projects.
- `data/` contains dataset acquisition, organization, preparation, and governance instructions. See [data/README.md](data/README.md).

## Setup
Python 3.10–3.12 recommended.
~~~bash
git clone https://github.com/Arafat-shuvo/UIU_DS.git
cd UIU_DS
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
~~~
Run from repository root, e.g.:
~~~bash
python 07_machine_learning/02_classification_workflow.py
python projects/02_medical_diagnosis/train.py
~~~

## Project workflow
1. Define the problem, target, unit of analysis, and success metric.
2. Inspect schema, duplicates, missingness, class balance, and leakage.
3. Split before fitting preprocessing.
4. Put imputation, scaling, encoding, and estimator in a single pipeline.
5. Establish a baseline; use cross-validation and tune on training data only.
6. Evaluate once on an untouched test set with suitable metrics.
7. Inspect errors, subgroups, calibration, and limitations.
8. Save the fitted pipeline and document inference.

**Avoid data leakage:** preprocessing fitted on all data leaks test information. Use pipelines and cross-validation as recommended in the [scikit-learn guide](https://scikit-learn.org/stable/getting_started.html).

## Projects
| Project | Type | Methods |
|---|---|---|
| Student performance | Regression | EDA, mixed-type preprocessing, Ridge, Random Forest, MAE/RMSE/R² |
| Medical diagnosis | Classification | Stratified split, Logistic Regression, Random Forest, ROC-AUC, sensitivity/specificity |
| Customer segmentation | Clustering | Scaling, K-Means, inertia, silhouette, profiling |
| Sales forecasting | Time series | Chronological split, lag/rolling features, naive baseline |
| Customer churn | Classification | Mixed-type pipeline, class imbalance, PR-AUC, recall |

Most examples use deterministic synthetic data or built-in scikit-learn datasets. The medical dataset is for education only, not clinical diagnosis. Record data source/license, package versions, split strategy, and random seeds. Correlation and feature importance do not prove causality.

## References
[Python](https://docs.python.org/3/tutorial/) · [NumPy](https://numpy.org/doc/stable/user/) · [pandas](https://pandas.pydata.org/docs/user_guide/) · [Seaborn](https://seaborn.pydata.org/) · [Statsmodels](https://www.statsmodels.org/stable/) · [scikit-learn](https://scikit-learn.org/stable/getting_started.html) · [PyTorch](https://pytorch.org/tutorials/) · [SHAP](https://shap.readthedocs.io/)
