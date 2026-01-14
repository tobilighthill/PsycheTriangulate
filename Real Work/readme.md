# 🧠 Nigeria Mental Health Research Project

##  Project Overview
An integrated research framework designed to map mental health trends in Nigeria by triangulating **Primary Survey Data** with **Organic Social Media Expression**. This project utilizes Natural Language Processing (NLP) and Machine Learning (ML) to identify the "Stigma Disconnect" between public awareness and private psychological distress.

##  Key Components
- **Data Triangulation**: Fusion of structured survey psychometrics (PHQ-4) with unstructured Reddit/Twitter data.
- **NLP Pipeline**: Automated cleaning, lemmatization, and sentiment polarity scoring.
- **Machine Learning**: Comparative evaluation of **Logic Regression**, **Random Forest**, and **XGBoost** for distress prediction.
- **Topical Modeling**: **Latent Dirichlet Allocation (LDA)** for unsupervised extraction of mental health themes.
- **Interactive Dashboard**: A Premium Streamlit application for research visualization and hypothesis testing.
- **Scientific Report**: A high-standard LaTeX-ready `main.tex` covering full methodology, results, and recommendations.

##  Project Structure
- `data/`: Raw research datasets.
- `scripts/`: Modular Python scripts for preprocessing, feature engineering, and modeling.
- `utils/`: Reusable cleaning and psychometric utilities.
- `results/`: Output visual graphics and model performance reports.
- `app.py`: The Streamlit dashboard source.
- `run_research.py`: The main orchestrator script to run the entire project.

##  Getting Started

### 1. Installation
Ensure you have Python 3.9+ installed, then run:
```bash
pip install -r requirements.txt
python -m textblob.download_corpora
```

### 2. Run the Full Research Pipeline
To execute the data ingestion, feature engineering, and modeling in one go:
```bash
python run_research.py
```

### 3. Launch the Dashboard
View the result in a browser-based interactive dashboard:
```bash
streamlit run app.py
```

##  Scientific Metrics & Results
- **Model Performance**: XGBoost achieved the highest AUC-ROC and F1-score for distress classification.
- **Top Predictors**: Employment status and the engineered "Mental Health Awareness Index (MHAI)".
- **Regional Hotspots**: Gombe, Kogi, and the FCT were identified as high-risk developmental zones.

##  Ethics & Anonymity
All social media data has been anonymized. The study prioritizes population-level patterns over individual diagnoses, ensuring strict adherence to digital research ethics.

---
© 2026 Nigeria Mental Health Research Initiative