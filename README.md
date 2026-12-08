# Multilingual-Text-Language-Detection-Using-AI-Models

An end-to-end Natural Language Processing (NLP) project that classifies text across **20 languages** using five machine learning and deep learning models, with **Support Vector Machine (SVM)** selected for deployment via an interactive **Streamlit** app.

## Overview
This project explores five classification models on 22,000 labeled text samples using character-level TF-IDF features (`ngram_range=(1, 3)`), compares their evaluation metrics and real-world batch testing results, and uses **SVM** as the default model for live predictions.

## Dataset & Preprocessing
- **Dataset:** `language detection.csv` (from Kaggle) — 22,000 sentences evenly distributed across 20 languages (`text`, `language`, `lang_id`), with no missing entries.
- **Preprocessing Pipeline:**
  - Converted text to lowercase and removed punctuation and extra whitespace.
  - Applied character-level TF-IDF vectorization (`n-grams` 1–3) and `LabelEncoder`.
  - Split the dataset into **80% train** and **20% test**.

## Models Implemented & Evaluation
All five models were evaluated on the same feature set using Accuracy, Precision, Recall, and F1-Score:

| Model | Test Accuracy | Weighted Precision | Weighted Recall | Weighted F1-Score | Batch Test Accuracy (21 Samples) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Neural Network (Keras Sequential)** | 98.64% | 98.70% | 98.64% | 98.65% | 95.24% |
| **Random Forest Classifier** | 98.36% | 98.57% | 98.36% | 98.42% | 90.48% |
| **Support Vector Machine (SVM)** | 98.30% | 98.46% | 98.30% | 98.34% | **100.00%** |
| **Logistic Regression** | 98.02% | 98.22% | 98.02% | 98.07% | **100.00%** |
| **Naive Bayes (MultinomialNB)** | 97.27% | 97.73% | 97.27% | 97.37% | **100.00%** |

- **Deployment Choice:** **SVM** was chosen for deployment because it achieved **100% accuracy** on real-world batch testing while remaining fast, lightweight, and consistent.

## Streamlit App Features
- Real-time text input for instant language prediction
- Dropdown switcher across all 5 models (`SVM` selected by default)
- Top-3 predicted languages view for the Neural Network model
- Batch file upload support and embedded EDA visualizations

## Repository Files
```text
├── Language Detection Ai.ipynb   # Notebook covering EDA, preprocessing, model training, and evaluation
├── streamlit.py                  # Streamlit web application for interactive predictions
└── README.md                     # Project documentation
