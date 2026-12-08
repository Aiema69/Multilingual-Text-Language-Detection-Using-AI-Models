# ------------------------- 📦 Imports -------------------------
import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import joblib

# ------------------------- 🧹 Cleaning -------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return re.sub(r'\s+', ' ', text).strip()

# ------------------------- 📂 Load & Prepare Data -------------------------
@st.cache_data
def load_data():
    df = pd.read_csv('language detection.csv')
    df.dropna(inplace=True)
    df.columns = df.columns.str.lower()
    df['text'] = df['text'].apply(clean_text)
    le = LabelEncoder()
    df['lang_id'] = le.fit_transform(df['language'])
    return df, le

df, le = load_data()

# ------------------------- 🔠 TF-IDF & Split -------------------------
tfidf = TfidfVectorizer(analyzer='char', ngram_range=(1, 3), max_features=5000)
X = tfidf.fit_transform(df['text'])
y = df['lang_id']
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

# ------------------------- 🧠 Train Models -------------------------
@st.cache_resource
def train_models():
    models = {}

    nb = MultinomialNB()
    nb.fit(X_train, y_train)
    models["Naive Bayes (Default)"] = nb

    xgb = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
    xgb.fit(X_train, y_train)
    models["XGBoost"] = xgb

    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    models["Logistic Regression"] = lr

    svm = SVC(kernel='linear')
    svm.fit(X_train, y_train)
    models["SVM"] = svm

    rf = RandomForestClassifier(n_estimators=100)
    rf.fit(X_train, y_train)
    models["Random Forest"] = rf

    return models

models = train_models()

# ------------------------- 🌐 Streamlit UI -------------------------
st.set_page_config(page_title="🌐 Language Detector", layout="wide")
st.title("🌍 Language Detection App")
st.markdown("Detect the language of your text using different ML models!")

tab1, tab2, tab3 = st.tabs(["🔍 Predict", "📊 EDA", "📁 Batch Upload"])

# ------------------------- 🔍 Predict Tab -------------------------
with tab1:
    st.subheader("🔠 Enter a sentence to detect its language")
    text_input = st.text_area("Type your sentence here:")
    model_choice = st.selectbox("Choose a model", list(models.keys()), index=1)

    if st.button("Predict"):
        if text_input.strip() == "":
            st.warning("Please enter a sentence.")
        else:
            cleaned = clean_text(text_input)
            vec = tfidf.transform([cleaned])
            pred = models[model_choice].predict(vec)[0]
            lang = le.inverse_transform([pred])[0]
            st.success(f"🌐 Predicted Language: **{lang}**")

# ------------------------- 📁 Batch Upload -------------------------
with tab3:
    st.subheader("📤 Upload CSV for batch language prediction")
    uploaded_file = st.file_uploader("Upload CSV file with 'text' column", type=['csv'])

    if uploaded_file:
        data = pd.read_csv(uploaded_file)
        if 'text' not in data.columns:
            st.error("CSV must contain a 'text' column.")
        else:
            data['clean'] = data['text'].apply(clean_text)
            vecs = tfidf.transform(data['clean'])
            preds = models[model_choice].predict(vecs)
            data['Predicted Language'] = le.inverse_transform(preds)
            st.dataframe(data[['text', 'Predicted Language']])
            st.download_button("Download Predictions", data.to_csv(index=False), file_name="predictions.csv")

# ------------------------- 📊 EDA Tab -------------------------
with tab2:
    st.subheader("📊 Dataset Exploration")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 🌍 Language Distribution")
        lang_counts = df['language'].value_counts()
        fig1, ax1 = plt.subplots()
        ax1.pie(lang_counts, labels=lang_counts.index, autopct='%1.1f%%', startangle=140, wedgeprops={'edgecolor': 'black'})
        st.pyplot(fig1)

    with col2:
        st.markdown("#### 🔠 Sample Data")
        st.dataframe(df[['text', 'language']].sample(10))

    st.markdown("#### 📈 Model Accuracy Comparison")
    acc_data = {
        "Model": [],
        "Accuracy": []
    }
    for name, model in models.items():
        pred = model.predict(X_test)
        acc = accuracy_score(y_test, pred)
        acc_data["Model"].append(name)
        acc_data["Accuracy"].append(acc)

    acc_df = pd.DataFrame(acc_data)
    fig2, ax2 = plt.subplots()
    sns.barplot(data=acc_df, x="Model", y="Accuracy", ax=ax2, palette="pastel")
    ax2.set_ylim(0.9, 1)
    plt.xticks(rotation=15)
    st.pyplot(fig2)
