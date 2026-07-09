"""
train_model.py
==============
Run this ONCE to train all ML models on your datasets and save the best one.

Usage:
    python train_model.py

Outputs:
    best_model.pkl      — the best-performing trained model
    vectorizer.pkl      — the TF-IDF vectorizer
    model_results.json  — accuracy/precision/recall/F1 for all models
"""

import pandas as pd
import numpy as np
import re
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, classification_report,
                             confusion_matrix)
import joblib

# ── CONFIGURATION ─────────────────────────────────────────────────
# Update these paths to wherever you saved your CSV files
ACTIVITY_CSV  = "raw_user_activities.csv"
FAKE_NEWS_CSV = "fake_news_dataset.csv"

MALICIOUS_CONTENT_TYPES = {
    'crypto_scam', 'bot', 'porn_scam',
    'phishing', 'impersonation', 'hate_speech'
}

# ── 1. LOAD DATA ──────────────────────────────────────────────────
print("Loading datasets...")
df_activity = pd.read_csv(ACTIVITY_CSV)
df_news     = pd.read_csv(FAKE_NEWS_CSV)

# ── 2. LABEL: ACTIVITY DATASET ────────────────────────────────────
# A post is malicious if is_fake=True OR content_type is a known threat
df_activity['label'] = df_activity.apply(
    lambda r: 1 if (r['is_fake'] == True or
                    r['content_type'] in MALICIOUS_CONTENT_TYPES) else 0,
    axis=1
)
df_activity = df_activity[['content', 'label']].dropna()
df_activity.columns = ['text', 'label']
print(f"  Activity dataset: {df_activity.shape[0]:,} rows | "
      f"malicious={df_activity['label'].sum():,} | "
      f"benign={(df_activity['label']==0).sum():,}")

# ── 3. LABEL: FAKE NEWS DATASET ───────────────────────────────────
df_news['label'] = (df_news['label'] == 'fake').astype(int)
df_news['text']  = df_news['title'].fillna('') + ' ' + df_news['text'].fillna('')
df_news = df_news[['text', 'label']].dropna()
print(f"  Fake news dataset: {df_news.shape[0]:,} rows | "
      f"fake={df_news['label'].sum():,} | "
      f"real={(df_news['label']==0).sum():,}")

# ── 4. COMBINE ────────────────────────────────────────────────────
df = pd.concat([df_activity, df_news], ignore_index=True).sample(frac=1, random_state=42)
df['text'] = df['text'].astype(str).str.strip()
df = df[df['text'].str.len() > 5]
print(f"  Combined: {df.shape[0]:,} rows | "
      f"malicious={df['label'].sum():,} | benign={(df['label']==0).sum():,}")

# ── 5. TEXT CLEANING ──────────────────────────────────────────────
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', ' url ', text)        # replace URLs
    text = re.sub(r'[^a-z0-9\s]', ' ', text)        # remove special chars
    text = re.sub(r'\s+', ' ', text).strip()
    return text

print("\nCleaning text...")
df['text_clean'] = df['text'].apply(clean_text)

X = df['text_clean']
y = df['label']

# ── 6. TRAIN / TEST SPLIT ─────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")

# ── 7. FEATURE EXTRACTION (TF-IDF) ───────────────────────────────
print("\nFitting TF-IDF vectorizer...")
tfidf = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)

# ── 8. TRAIN ALL MODELS ───────────────────────────────────────────
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'Naive Bayes':         MultinomialNB(alpha=0.1),
    'Linear SVM':          LinearSVC(max_iter=2000, random_state=42),
}

print("\nTraining and evaluating models:")
print(f"{'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
print("-" * 70)

results  = {}
best_f1  = 0
best_name  = ''
best_model = None

for name, clf in models.items():
    clf.fit(X_train_tfidf, y_train)
    y_pred = clf.predict(X_test_tfidf)

    acc  = round(accuracy_score(y_test, y_pred) * 100, 2)
    prec = round(precision_score(y_test, y_pred, zero_division=0) * 100, 2)
    rec  = round(recall_score(y_test, y_pred, zero_division=0) * 100, 2)
    f1   = round(f1_score(y_test, y_pred, zero_division=0) * 100, 2)

    results[name] = {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1}
    print(f"{name:<25} {acc:>9}%  {prec:>9}%  {rec:>9}%  {f1:>9}%")

    if f1 > best_f1:
        best_f1   = f1
        best_name  = name
        best_model = clf

print(f"\n✓ Best model: {best_name} (F1 = {best_f1}%)")
print("\nDetailed report for best model:")
y_pred_best = best_model.predict(X_test_tfidf)
print(classification_report(y_test, y_pred_best, target_names=['Benign', 'Malicious']))

# ── 9. SAVE ───────────────────────────────────────────────────────
joblib.dump(best_model, 'best_model.pkl')
joblib.dump(tfidf,      'vectorizer.pkl')

with open('model_results.json', 'w') as f:
    json.dump({'best_model': best_name, 'results': results}, f, indent=2)

print("\n✓ Saved: best_model.pkl, vectorizer.pkl, model_results.json")
print("  Now run:  python app.py")
