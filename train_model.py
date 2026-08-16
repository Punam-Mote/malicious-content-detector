"""
train_model.py
==============
Trains and compares 4 classical ML models + 1 deep learning (LSTM) model.
Includes: hyperparameter tuning, 5-fold cross-validation, class imbalance
handling, ROC-AUC, and a confusion matrix. Saves the best-performing model
(by F1-score) for use by the Flask app.

Usage:
    python train_model.py

Typical runtime: 5-10 minutes on a normal laptop (longer on older hardware).
This is a ONE-TIME step.

Outputs:
    best_model.pkl  OR  best_model.keras   -- whichever model wins
    vectorizer.pkl       -- TF-IDF vectorizer (used by classic models)
    tokenizer.pkl        -- Keras tokenizer (used by LSTM only)
    model_results.json   -- full metrics for all 5 models
    roc_curves.json       -- ROC curve points for charting
    confusion_matrix.json -- confusion matrix of the best model
"""

import re
import os
import json
import time
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, confusion_matrix)
from sklearn.utils.class_weight import compute_sample_weight
import joblib

# ── CONFIGURATION ─────────────────────────────────────────────────
ACTIVITY_CSV  = "raw_user_activities.csv"
FAKE_NEWS_CSV = "fake_news_dataset.csv"

MALICIOUS_CONTENT_TYPES = {
    'crypto_scam', 'bot', 'porn_scam',
    'phishing', 'impersonation', 'hate_speech'
}

RF_TUNE_SAMPLE_SIZE = 25000   # subsample size used only for RF hyperparameter search
LSTM_MAX_WORDS = 10000
LSTM_MAX_LEN   = 50
LSTM_EPOCHS    = 5
LSTM_BATCH     = 512

t_start = time.time()
print("="*65)
print("  TRAINING PIPELINE - Malicious Content Detection Framework")
print("="*65)

# ── 1. LOAD DATA ──────────────────────────────────────────────────
print("\n[1/8] Loading datasets...")
df_activity = pd.read_csv(ACTIVITY_CSV)
df_news     = pd.read_csv(FAKE_NEWS_CSV)

df_activity['label'] = df_activity.apply(
    lambda r: 1 if (r['is_fake'] == True or
                    r['content_type'] in MALICIOUS_CONTENT_TYPES) else 0,
    axis=1
)
df_activity = df_activity[['content', 'label']].dropna()
df_activity.columns = ['text', 'label']

df_news['label'] = (df_news['label'] == 'fake').astype(int)
df_news['text']  = df_news['title'].fillna('') + ' ' + df_news['text'].fillna('')
df_news = df_news[['text', 'label']].dropna() 

df = pd.concat([df_activity, df_news], ignore_index=True).sample(frac=1, random_state=42)
df['text'] = df['text'].astype(str).str.strip()
df = df[df['text'].str.len() > 5]
print(f"  Combined dataset: {df.shape[0]:,} rows "
      f"(malicious={df['label'].sum():,}, benign={(df['label']==0).sum():,})")
print(f"  Class imbalance ratio: {(df['label']==0).sum() / df['label'].sum():.2f} : 1 (benign:malicious)")

# ── 2. TEXT CLEANING ──────────────────────────────────────────────
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', ' url ', text)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

print("\n[2/8] Cleaning text...")
df['text_clean'] = df['text'].apply(clean_text)
X = df['text_clean']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")

# ── 3. CLASS IMBALANCE HANDLING ───────────────────────────────────
# Method: class weighting (not SMOTE) -- avoids generating synthetic text,
# which can introduce semantically meaningless samples for NLP data.
print("\n[3/8] Computing class weights for imbalance handling...")
sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)
print("  Using class_weight='balanced' across all applicable models")

# ── 4. FEATURE EXTRACTION (TF-IDF) FOR CLASSIC MODELS ─────────────
print("\n[4/8] Fitting TF-IDF vectorizer...")
tfidf = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)
print(f"  Done at {round(time.time()-t_start,1)}s elapsed")

# ── 5. HYPERPARAMETER TUNING + TRAINING (CLASSIC MODELS) ──────────
# NOTE on Random Forest: hyperparameter search is performed on a stratified
# 25,000-row subsample to keep runtime manageable on a typical laptop CPU.
# The selected configuration is then retrained on the FULL training set.
# This is a standard, well-documented practice for computationally expensive
# models on large datasets.
print("\n[5/8] Hyperparameter tuning + training classic ML models...\n")

results       = {}
roc_curves    = {}
fitted_models = {}
best_f1, best_name, best_model_obj, best_type = 0, '', None, 'sklearn'


def evaluate_and_store(name, clf, cv_mean=None, cv_std=None, best_params=None):
    global best_f1, best_name, best_model_obj, best_type
    y_pred = clf.predict(X_test_tfidf)
    scores = clf.predict_proba(X_test_tfidf)[:, 1] if hasattr(clf, 'predict_proba') \
             else clf.decision_function(X_test_tfidf)

    auc = round(float(roc_auc_score(y_test, scores)) * 100, 2)
    fpr, tpr, _ = roc_curve(y_test, scores)
    idx = np.linspace(0, len(fpr) - 1, min(60, len(fpr))).astype(int)
    roc_curves[name] = {'fpr': fpr[idx].round(4).tolist(), 'tpr': tpr[idx].round(4).tolist()}

    acc  = round(accuracy_score(y_test, y_pred) * 100, 2)
    prec = round(precision_score(y_test, y_pred, zero_division=0) * 100, 2)
    rec  = round(recall_score(y_test, y_pred, zero_division=0) * 100, 2)
    f1   = round(f1_score(y_test, y_pred, zero_division=0) * 100, 2)

    results[name] = {
        'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'roc_auc': auc,
        'cv_f1_mean': cv_mean, 'cv_f1_std': cv_std,
        'best_params': best_params or {}, 'type': 'sklearn'
    }
    print(f"  {name:<22} acc={acc}% prec={prec}% rec={rec}% f1={f1}% roc_auc={auc}%  "
          f"(t={round(time.time()-t_start,1)}s)")

    if f1 > best_f1:
        best_f1, best_name, best_model_obj, best_type = f1, name, clf, 'sklearn'


# --- Logistic Regression ---
print("  Tuning Logistic Regression...")
lr_search = GridSearchCV(
    LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
    {'C': [0.1, 1, 10]}, scoring='f1', cv=3, n_jobs=-1
)
lr_search.fit(X_train_tfidf, y_train)
cv = cross_val_score(lr_search.best_estimator_, X_train_tfidf, y_train, cv=5, scoring='f1', n_jobs=-1)
evaluate_and_store('Logistic Regression', lr_search.best_estimator_,
                   round(float(cv.mean())*100,2), round(float(cv.std())*100,2), lr_search.best_params_)

# --- Naive Bayes ---
print("  Tuning Naive Bayes...")
nb_search = GridSearchCV(MultinomialNB(), {'alpha': [0.01, 0.1, 0.5, 1.0]}, scoring='f1', cv=3, n_jobs=-1)
nb_search.fit(X_train_tfidf, y_train, sample_weight=sample_weights)
cv = cross_val_score(nb_search.best_estimator_, X_train_tfidf, y_train, cv=5, scoring='f1',
                     n_jobs=-1, params={'sample_weight': sample_weights})
evaluate_and_store('Naive Bayes', nb_search.best_estimator_,
                   round(float(cv.mean())*100,2), round(float(cv.std())*100,2), nb_search.best_params_)

# --- Linear SVM (via SGDClassifier with hinge loss -- scales far better
#     than LinearSVC on large sparse text data while optimising the same
#     objective) ---
print("  Tuning Linear SVM...")
svm_search = GridSearchCV(
    SGDClassifier(loss='hinge', class_weight='balanced', max_iter=1000, random_state=42),
    {'alpha': [0.0001, 0.001, 0.01]}, scoring='f1', cv=3, n_jobs=-1
)
svm_search.fit(X_train_tfidf, y_train)
cv = cross_val_score(svm_search.best_estimator_, X_train_tfidf, y_train, cv=5, scoring='f1', n_jobs=-1)
evaluate_and_store('Linear SVM', svm_search.best_estimator_,
                   round(float(cv.mean())*100,2), round(float(cv.std())*100,2), svm_search.best_params_)

# --- Random Forest (tuned on subsample, retrained on full data) ---
print("  Tuning Random Forest (on a 25,000-row subsample)...")
idx_sub, _, y_sub, _ = train_test_split(
    np.arange(X_train_tfidf.shape[0]), y_train,
    train_size=min(RF_TUNE_SAMPLE_SIZE, X_train_tfidf.shape[0]),
    random_state=42, stratify=y_train
)
X_sub = X_train_tfidf[idx_sub]

rf_search = GridSearchCV(
    RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1),
    {'n_estimators': [50, 100], 'max_depth': [None, 20]}, scoring='f1', cv=3, n_jobs=-1
)
rf_search.fit(X_sub, y_sub)
cv = cross_val_score(rf_search.best_estimator_, X_sub, y_sub, cv=5, scoring='f1', n_jobs=-1)
print(f"    Best params: {rf_search.best_params_} (found on subsample)")

print("  Retraining Random Forest on the FULL training set...")
rf_final = RandomForestClassifier(**rf_search.best_params_, class_weight='balanced',
                                  random_state=42, n_jobs=-1)
rf_final.fit(X_train_tfidf, y_train)
evaluate_and_store('Random Forest', rf_final,
                   round(float(cv.mean())*100,2), round(float(cv.std())*100,2), rf_search.best_params_)

# ── 6. DEEP LEARNING MODEL (LSTM) ─────────────────────────────────
print("\n[6/8] Training LSTM deep learning model...")
print("  (this directly tests H2 -- does DL outperform classic ML?)\n")

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

tokenizer = Tokenizer(num_words=LSTM_MAX_WORDS, oov_token='<OOV>')
tokenizer.fit_on_texts(X_train)

X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train), maxlen=LSTM_MAX_LEN, padding='post', truncating='post')
X_test_seq  = pad_sequences(tokenizer.texts_to_sequences(X_test),  maxlen=LSTM_MAX_LEN, padding='post', truncating='post')

lstm_model = Sequential([
    Embedding(input_dim=LSTM_MAX_WORDS, output_dim=32, input_length=LSTM_MAX_LEN),
    LSTM(32),
    Dense(16, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])
lstm_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

class_weight_dict = {0: 1.0, 1: float((y_train == 0).sum() / y_train.sum())}
early_stop = EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)

lstm_model.fit(
    X_train_seq, y_train,
    validation_split=0.1,
    epochs=LSTM_EPOCHS, batch_size=LSTM_BATCH,
    class_weight=class_weight_dict,
    callbacks=[early_stop],
    verbose=2
)

lstm_probs = lstm_model.predict(X_test_seq, batch_size=512, verbose=0).flatten()
lstm_pred  = (lstm_probs >= 0.5).astype(int)

acc  = round(accuracy_score(y_test, lstm_pred) * 100, 2)
prec = round(precision_score(y_test, lstm_pred, zero_division=0) * 100, 2)
rec  = round(recall_score(y_test, lstm_pred, zero_division=0) * 100, 2)
f1   = round(f1_score(y_test, lstm_pred, zero_division=0) * 100, 2)
auc  = round(float(roc_auc_score(y_test, lstm_probs)) * 100, 2)
fpr, tpr, _ = roc_curve(y_test, lstm_probs)
idx = np.linspace(0, len(fpr) - 1, min(60, len(fpr))).astype(int)
roc_curves['LSTM'] = {'fpr': fpr[idx].round(4).tolist(), 'tpr': tpr[idx].round(4).tolist()}

results['LSTM'] = {
    'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1,
    'roc_auc': auc, 'cv_f1_mean': None, 'cv_f1_std': None,
    'best_params': {'embedding_dim': 32, 'lstm_units': 32, 'epochs': LSTM_EPOCHS, 'max_len': LSTM_MAX_LEN},
    'type': 'keras'
}
print(f"\n  LSTM -> acc={acc}% prec={prec}% rec={rec}% f1={f1}% roc_auc={auc}%  "
      f"(t={round(time.time()-t_start,1)}s)")

if f1 > best_f1:
    best_f1, best_name, best_model_obj, best_type = f1, 'LSTM', lstm_model, 'keras'

# ── 7. FINAL RESULTS + CONFUSION MATRIX OF BEST MODEL ─────────────
print("\n[7/8] Determining overall best model...")
print(f"\n  {'Model':<22}{'Acc':>8}{'Prec':>8}{'Rec':>8}{'F1':>8}{'ROC-AUC':>10}")
print("  " + "-"*64)
for name, r in results.items():
    marker = " <- BEST" if name == best_name else ""
    print(f"  {name:<22}{r['accuracy']:>7}%{r['precision']:>7}%{r['recall']:>7}%{r['f1']:>7}%{r['roc_auc']:>9}%{marker}")

print(f"\n  Overall winner: {best_name} (F1 = {best_f1}%, type = {best_type})")

y_pred_best = best_model_obj.predict(X_test_tfidf) if best_type == 'sklearn' else lstm_pred
cm = confusion_matrix(y_test, y_pred_best)
tn, fp, fn, tp = cm.ravel()
cm_data = {
    'true_negative': int(tn), 'false_positive': int(fp),
    'false_negative': int(fn), 'true_positive': int(tp),
    'model_name': best_name
}
print(f"\n  Confusion matrix ({best_name}): TN={tn} FP={fp} FN={fn} TP={tp}")

# ── 8. SAVE ALL ARTEFACTS ─────────────────────────────────────────
print("\n[8/8] Saving model artefacts...")

joblib.dump(tfidf, 'vectorizer.pkl')
joblib.dump(tokenizer, 'tokenizer.pkl')

if best_type == 'sklearn':
    joblib.dump(best_model_obj, 'best_model.pkl')
    if os.path.exists('best_model.keras'):
        os.remove('best_model.keras')
else:
    best_model_obj.save('best_model.keras')
    if os.path.exists('best_model.pkl'):
        os.remove('best_model.pkl')

with open('model_results.json', 'w') as f:
    json.dump({'best_model': best_name, 'best_type': best_type, 'results': results}, f, indent=2)

with open('roc_curves.json', 'w') as f:
    json.dump(roc_curves, f)

with open('confusion_matrix.json', 'w') as f:
    json.dump(cm_data, f)

print("\n  Saved: vectorizer.pkl, tokenizer.pkl,")
print(f"         best_model.{'pkl' if best_type=='sklearn' else 'keras'},")
print("         model_results.json, roc_curves.json, confusion_matrix.json")
print("\n" + "="*65)
print(f"  DONE in {round(time.time()-t_start,1)}s. Best model: {best_name}")
print("  Now run:  python app.py")
print("="*65)
