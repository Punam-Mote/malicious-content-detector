"""
model.py
========
Loads the trained model and vectorizer, and exposes analyse_post().
Called by app.py for every prediction request.
"""

import re
import json
import joblib
import numpy as np

# ── Load trained artefacts ────────────────────────────────────────
try:
    _model      = joblib.load('best_model.pkl')
    _vectorizer = joblib.load('vectorizer.pkl')
    with open('model_results.json') as f:
        _meta = json.load(f)
    MODEL_NAME    = _meta['best_model']
    MODEL_RESULTS = _meta['results']
    MODEL_LOADED  = True
except FileNotFoundError:
    MODEL_LOADED  = False
    MODEL_NAME    = 'Not trained yet'
    MODEL_RESULTS = {}


def _clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r'http\S+', ' url ', text)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def _rule_flags(text: str) -> list[dict]:
    """Lightweight rule-based signal extractor for explainability."""
    flags = []
    lower = text.lower()

    # Emotional manipulation
    urgency_words = ['urgent', 'act now', 'limited time', 'before it\'s deleted',
                     'share now', 'breaking', 'alert', 'warning', '!!!']
    hits = [w for w in urgency_words if w in lower]
    if hits:
        flags.append({'category': 'Emotional manipulation',
                      'detail': f'Urgency language detected: {", ".join(hits[:3])}'})

    # Excessive caps
    alpha = [c for c in text if c.isalpha()]
    if alpha and sum(c.isupper() for c in alpha) / len(alpha) > 0.4:
        flags.append({'category': 'Emotional manipulation',
                      'detail': 'Excessive use of capital letters'})

    # URLs / suspicious links
    urls = re.findall(r'http\S+', text)
    if urls:
        flags.append({'category': 'Source credibility',
                      'detail': f'Contains URL: {urls[0][:60]}'})

    # Phishing keywords
    phish_words = ['click here', 'verify your account', 'claim your prize',
                   'you have been selected', 'free gift', 'bitcoin', 'wire transfer',
                   'enter your password', 'confirm your details']
    hits2 = [w for w in phish_words if w in lower]
    if hits2:
        flags.append({'category': 'Harmful call to action',
                      'detail': f'Phishing phrase: "{hits2[0]}"'})

    # Misinformation patterns
    misinfo = ['doctors don\'t want you', 'they are hiding', 'big pharma',
               'mainstream media won\'t', 'leaked document', 'censored',
               'suppressed', 'what they don\'t tell you']
    hits3 = [w for w in misinfo if w in lower]
    if hits3:
        flags.append({'category': 'Deceptive framing',
                      'detail': f'Conspiracy/misinfo pattern: "{hits3[0]}"'})

    # Hate speech indicators
    hate = ['kill all', 'death to', 'they should die', 'go back to']
    hits4 = [w for w in hate if w in lower]
    if hits4:
        flags.append({'category': 'Hate speech',
                      'detail': f'Harmful language detected'})

    return flags


def analyse_post(text: str) -> dict:
    """
    Analyse a social media post.
    Returns: score, verdict, confidence, flags, model_name
    """
    if not MODEL_LOADED:
        return {
            'error': 'Model not loaded. Please run train_model.py first.',
            'score': 0, 'verdict': 'Unknown', 'confidence': 0,
            'flags': [], 'model_name': 'None'
        }

    cleaned = _clean(text)
    vec     = _vectorizer.transform([cleaned])

    # Prediction
    pred = _model.predict(vec)[0]

    # Confidence — use predict_proba if available, else decision_function
    try:
        proba      = _model.predict_proba(vec)[0]
        confidence = round(float(max(proba)) * 100, 1)
        mal_prob   = round(float(proba[1]) * 100, 1)
    except AttributeError:
        # LinearSVC uses decision_function
        score_val  = _model.decision_function(vec)[0]
        # Sigmoid approximation
        mal_prob   = round(float(1 / (1 + np.exp(-score_val))) * 100, 1)
        confidence = round(max(mal_prob, 100 - mal_prob), 1)

    # Risk score 0-100
    risk_score = int(mal_prob)

    # Verdict
    if risk_score >= 70:
        verdict = 'Likely malicious'
    elif risk_score >= 45:
        verdict = 'High concern'
    elif risk_score >= 25:
        verdict = 'Moderate concern'
    else:
        verdict = 'Low risk'

    # Explainability flags
    flags = _rule_flags(text)
    if pred == 1 and not flags:
        flags.append({'category': 'ML detection',
                      'detail': 'Model detected malicious patterns in text structure'})

    return {
        'score':       risk_score,
        'verdict':     verdict,
        'confidence':  confidence,
        'is_malicious': bool(pred == 1),
        'flags':       flags,
        'model_name':  MODEL_NAME,
    }


def get_model_metrics() -> dict:
    """Return all model comparison metrics for the dashboard."""
    return MODEL_RESULTS
