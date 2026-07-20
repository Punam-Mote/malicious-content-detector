"""
model.py
========
Loads the trained model (sklearn OR keras, whichever won training) and
exposes: analyse_post(), analyse_batch(), get_model_metrics(),
get_roc_curves(), get_confusion_matrix(), and build_pdf_report().
"""

import re
import json
import joblib
import numpy as np
import os

# ── Load trained artefacts ────────────────────────────────────────
MODEL_LOADED  = False
MODEL_NAME    = 'Not trained yet'
MODEL_TYPE    = 'sklearn'
MODEL_RESULTS = {}
ROC_CURVES    = {}
CONF_MATRIX   = {}

try:
    with open('model_results.json') as f:
        _meta = json.load(f)
    MODEL_NAME    = _meta['best_model']
    MODEL_TYPE    = _meta.get('best_type', 'sklearn')
    MODEL_RESULTS = _meta['results']

    _vectorizer = joblib.load('vectorizer.pkl')

    if MODEL_TYPE == 'sklearn':
        _model = joblib.load('best_model.pkl')
    else:
        from tensorflow.keras.models import load_model
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        _model     = load_model('best_model.keras')
        _tokenizer = joblib.load('tokenizer.pkl')
        _LSTM_MAX_LEN = _meta['results']['LSTM']['best_params'].get('max_len', 50)

    MODEL_LOADED = True

    if os.path.exists('roc_curves.json'):
        with open('roc_curves.json') as f:
            ROC_CURVES = json.load(f)
    if os.path.exists('confusion_matrix.json'):
        with open('confusion_matrix.json') as f:
            CONF_MATRIX = json.load(f)

except FileNotFoundError:
    MODEL_LOADED = False


# ── Text cleaning (must match train_model.py exactly) ─────────────
def _clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r'http\S+', ' url ', text)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ── URL / link reputation heuristic checker ───────────────────────
SUSPICIOUS_TLDS  = ['.xyz', '.top', '.club', '.info', '.tk', '.click', '.loan', '.win']
URL_SHORTENERS   = ['bit.ly', 'tinyurl', 'goo.gl', 't.co', 'is.gd', 'ow.ly', 'buff.ly']

def check_url_reputation(text: str) -> list[dict]:
    """Lightweight heuristic check on any URLs found in the text."""
    flags = []
    urls = re.findall(r'http[s]?://[^\s]+', text)
    for url in urls[:3]:                      # cap at first 3 URLs
        lower = url.lower()
        reasons = []

        if re.search(r'http[s]?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', lower):
            reasons.append('uses a raw IP address instead of a domain name')
        if any(tld in lower for tld in SUSPICIOUS_TLDS):
            reasons.append('uses a domain extension commonly linked to spam/scam sites')
        if any(short in lower for short in URL_SHORTENERS):
            reasons.append('is a shortened link that hides the real destination')
        if lower.count('-') >= 4:
            reasons.append('contains an unusually high number of hyphens')
        if not lower.startswith('https'):
            reasons.append('does not use a secure (https) connection')

        if reasons:
            flags.append({
                'category': 'Source credibility',
                'detail': f'URL "{url[:50]}" {", ".join(reasons)}'
            })
        else:
            flags.append({
                'category': 'Source credibility',
                'detail': f'URL "{url[:50]}" found — no obvious red flags, but always verify manually'
            })
    return flags


# ── Rule-based explainability flags (non-URL signals) ──────────────
def _rule_flags(text: str) -> list[dict]:
    flags = []
    lower = text.lower()

    urgency_words = ['urgent', 'act now', 'limited time', "before it's deleted",
                     'share now', 'breaking', 'alert', 'warning', '!!!']
    hits = [w for w in urgency_words if w in lower]
    if hits:
        flags.append({'category': 'Emotional manipulation',
                      'detail': f'Urgency language detected: {", ".join(hits[:3])}'})

    alpha = [c for c in text if c.isalpha()]
    if alpha and sum(c.isupper() for c in alpha) / len(alpha) > 0.4:
        flags.append({'category': 'Emotional manipulation',
                      'detail': 'Excessive use of capital letters'})

    flags.extend(check_url_reputation(text))

    phish_words = ['click here', 'verify your account', 'claim your prize',
                   'you have been selected', 'free gift', 'bitcoin', 'wire transfer',
                   'enter your password', 'confirm your details']
    hits2 = [w for w in phish_words if w in lower]
    if hits2:
        flags.append({'category': 'Harmful call to action',
                      'detail': f'Phishing phrase: "{hits2[0]}"'})

    misinfo = ["doctors don't want you", 'they are hiding', 'big pharma',
               "mainstream media won't", 'leaked document', 'censored',
               'suppressed', "what they don't tell you"]
    hits3 = [w for w in misinfo if w in lower]
    if hits3:
        flags.append({'category': 'Deceptive framing',
                      'detail': f'Conspiracy/misinfo pattern: "{hits3[0]}"'})

    hate = ['kill all', 'death to', 'they should die', 'go back to']
    if any(w in lower for w in hate):
        flags.append({'category': 'Hate speech', 'detail': 'Harmful language detected'})

    bot_words = ['follow follow follow', 'rt rt rt', 'share share share', 'like and follow']
    if any(w in lower for w in bot_words):
        flags.append({'category': 'Coordinated behaviour',
                      'detail': 'Repetitive engagement-bait phrasing typical of bot accounts'})

    return flags


# ── Core prediction (handles both sklearn and keras models) ───────
def _predict_single(cleaned_text: str):
    """Returns (prediction:int, malicious_probability:float 0-1)."""
    if MODEL_TYPE == 'sklearn':
        vec = _vectorizer.transform([cleaned_text])
        pred = _model.predict(vec)[0]
        if hasattr(_model, 'predict_proba'):
            proba = _model.predict_proba(vec)[0]
            mal_prob = float(proba[1])
        else:
            score_val = _model.decision_function(vec)[0]
            mal_prob = float(1 / (1 + np.exp(-score_val)))
    else:
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        seq = _tokenizer.texts_to_sequences([cleaned_text])
        padded = pad_sequences(seq, maxlen=_LSTM_MAX_LEN, padding='post', truncating='post')
        mal_prob = float(_model.predict(padded, verbose=0)[0][0])
        pred = int(mal_prob >= 0.5)
    return pred, mal_prob


def analyse_post(text: str) -> dict:
    """Analyse a single social media post."""
    if not MODEL_LOADED:
        return {'error': 'Model not loaded. Please run train_model.py first.',
                'score': 0, 'verdict': 'Unknown', 'confidence': 0,
                'flags': [], 'model_name': 'None'}

    cleaned = _clean(text)
    pred, mal_prob = _predict_single(cleaned)

    risk_score = int(round(mal_prob * 100))
    confidence = round(max(mal_prob, 1 - mal_prob) * 100, 1)

    if risk_score >= 70:
        verdict = 'Likely malicious'
    elif risk_score >= 45:
        verdict = 'High concern'
    elif risk_score >= 25:
        verdict = 'Moderate concern'
    else:
        verdict = 'Low risk'

    flags = _rule_flags(text)
    if pred == 1 and not flags:
        flags.append({'category': 'ML detection',
                      'detail': 'Model detected malicious patterns in text structure'})

    return {
        'text': text[:300],
        'score': risk_score, 'verdict': verdict, 'confidence': confidence,
        'is_malicious': bool(pred == 1), 'flags': flags, 'model_name': MODEL_NAME,
    }


def analyse_batch(texts: list[str]) -> dict:
    """Analyse a list of posts and return individual + aggregate results."""
    individual = [analyse_post(t) for t in texts if t and t.strip()]

    if not individual:
        return {'error': 'No valid text rows found.', 'individual': [], 'summary': {}}

    verdict_counts = {'Low risk': 0, 'Moderate concern': 0, 'High concern': 0, 'Likely malicious': 0}
    for r in individual:
        if r.get('verdict') in verdict_counts:
            verdict_counts[r['verdict']] += 1

    scores = [r['score'] for r in individual if 'score' in r]
    summary = {
        'total_posts': len(individual),
        'malicious_count': sum(1 for r in individual if r.get('is_malicious')),
        'benign_count': sum(1 for r in individual if not r.get('is_malicious')),
        'average_score': round(sum(scores) / len(scores), 1) if scores else 0,
        'verdict_counts': verdict_counts,
    }
    return {'individual': individual, 'summary': summary}


def get_model_metrics() -> dict:
    return MODEL_RESULTS


def get_roc_curves() -> dict:
    return ROC_CURVES


def get_confusion_matrix() -> dict:
    return CONF_MATRIX


# ── PDF report generation ──────────────────────────────────────────
def build_pdf_report(result: dict, output_path: str = 'report.pdf') -> str:
    """Generate a one-page PDF summarising a single analysis result."""
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font('Helvetica', 'B', 16)
    pdf.cell(0, 12, 'Malicious Content Detection Report', new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font('Helvetica', '', 10)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 8, f'Model used: {result.get("model_name", "N/A")}', new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(4)

    pdf.set_text_color(0, 0, 0)
    pdf.set_font('Helvetica', 'B', 11)
    pdf.cell(0, 8, 'Analysed text:', new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font('Helvetica', '', 10)
    safe_text = (result.get('text', '') or '').encode('latin-1', 'replace').decode('latin-1')
    pdf.multi_cell(0, 6, safe_text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(4)

    pdf.set_font('Helvetica', 'B', 13)
    pdf.cell(0, 9, f'Verdict: {result.get("verdict", "N/A")}', new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font('Helvetica', '', 11)
    pdf.cell(0, 8, f'Risk score: {result.get("score", 0)}/100', new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(0, 8, f'Model confidence: {result.get("confidence", 0)}%', new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(4)

    pdf.set_font('Helvetica', 'B', 11)
    pdf.cell(0, 8, 'Detected signals:', new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font('Helvetica', '', 10)
    flags = result.get('flags', [])
    if flags:
        for f in flags:
            cat = (f.get('category', '') or '').encode('latin-1', 'replace').decode('latin-1')
            det = (f.get('detail', '') or '').encode('latin-1', 'replace').decode('latin-1')
            pdf.multi_cell(0, 6, f'- [{cat}] {det}', new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    else:
        pdf.multi_cell(0, 6, 'No specific threat signals detected.', new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.output(output_path)
    return output_path
