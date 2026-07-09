"""
app.py
======
Flask web server for the Malicious Content Detection dashboard.

Usage:
    python app.py

Then open:  http://127.0.0.1:5000
"""

from flask import Flask, render_template, request, jsonify
from model import analyse_post, get_model_metrics, MODEL_NAME, MODEL_LOADED

app = Flask(__name__)


@app.route('/')
def home():
    metrics = get_model_metrics()
    return render_template('index.html',
                           model_name=MODEL_NAME,
                           model_loaded=MODEL_LOADED,
                           metrics=metrics)


@app.route('/analyse', methods=['POST'])
def analyse():
    data = request.get_json()
    text = (data or {}).get('text', '').strip()
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    result = analyse_post(text)
    return jsonify(result)


@app.route('/metrics')
def metrics():
    return jsonify(get_model_metrics())


if __name__ == '__main__':
    print("\n" + "="*50)
    print("  Malicious Content Detector — starting up")
    print(f"  Model loaded: {MODEL_LOADED}")
    print(f"  Active model: {MODEL_NAME}")
    print("  Open:  http://127.0.0.1:5000")
    print("="*50 + "\n")
    app.run(debug=True)
