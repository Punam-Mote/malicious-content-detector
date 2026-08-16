"""
app.py
======
Flask web server for the Malicious Content Detection dashboard.

Usage:
    python app.py

Then open:  http://127.0.0.1:5000
"""

from flask import Flask, render_template, request, jsonify, send_file
from model import analyse_post, get_model_metrics, build_pdf_report, MODEL_NAME, MODEL_LOADED
import io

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


@app.route('/report', methods=['POST'])
def report():
    data = request.get_json()
    text = (data or {}).get('text', '').strip()
    if not text:
        return jsonify({'error': 'No text provided'}), 400

    # Re-run the analysis server-side rather than trusting client-sent
    # scores, so the PDF always reflects the current model's own output.
    result = analyse_post(text)
    if result.get('error'):
        return jsonify(result), 400

    buf = io.BytesIO()
    build_pdf_report(result, output_path=buf)
    buf.seek(0)
    return send_file(
        buf,
        mimetype='application/pdf',
        as_attachment=True,
        download_name='malicious_content_report.pdf'
    )


if __name__ == '__main__':
    print("\n" + "="*50)
    print("  Malicious Content Detector — starting up")
    print(f"  Model loaded: {MODEL_LOADED}")
    print(f"  Active model: {MODEL_NAME}")
    print("  Open:  http://127.0.0.1:5000")
    print("="*50 + "\n")
    app.run(debug=True)
