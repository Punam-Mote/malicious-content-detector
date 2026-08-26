"""
app.py
======
Flask web server for the Malicious Content Detection dashboard.

Usage:
    python app.py

Then open:  http://127.0.0.1:5000
"""

from flask import Flask, render_template, request, jsonify, send_file
from model import analyse_post, analyse_batch, get_model_metrics, build_pdf_report, MODEL_NAME, MODEL_LOADED
import io
import csv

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


MAX_BATCH_ROWS = 500  # keeps a single upload from hanging the dev server


@app.route('/analyse-batch', methods=['POST'])
def analyse_batch_route():
    file = request.files.get('file')
    if not file or not file.filename:
        return jsonify({'error': 'No file uploaded'}), 400
    if not file.filename.lower().endswith('.csv'):
        return jsonify({'error': 'Please upload a .csv file'}), 400

    try:
        stream = io.StringIO(file.stream.read().decode('utf-8', errors='replace'))
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            return jsonify({'error': 'CSV has no header row'}), 400

        # Accept whichever of these column names is present; fall back to
        # the first column so arbitrary single-column CSVs still work.
        candidates = ['text', 'content', 'post', 'message', 'body']
        text_col = next((c for c in candidates if c in reader.fieldnames), reader.fieldnames[0])

        rows = list(reader)
    except Exception:
        return jsonify({'error': 'Could not parse the CSV file'}), 400

    if not rows:
        return jsonify({'error': 'CSV has no data rows'}), 400

    truncated = len(rows) > MAX_BATCH_ROWS
    rows = rows[:MAX_BATCH_ROWS]

    texts = [(r.get(text_col) or '').strip() for r in rows]
    result = analyse_batch(texts)
    if result.get('error'):
        return jsonify(result), 400

    result['text_column_used'] = text_col
    result['truncated'] = truncated
    result['max_rows'] = MAX_BATCH_ROWS
    return jsonify(result)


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
