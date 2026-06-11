"""
FaceSeek Flask Web Application
Provides UI for image upload and face retrieval.
"""

import os
import json
import numpy as np
import base64
import tempfile
from pathlib import Path
from flask import Flask, request, jsonify, render_template_string

# Import pipeline (adjust path as needed)
import sys
sys.path.insert(0, str(Path(__file__).parent))
from pipeline import FaceSeekPipeline

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB

# Initialise pipeline (lazy load index on first request)
pipeline = FaceSeekPipeline(
    index_path="models/face_index.faiss",
    meta_path="models/face_meta.json"
)

INDEX_LOADED = False

def ensure_index():
    global INDEX_LOADED
    if not INDEX_LOADED:
        try:
            pipeline.load_index()
            INDEX_LOADED = True
        except FileNotFoundError:
            pass  # No index yet — build one first


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>FaceSeek — Reverse Face Image Retrieval</title>
<style>
  :root{--blue:#3B82F6;--green:#10B981;--dark:#1a2e4a;}
  *{box-sizing:border-box;margin:0;padding:0;}
  body{font-family:'Segoe UI',Arial,sans-serif;background:#f0f4ff;color:#1a2e4a;}
  header{background:var(--dark);color:#fff;padding:18px 32px;display:flex;align-items:center;gap:14px;}
  header h1{font-size:1.6rem;font-weight:700;}
  header span{font-size:.9rem;opacity:.7;}
  .container{max-width:900px;margin:40px auto;padding:0 20px;}
  .card{background:#fff;border-radius:12px;box-shadow:0 4px 20px rgba(0,0,0,.08);padding:32px;margin-bottom:28px;}
  h2{font-size:1.1rem;color:var(--dark);margin-bottom:16px;border-left:4px solid var(--blue);padding-left:10px;}
  .upload-zone{border:2px dashed #cdd8f0;border-radius:10px;padding:40px;text-align:center;cursor:pointer;transition:.2s;}
  .upload-zone:hover{border-color:var(--blue);background:#f5f9ff;}
  .upload-zone input{display:none;}
  .upload-zone p{color:#6b7fa3;font-size:.95rem;}
  #preview{max-width:240px;max-height:240px;border-radius:8px;margin-top:14px;display:none;}
  .btn{background:var(--blue);color:#fff;border:none;padding:12px 32px;border-radius:8px;
       font-size:1rem;cursor:pointer;transition:.2s;}
  .btn:hover{background:#2563eb;}
  .btn:disabled{background:#a0b4d0;cursor:not-allowed;}
  .result-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:16px;margin-top:16px;}
  .result-card{background:#f8faff;border-radius:10px;padding:10px;text-align:center;border:1px solid #dde4f5;}
  .result-card .rank{font-size:.8rem;font-weight:700;color:var(--blue);}
  .result-card .sim{font-size:1.1rem;font-weight:700;color:var(--green);}
  .result-card .label{font-size:.8rem;color:#555;margin-top:4px;word-break:break-all;}
  .meta{font-size:.8rem;color:#777;margin-top:8px;}
  .error{color:#ef4444;background:#fff5f5;padding:10px 16px;border-radius:8px;border:1px solid #fecaca;}
  .spinner{display:none;width:28px;height:28px;border:3px solid #cdd8f0;border-top:3px solid var(--blue);
            border-radius:50%;animation:spin .8s linear infinite;margin:0 auto;}
  @keyframes spin{to{transform:rotate(360deg);}}
</style>
</head>
<body>
<header>
  <svg width="36" height="36" viewBox="0 0 36 36" fill="none">
    <circle cx="18" cy="18" r="18" fill="#3B82F6"/>
    <circle cx="18" cy="14" r="6" stroke="white" stroke-width="2" fill="none"/>
    <path d="M8 30c0-5.5 4.5-9 10-9s10 3.5 10 9" stroke="white" stroke-width="2" fill="none"/>
    <circle cx="28" cy="10" r="4" fill="#10B981"/>
    <path d="M26 10h4M28 8v4" stroke="white" stroke-width="1.5"/>
  </svg>
  <div><h1>FaceSeek</h1><span>AI-Based Reverse Face Image Retrieval</span></div>
</header>

<div class="container">
  <div class="card">
    <h2>Upload Query Image</h2>
    <div class="upload-zone" id="dropZone" onclick="document.getElementById('fileInput').click()">
      <input type="file" id="fileInput" accept="image/*" onchange="previewImage(event)"/>
      <p>📁 Click or drag & drop a face image here</p>
      <img id="preview" src="" alt="Preview"/>
    </div>
    <br/>
    <div style="display:flex;gap:12px;align-items:center;flex-wrap:wrap;">
      <label style="font-size:.9rem;color:#555;">Top-K results:
        <select id="topK" style="margin-left:6px;padding:4px 8px;border-radius:6px;border:1px solid #ccc;">
          <option value="3">3</option>
          <option value="5" selected>5</option>
          <option value="10">10</option>
        </select>
      </label>
      <button class="btn" onclick="submitSearch()" id="searchBtn">🔍 Search</button>
    </div>
  </div>

  <div class="card" id="resultsCard" style="display:none;">
    <h2>Search Results</h2>
    <div class="spinner" id="spinner"></div>
    <div id="resultsContent"></div>
  </div>
</div>

<script>
function previewImage(e) {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = ev => {
    const img = document.getElementById('preview');
    img.src = ev.target.result;
    img.style.display = 'block';
  };
  reader.readAsDataURL(file);
}

async function submitSearch() {
  const fileInput = document.getElementById('fileInput');
  if (!fileInput.files.length) { alert('Please select an image first.'); return; }
  
  const btn = document.getElementById('searchBtn');
  btn.disabled = true;
  document.getElementById('resultsCard').style.display = 'block';
  document.getElementById('spinner').style.display = 'block';
  document.getElementById('resultsContent').innerHTML = '';

  const formData = new FormData();
  formData.append('image', fileInput.files[0]);
  formData.append('top_k', document.getElementById('topK').value);

  try {
    const resp = await fetch('/search', { method: 'POST', body: formData });
    const data = await resp.json();
    renderResults(data);
  } catch(err) {
    document.getElementById('resultsContent').innerHTML =
      `<div class="error">Request failed: ${err.message}</div>`;
  } finally {
    document.getElementById('spinner').style.display = 'none';
    btn.disabled = false;
  }
}

function renderResults(data) {
  const el = document.getElementById('resultsContent');
  if (!data.success) {
    el.innerHTML = `<div class="error">⚠️ ${data.error}</div>`; return;
  }
  
  let html = `<div class="meta">
    Faces detected: <b>${data.query_faces_detected}</b> &nbsp;|&nbsp;
    Index size: <b>${data.index_size} faces</b> &nbsp;|&nbsp;
    Response time: <b>${data.elapsed_ms} ms</b>
  </div>
  <div class="result-grid">`;

  for (const r of data.results) {
    const pct = (r.similarity * 100).toFixed(1);
    const color = r.similarity > 0.8 ? '#10B981' : r.similarity > 0.6 ? '#F59E0B' : '#EF4444';
    html += `
    <div class="result-card">
      <div class="rank">#${r.rank}</div>
      <div class="sim" style="color:${color}">${pct}%</div>
      <div class="label">${r.label || 'Unknown'}</div>
      <div class="label" style="opacity:.6">${r.image_path ? r.image_path.split('/').slice(-1)[0] : ''}</div>
    </div>`;
  }
  html += '</div>';
  el.innerHTML = html;
}
</script>
</body>
</html>
"""


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

def convert_numpy(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

@app.route('/search', methods=['POST'])
def search():
    ensure_index()

    if 'image' not in request.files:
        return jsonify({
            "success": False,
            "error": "No image file provided."
        }), 400

    file = request.files['image']
    top_k = int(request.form.get('top_k', 5))

    img_bytes = file.read()
    result = pipeline.search_from_bytes(img_bytes, top_k=top_k)

    print(result)

    return jsonify(
        json.loads(
            json.dumps(result, default=convert_numpy)
        )
    )
@app.route('/index/build', methods=['POST'])
def build_index():
    """Build FAISS index from uploaded image directory (admin endpoint)."""
    data = request.get_json(force=True)
    image_dir = data.get('image_dir', 'data/')
    n = pipeline.build_index(image_dir)
    global INDEX_LOADED
    INDEX_LOADED = True
    return jsonify({"success": True, "indexed_faces": n})


@app.route('/status')
def status():
    ensure_index()
    return jsonify({
        "index_loaded": INDEX_LOADED,
        "index_size": pipeline.index_mgr.size,
        "detector_backend": pipeline.detector._backend,
        "extractor_backend": pipeline.extractor._backend,
        "search_backend": pipeline.index_mgr._backend,
    })


if __name__ == '__main__':
    os.makedirs('models', exist_ok=True)
    app.run(debug=True, host='0.0.0.0', port=5000)
