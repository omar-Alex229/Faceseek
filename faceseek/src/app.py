"""
FaceSeek Flask Web Application
Provides UI for image upload and face retrieval.
"""

import os
import json
import numpy as np
from pathlib import Path
from flask import Flask, request, jsonify, render_template_string, send_from_directory

# Import pipeline
import sys
sys.path.insert(0, str(Path(__file__).parent))
from pipeline import FaceSeekPipeline

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB

# Resolve root folder dynamically
ROOT_DIR = Path(__file__).parent.parent.parent
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"

# Initialise pipeline (lazy load index on first request)
pipeline = FaceSeekPipeline(
    index_path=str(MODELS_DIR / "face_index.faiss"),
    meta_path=str(MODELS_DIR / "face_meta.json"),
    detector_model_path=str(MODELS_DIR / "yolov8n-face.pt")
)

INDEX_LOADED = False

def ensure_index():
    global INDEX_LOADED
    if not INDEX_LOADED:
        try:
            pipeline.load_index()
            INDEX_LOADED = True
        except Exception as e:
            print(f"Index not loaded yet: {e}")

# Helper route to serve local database images
@app.route('/data/<path:filename>')
def serve_data(filename):
    return send_from_directory(str(DATA_DIR), filename)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>FaceSeek — AI-Based Reverse Face Search Engine</title>
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
<style>
  :root {
    --primary: #4F46E5;
    --primary-hover: #4338CA;
    --success: #10B981;
    --warning: #F59E0B;
    --danger: #EF4444;
    --bg-main: #0B0F19;
    --bg-card: rgba(17, 24, 39, 0.7);
    --border: rgba(255, 255, 255, 0.08);
    --text-main: #F3F4F6;
    --text-muted: #9CA3AF;
  }
  
  * {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
    font-family: 'Outfit', sans-serif;
  }
  
  body {
    background-color: var(--bg-main);
    background-image: 
      radial-gradient(at 0% 0%, rgba(79, 70, 229, 0.15) 0px, transparent 50%),
      radial-gradient(at 100% 100%, rgba(16, 185, 129, 0.1) 0px, transparent 50%);
    background-attachment: fixed;
    color: var(--text-main);
    min-height: 100vh;
    padding-bottom: 60px;
  }
  
  header {
    background: rgba(17, 24, 39, 0.8);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
    padding: 16px 40px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    position: sticky;
    top: 0;
    z-index: 100;
  }
  
  .header-brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  
  .header-brand h1 {
    font-size: 1.5rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    background: linear-gradient(to right, #818CF8, #34D399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  
  .status-badge {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid var(--border);
    padding: 6px 12px;
    border-radius: 9999px;
    font-size: 0.8rem;
    font-weight: 500;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  
  .status-indicator {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--danger);
  }
  
  .status-indicator.ready {
    background: var(--success);
    box-shadow: 0 0 8px var(--success);
  }
  
  .container {
    max-width: 1100px;
    margin: 40px auto;
    padding: 0 24px;
    display: grid;
    grid-template-columns: 1fr;
    gap: 32px;
  }
  
  @media(min-width: 900px) {
    .container {
      grid-template-columns: 420px 1fr;
    }
  }
  
  .card {
    background: var(--bg-card);
    backdrop-filter: blur(16px);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 28px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.2);
  }
  
  h2 {
    font-size: 1.25rem;
    font-weight: 600;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  
  .upload-zone {
    border: 2px dashed rgba(255, 255, 255, 0.15);
    border-radius: 16px;
    padding: 40px 20px;
    text-align: center;
    cursor: pointer;
    transition: all 0.3s ease;
    background: rgba(255, 255, 255, 0.02);
  }
  
  .upload-zone:hover {
    border-color: var(--primary);
    background: rgba(79, 70, 229, 0.05);
  }
  
  .upload-zone input {
    display: none;
  }
  
  .upload-icon {
    font-size: 2.5rem;
    margin-bottom: 12px;
    display: block;
  }
  
  .upload-zone p {
    color: var(--text-muted);
    font-size: 0.9rem;
    line-height: 1.4;
  }
  
  .preview-wrapper {
    position: relative;
    margin-top: 20px;
    display: none;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid var(--border);
  }
  
  #preview {
    width: 100%;
    display: block;
  }
  
  .bbox-overlay {
    position: absolute;
    border: 3px solid #34D399;
    box-shadow: 0 0 12px #34D399, inset 0 0 8px rgba(52, 211, 153, 0.3);
    border-radius: 4px;
    pointer-events: none;
    transition: all 0.2s ease;
  }
  
  .bbox-label {
    position: absolute;
    top: -24px;
    left: -3px;
    background: #34D399;
    color: #000;
    font-size: 0.75rem;
    font-weight: 700;
    padding: 2px 6px;
    border-radius: 3px 3px 0 0;
    white-space: nowrap;
  }
  
  .control-group {
    margin-top: 24px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }
  
  .select-wrapper {
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  
  label {
    font-size: 0.9rem;
    color: var(--text-muted);
  }
  
  select {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid var(--border);
    color: var(--text-main);
    padding: 8px 16px;
    border-radius: 8px;
    outline: none;
    cursor: pointer;
  }
  
  .btn {
    background: var(--primary);
    color: #fff;
    border: none;
    padding: 14px;
    border-radius: 12px;
    font-size: 1rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.2s ease;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    box-shadow: 0 4px 12px rgba(79, 70, 229, 0.3);
  }
  
  .btn:hover {
    background: var(--primary-hover);
    transform: translateY(-1px);
  }
  
  .btn:disabled {
    background: rgba(255, 255, 255, 0.1);
    color: var(--text-muted);
    cursor: not-allowed;
    box-shadow: none;
    transform: none;
  }
  
  .btn-secondary {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid var(--border);
    color: var(--text-main);
    box-shadow: none;
  }
  
  .btn-secondary:hover {
    background: rgba(255, 255, 255, 0.1);
  }
  
  /* Right column results styling */
  .results-pane {
    display: flex;
    flex-direction: column;
    gap: 28px;
  }
  
  .metrics-bar {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
  }
  
  .metric-card {
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px;
    text-align: center;
  }
  
  .metric-value {
    font-size: 1.3rem;
    font-weight: 700;
    color: #818CF8;
    margin-bottom: 4px;
  }
  
  .metric-label {
    font-size: 0.75rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
  
  .match-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 16px;
  }
  
  .match-identity {
    font-size: 1.5rem;
    font-weight: 800;
    background: linear-gradient(to right, #34D399, #60A5FA);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  
  .match-confidence {
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--success);
  }
  
  .match-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
    gap: 20px;
    margin-top: 16px;
  }
  
  .match-card {
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid var(--border);
    border-radius: 16px;
    overflow: hidden;
    transition: all 0.3s ease;
  }
  
  .match-card:hover {
    transform: translateY(-4px);
    border-color: var(--primary);
  }
  
  .match-img-wrapper {
    position: relative;
    width: 100%;
    padding-top: 100%; /* square ratio */
    background: #0f172a;
  }
  
  .match-img {
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
  }
  
  .match-info {
    padding: 12px;
    text-align: center;
  }
  
  .match-rank {
    position: absolute;
    top: 8px;
    left: 8px;
    background: rgba(15, 23, 42, 0.75);
    backdrop-filter: blur(4px);
    border: 1px solid var(--border);
    color: #fff;
    font-size: 0.75rem;
    font-weight: 700;
    width: 24px;
    height: 24px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  
  .match-name {
    font-size: 0.9rem;
    font-weight: 600;
    margin-bottom: 2px;
  }
  
  .match-file {
    font-size: 0.75rem;
    color: var(--text-muted);
    word-break: break-all;
  }
  
  .match-sim-badge {
    position: absolute;
    bottom: 8px;
    right: 8px;
    background: rgba(16, 185, 129, 0.9);
    color: #000;
    font-size: 0.75rem;
    font-weight: 800;
    padding: 2px 6px;
    border-radius: 4px;
  }
  
  .error-box {
    background: rgba(239, 68, 68, 0.1);
    border: 1px solid var(--danger);
    color: #F87171;
    padding: 16px;
    border-radius: 12px;
    font-size: 0.9rem;
  }
  
  .spinner {
    display: none;
    width: 40px;
    height: 40px;
    border: 4px solid rgba(255, 255, 255, 0.05);
    border-top: 4px solid var(--primary);
    border-radius: 50%;
    animation: spin 1s linear infinite;
    margin: 40px auto;
  }
  
  @keyframes spin {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
  }
  
  .intro-text {
    text-align: center;
    color: var(--text-muted);
    padding: 60px 0;
    font-size: 1rem;
  }
</style>
</head>
<body>

<header>
  <div class="header-brand">
    <svg width="28" height="28" viewBox="0 0 36 36" fill="none">
      <circle cx="18" cy="18" r="18" fill="url(#grad)"/>
      <circle cx="18" cy="14" r="6" stroke="white" stroke-width="2" fill="none"/>
      <path d="M8 30c0-5.5 4.5-9 10-9s10 3.5 10 9" stroke="white" stroke-width="2" fill="none"/>
      <defs>
        <linearGradient id="grad" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="#4F46E5" />
          <stop offset="100%" stop-color="#10B981" />
        </linearGradient>
      </defs>
    </svg>
    <h1>FaceSeek</h1>
  </div>
  <div class="status-badge" id="statusBadge">
    <div class="status-indicator" id="statusIndicator"></div>
    <span id="statusText">Checking Engine...</span>
  </div>
</header>

<div class="container">
  <div class="card">
    <h2>Upload Query Image</h2>
    <div class="upload-zone" id="dropZone" onclick="document.getElementById('fileInput').click()">
      <input type="file" id="fileInput" accept="image/*" onchange="previewImage(event)"/>
      <span class="upload-icon">📸</span>
      <p>Drag & drop a face photo here<br/><span style="font-size:0.75rem; opacity:0.6;">or click to browse local files</span></p>
    </div>
    
    <div class="preview-wrapper" id="previewWrapper">
      <img id="preview" src="" alt="Query Preview" onload="clearBboxOverlay()"/>
      <div id="bboxOverlay"></div>
    </div>
    
    <div class="control-group">
      <div class="select-wrapper">
        <label for="topK">Matches to retrieval:</label>
        <select id="topK">
          <option value="3" selected>3</option>
          <option value="5">5</option>
          <option value="10">10</option>
        </select>
      </div>
      <button class="btn" onclick="submitSearch()" id="searchBtn">🔍 Identify Face</button>
      <button class="btn btn-secondary" onclick="triggerBuildIndex()" id="buildBtn">⚙️ Rebuild Database Index</button>
    </div>
  </div>

  <div class="results-pane">
    <div id="introPane" class="intro-text">
      <p>Upload a face photo to search the local database using YOLOv8 Face Detection + DeepFace ArcFace + FAISS Retrieval.</p>
    </div>
    
    <div class="spinner" id="spinner"></div>
    
    <div id="resultsCard" class="card" style="display:none;">
      <h2>Search Analysis</h2>
      <div class="match-header">
        <div>
          <span style="font-size:0.85rem; color:var(--text-muted); display:block;">Identified Person</span>
          <div class="match-identity" id="resultIdentity">...</div>
        </div>
        <div style="text-align:right;">
          <span style="font-size:0.85rem; color:var(--text-muted); display:block;">Cosine Similarity</span>
          <div class="match-confidence" id="resultSimilarity">0.0%</div>
        </div>
      </div>
      
      <div class="metrics-bar">
        <div class="metric-card">
          <div class="metric-value" id="metricFaces">0</div>
          <div class="metric-label">DB Faces</div>
        </div>
        <div class="metric-card">
          <div class="metric-value" id="metricDetect">0 ms</div>
          <div class="metric-label">Face Detection</div>
        </div>
        <div class="metric-card">
          <div class="metric-value" id="metricSearch">0 ms</div>
          <div class="metric-label">FAISS Query</div>
        </div>
      </div>
      
      <h3 style="margin-top:24px; font-size:1rem; font-weight:600; color:var(--text-muted);">Database Matches</h3>
      <div class="match-grid" id="matchGrid"></div>
    </div>
    
    <div id="errorCard" class="error-box" style="display:none;"></div>
  </div>
</div>

<script>
let originalImageWidth = 0;
let originalImageHeight = 0;

window.addEventListener('DOMContentLoaded', updateStatus);

async function updateStatus() {
  try {
    const resp = await fetch('/status');
    const status = await resp.json();
    const ind = document.getElementById('statusIndicator');
    const txt = document.getElementById('statusText');
    if (status.index_loaded) {
      ind.classList.add('ready');
      txt.textContent = `Engine Ready (${status.index_size} Faces)`;
    } else {
      ind.classList.remove('ready');
      txt.textContent = 'Index Empty - Build First';
    }
  } catch(e) {
    console.error(e);
  }
}

function previewImage(e) {
  const file = e.target.files[0];
  if (!file) return;
  
  // Clear old bounding box overlay
  clearBboxOverlay();
  
  const reader = new FileReader();
  reader.onload = ev => {
    const wrapper = document.getElementById('previewWrapper');
    const img = document.getElementById('preview');
    img.src = ev.target.result;
    
    // Extract actual width/height of the uploaded image
    const tempImg = new Image();
    tempImg.src = ev.target.result;
    tempImg.onload = () => {
      originalImageWidth = tempImg.width;
      originalImageHeight = tempImg.height;
    };
    
    wrapper.style.display = 'block';
    document.getElementById('introPane').style.display = 'block';
    document.getElementById('resultsCard').style.display = 'none';
    document.getElementById('errorCard').style.display = 'none';
  };
  reader.readAsDataURL(file);
}

function clearBboxOverlay() {
  const overlay = document.getElementById('bboxOverlay');
  overlay.innerHTML = '';
}

async function triggerBuildIndex() {
  const btn = document.getElementById('buildBtn');
  btn.disabled = true;
  btn.textContent = '⚙️ Indexing database...';
  try {
    const resp = await fetch('/build_index', { method: 'POST' });
    const data = await resp.json();
    if(data.success) {
      alert(`Successfully indexed ${data.indexed_faces} faces!`);
      updateStatus();
    } else {
      alert(`Build failed: ${data.error}`);
    }
  } catch(err) {
    alert(`Build error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = '⚙️ Rebuild Database Index';
  }
}

async function submitSearch() {
  const fileInput = document.getElementById('fileInput');
  if (!fileInput.files.length) { alert('Please select a photo first.'); return; }
  
  const btn = document.getElementById('searchBtn');
  btn.disabled = true;
  
  document.getElementById('introPane').style.display = 'none';
  document.getElementById('resultsCard').style.display = 'none';
  document.getElementById('errorCard').style.display = 'none';
  document.getElementById('spinner').style.display = 'block';
  
  clearBboxOverlay();

  const formData = new FormData();
  formData.append('image', fileInput.files[0]);
  formData.append('top_k', document.getElementById('topK').value);

  try {
    const resp = await fetch('/search', { method: 'POST', body: formData });
    const data = await resp.json();
    if (data.success) {
      renderResults(data);
    } else {
      showError(data.error || 'Face recognition failed.');
    }
  } catch(err) {
    showError(`Network request failed: ${err.message}`);
  } finally {
    document.getElementById('spinner').style.display = 'none';
    btn.disabled = false;
  }
}

function showError(msg) {
  const errBox = document.getElementById('errorCard');
  errBox.textContent = `⚠️ ${msg}`;
  errBox.style.display = 'block';
}

function renderResults(data) {
  document.getElementById('resultsCard').style.display = 'block';
  
  // Update metrics
  document.getElementById('metricFaces').textContent = data.index_size;
  document.getElementById('metricDetect').textContent = `${data.detection_time_ms} ms`;
  document.getElementById('metricSearch').textContent = `${data.search_time_ms} ms`;
  
  // Set identity
  const topResult = data.results && data.results.length > 0 ? data.results[0] : null;
  if (topResult) {
    document.getElementById('resultIdentity').textContent = topResult.label;
    document.getElementById('resultSimilarity').textContent = `${(topResult.similarity * 100).toFixed(1)}%`;
  } else {
    document.getElementById('resultIdentity').textContent = 'Unknown';
    document.getElementById('resultSimilarity').textContent = '0.0%';
  }
  
  // Draw bounding box
  if (data.query_bbox && originalImageWidth > 0) {
    const previewImg = document.getElementById('preview');
    const overlay = document.getElementById('bboxOverlay');
    
    const scaleX = previewImg.clientWidth / originalImageWidth;
    const scaleY = previewImg.clientHeight / originalImageHeight;
    
    const [x1, y1, x2, y2] = data.query_bbox;
    const boxLeft = x1 * scaleX;
    const boxTop = y1 * scaleY;
    const boxWidth = (x2 - x1) * scaleX;
    const boxHeight = (y2 - y1) * scaleY;
    
    overlay.innerHTML = `
      <div class="bbox-overlay" style="left:${boxLeft}px; top:${boxTop}px; width:${boxWidth}px; height:${boxHeight}px;">
        <div class="bbox-label">Detected Face (${(data.query_confidence * 100).toFixed(0)}%)</div>
      </div>
    `;
  }
  
  // Render match grid
  const grid = document.getElementById('matchGrid');
  grid.innerHTML = '';
  
  if (data.results && data.results.length > 0) {
    data.results.forEach(r => {
      const card = document.createElement('div');
      card.className = 'match-card';
      
      const filename = r.image_path.split('/').slice(-1)[0];
      const pct = (r.similarity * 100).toFixed(1);
      
      card.innerHTML = `
        <div class="match-img-wrapper">
          <span class="match-rank">#${r.rank}</span>
          <img src="/${r.image_path}" class="match-img" alt="${r.label}"/>
          <span class="match-sim-badge">${pct}%</span>
        </div>
        <div class="match-info">
          <div class="match-name">${r.label}</div>
          <div class="match-file">${filename}</div>
        </div>
      `;
      grid.appendChild(card);
    });
  } else {
    grid.innerHTML = '<div style="color:var(--text-muted); font-size:0.9rem;">No database images found.</div>';
  }
  
  updateStatus();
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

    return jsonify(
        json.loads(
            json.dumps(result, default=convert_numpy)
        )
    )

@app.route('/build_index', methods=['POST', 'GET'])
def build_index():
    """Build FAISS index from uploaded image directory."""
    image_dir = str(DATA_DIR)
    if request.method == 'POST':
        try:
            data = request.get_json(force=True) or {}
            image_dir = data.get('image_dir', str(DATA_DIR))
        except Exception:
            image_dir = request.form.get('image_dir', str(DATA_DIR))
            
    n = pipeline.build_index(image_dir)
    global INDEX_LOADED
    INDEX_LOADED = True
    return jsonify({"success": True, "indexed_faces": n})

@app.route('/status')
def status():
    ensure_index()
    return jsonify({
        "detector_backend": pipeline.detector._backend,
        "extractor_backend": "arcface",
        "search_backend": pipeline.index_mgr._backend,
        "index_loaded": INDEX_LOADED,
        "index_size": pipeline.index_mgr.size,
    })

if __name__ == '__main__':
    os.makedirs(str(MODELS_DIR), exist_ok=True)
    app.run(debug=True, host='0.0.0.0', port=5000)
