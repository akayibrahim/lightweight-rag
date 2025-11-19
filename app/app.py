import os
import json
from flask import Flask, request, jsonify, send_from_directory
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import uuid
import requests
import google.generativeai as genai

DATA_DIR = "./data"
INDEX_FILE = os.path.join(DATA_DIR, "index.faiss")
META_FILE = os.path.join(DATA_DIR, "meta.json")
EMB_MODEL_NAME = os.getenv("EMB_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1024))
USE_LOCAL_LLM = os.getenv("USE_LOCAL_LLM", "false").lower() in ("1","true","yes")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

os.makedirs(DATA_DIR, exist_ok=True)

app = Flask(__name__, static_folder='static', static_url_path='/static')

# Statik dosya route'u (index.html dahil)
@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/<path:path>")
def static_files(path):
    return send_from_directory("static", path)

# Lazy load embedding model
embed_model = None
def get_embed_model():
    global embed_model
    if embed_model is None:
        embed_model = SentenceTransformer(EMB_MODEL_NAME)
    return embed_model

# Utility: read PDF
def pdf_to_text(path):
    reader = PdfReader(path)
    text = []
    for p in reader.pages:
        t = p.extract_text()
        if t:
            text.append(t)
    return "\n".join(text)

# Simple chunker by words
def chunk_text(text, chunk_size=CHUNK_SIZE):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):        
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
    return chunks

# Index management
def load_index():
    if os.path.exists(INDEX_FILE) and os.path.exists(META_FILE):
        meta = json.load(open(META_FILE, 'r'))
        index = faiss.read_index(INDEX_FILE)
        return index, meta
    else:
        return None, {"ids": [], "chunks": [], "dim": None}

index, meta = load_index()

@app.route('/')
def index_page():
    return send_from_directory('.', 'app/static/index.html')

@app.route('/upload', methods=['POST'])
def upload_pdf():
    global index, meta
    f = request.files.get('file')
    if not f:
        return jsonify({'error': 'no file'}), 400
    filename = os.path.join(DATA_DIR, f.filename)
    f.save(filename)
    text = pdf_to_text(filename)
    chunks = chunk_text(text)
    model = get_embed_model()
    embeddings = model.encode(chunks, show_progress_bar=False)
    embeddings = np.array(embeddings).astype('float32')
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)  # normalize
    dim = embeddings.shape[1]
    if index is None:
        index = faiss.IndexFlatL2(dim)
        meta = {"ids": [], "chunks": [], "dim": dim}
    for i, emb in enumerate(embeddings):
        index.add(np.expand_dims(emb, axis=0))
        item_id = str(uuid.uuid4())
        meta['ids'].append(item_id)
        meta['chunks'].append({'text': chunks[i], 'source': f.filename})
    meta['dim'] = meta.get('dim') or dim
    faiss.write_index(index, INDEX_FILE)
    json.dump(meta, open(META_FILE, 'w'), ensure_ascii=False, indent=2)
    return jsonify({'status': 'ok', 'added_chunks': len(chunks)})

@app.route('/list_docs', methods=['GET'])
def list_docs():
    files = []
    for fname in os.listdir(DATA_DIR):
        if fname.lower().endswith('.pdf'):
            files.append(fname)
    return jsonify({'files': files})

@app.route('/ask', methods=['POST'])
def ask():
    global index, meta
    payload = request.get_json() or {}
    q = payload.get('question')
    top_k = int(payload.get('top_k', 3))
    if not q:
        return jsonify({'error': 'no question provided'}), 400
    if index is None or index.ntotal == 0:
        return jsonify({'error': 'empty index'}), 400
    top_k = min(top_k, index.ntotal)
    model = get_embed_model()
    q_emb = model.encode([q]).astype('float32')
    q_emb = q_emb / np.linalg.norm(q_emb)  # normalize

    # Cosine similarity için IndexFlatIP kullanıyorsanız, index normalizasyonu:
    # (IndexFlatL2 ise bu adımı atlayabilirsiniz)

    D, I = index.search(q_emb, top_k)

    contexts = []
    seen_sources = set()
    for i in I[0]:
        if i >= 0 and i < len(meta['chunks']):
            c = meta['chunks'][i]
            src = c.get('source')
            if src not in seen_sources:  # aynı kaynaktan tekrarları önleme
                contexts.append(c)
                seen_sources.add(src)
    
    context_texts = [c['text'] if isinstance(c, dict) and 'text' in c else c for c in contexts]
    
    import textwrap

    newline = "\n\n"
    prompt_template = textwrap.dedent(f"""
        Sadece aşağıda verilen bağlamı (CONTEXT) kullanarak soruyu cevapla.
        Eğer cevap bağlamda yoksa 'Cevabı bilmiyorum.' de. ASLA Tahmin yürütme.
        Cevabını kısa ve net tut.
        ---CONTEXT---
        {newline.join(context_texts)}
        ---

        Question: {q}
        Answer:
    """)

    if USE_LOCAL_LLM:
        try:
            r = requests.post(
                f"{OLLAMA_URL}/api/generate",
                json={"model": "qwen2.5:0.5b", "prompt": prompt_template, "max_tokens": 256},
                timeout=120,
                stream=True
            )
            r.raise_for_status()
            
            full_text = ""
            for line in r.iter_lines():
                if line:
                    data = json.loads(line)
                    if 'response' in data:
                        full_text += data['response']
            print(f"Response of ollama: {full_text}")
            return jsonify({'answer': full_text, 'contexts': contexts})
        except Exception as e:
            return jsonify({'error': 'local llm failure', 'detail': str(e)}), 500    
    else:
        if not GEMINI_API_KEY:
            return jsonify({'error': 'no GEMINI_API_KEY configured'}), 500
        try:
            print(prompt_template)
            genai.configure(api_key=GEMINI_API_KEY)
            model = genai.GenerativeModel('gemini-2.0-flash')
            response = model.generate_content(prompt_template)
            print(f"Response of gemini: {response.text}")
            return jsonify({'answer': response.text, 'contexts': contexts})
        except Exception as e:
            return jsonify({'error': 'gemini api failure', 'detail': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000)
