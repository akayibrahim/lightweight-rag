import os
import json
import uuid
import time
import numpy as np
import faiss
import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer

DATA_DIR = "./data"
INDEX_FILE = os.path.join(DATA_DIR, "index.faiss")
META_FILE = os.path.join(DATA_DIR, "meta.json")

if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

# -----------------------
# Emsal kararlarını listele ve içerik al
# -----------------------
def search_emsal(query, page_number=1, page_size=10):
    url = "https://emsal.uyap.gov.tr/aramalist"
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/javascript, */*; q=0.01",
        "User-Agent": "Mozilla/5.0",
        "X-Requested-With": "XMLHttpRequest"
    }
    payload = {
        "data": {
            "aranan": query,
            "arananKelime": query,
            "pageSize": page_size,
            "pageNumber": page_number
        }
    }
    resp = requests.post(url, headers=headers, json=payload)
    if resp.status_code != 200:
        return []
    try:
        data = resp.json()
    except:
        return []
    results = []
    for item in data['data']['data']:
        karar_id = item['id']
        detay_url = f"https://emsal.uyap.gov.tr/getDokuman?id={karar_id}"
        detay_resp = requests.get(detay_url, headers=headers)
        if detay_resp.status_code == 200:
            soup = BeautifulSoup(detay_resp.text, "html.parser")
            icerik = soup.get_text(separator="\n").strip()
        else:
            icerik = ""
        item['icerik'] = icerik
        results.append(item)
    return results

# -----------------------
# Text chunk fonksiyonu
# -----------------------
def chunk_text(text, chunk_size=500):
    words = text.split()
    return [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]

# -----------------------
# Model ve FAISS index oluştur
# -----------------------
model = SentenceTransformer('all-MiniLM-L6-v2')
dim = 384
index = faiss.IndexFlatL2(dim)
meta = {"ids": [], "chunks": [], "dim": dim}
added_chunks = 0

# -----------------------
# Emsal verilerini al ve embedding oluştur
# -----------------------
query = "hukuk"
pages_to_fetch = 5  # istediğiniz sayfa sayısı
for page in range(1, pages_to_fetch + 1):
    print(f"Processing page {page} ...")
    decisions = search_emsal(query, page_number=page, page_size=10)
    if not decisions:
        print("No decisions found, stopping.")
        break

    for d in decisions:
        text = d.get('icerik', '')
        if not text:
            continue
        chunks = chunk_text(text)
        embeddings = model.encode(chunks, show_progress_bar=False)
        embeddings = np.array(embeddings).astype('float32')

        for i, emb in enumerate(embeddings):
            item_id = str(uuid.uuid4())
            index.add(np.expand_dims(emb, axis=0))
            meta['ids'].append(item_id)
            meta['chunks'].append({
                'id': item_id,
                'text': chunks[i],
                'source': f"https://emsal.uyap.gov.tr/getDokuman?id={d['id']}",
                'daire': d.get('daire'),
                'esas': d.get('esasNo'),
                'karar': d.get('kararNo'),
                'kararTarihi': d.get('kararTarihi')
            })
            added_chunks += 1

        time.sleep(0.3)  # aşırı istek göndermemek için

# -----------------------
# Kaydet
# -----------------------
faiss.write_index(index, INDEX_FILE)
with open(META_FILE, 'w', encoding='utf-8') as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print(f"Finished. {added_chunks} chunks added from {len(meta['chunks'])} decisions.")