import os
import re
import json
import uuid
import time
import numpy as np
import faiss
import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer

BASE_URL = "https://www.sonkarar.com/yargitay-kararlari/"
DATA_DIR = "./data"
INDEX_FILE = os.path.join(DATA_DIR, "index.faiss")
META_FILE = os.path.join(DATA_DIR, "meta.json")
os.makedirs(DATA_DIR, exist_ok=True)

# -----------------------
# Tarih, Esas, Karar Çıkarma
# -----------------------
def extract_tarih_ve_esas_ve_karar(text):
    """
    Metin içinde tarih/esas/karar üçlüsünü yakalar.
    Örnek: 02.07.20252024/36412025/5461
    """
    # Tarih + Esas + Karar
    match = re.search(r"(\d{2}[./]\d{2}[./]\d{4})\s*(\d{4}/\d+)\s*(\d{4}/\d+)", text)
    if match:
        return match.group(1), match.group(2), match.group(3)

    # Eskiden kullanılan fallback
    tarih_match = re.search(r"(\d{2}[./]\d{2}[./]\d{4})", text)
    esas_match = re.search(r"(\d{4}/\d+)", text)
    karar_match = re.search(r"KARAR[:\s]*([\d/]+)", text, re.IGNORECASE)

    tarih = tarih_match.group(1) if tarih_match else None
    esas = esas_match.group(1) if esas_match else None
    karar = karar_match.group(1).strip() if karar_match else None

    return tarih, esas, karar

# -----------------------
# Karar sayfası scrape
# -----------------------
def scrape_decision_page(url):
    resp = requests.get(url)
    soup = BeautifulSoup(resp.text, 'html.parser')

    content_div = soup.find("div", class_="decision-content") or soup.find("article")
    text = content_div.get_text(separator="\n").strip() if content_div else ""

    tarih, esas, karar = extract_tarih_ve_esas_ve_karar(text)
    return tarih, esas, karar, text

# -----------------------
# Liste sayfasından karar linklerini çek
# -----------------------
def get_decision_links(page_number):
    url = f"{BASE_URL}{page_number}"
    resp = requests.get(url)
    soup = BeautifulSoup(resp.text, 'html.parser')

    links = []
    # Karar linklerini listele
    for a in soup.select("a[href*='/kararlar/']"):
        href = a.get("href")
        if href:
            full_url = href if href.startswith("http") else "https://www.sonkarar.com" + href
            if full_url not in links:
                links.append(full_url)
    return links

# -----------------------
# Text chunk fonksiyonu
# -----------------------
def chunk_text(text, chunk_size=500):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i+chunk_size]))
    return chunks

# -----------------------
# Model ve index oluştur
# -----------------------
model = SentenceTransformer('all-MiniLM-L6-v2')
dim = 384
index = faiss.IndexFlatL2(dim)
meta = {"ids": [], "chunks": [], "dim": dim}
added_chunks = 0
processed_links = set()

# -----------------------
# Pagination ve tüm kararları işle
# -----------------------
page = 1
while page <= 7:
    print(f"Processing list page {page} ...")
    decision_links = get_decision_links(page)
    if not decision_links:
        print("No more decisions found, stopping pagination.")
        break

    for link in decision_links:
        if link in processed_links:
            continue
        processed_links.add(link)

        print(f"  Processing decision {link}")
        try:
            tarih, esas, karar, text = scrape_decision_page(link)
            if not text:
                print("    -> No text found, skipping")
                page = 1000  # Force exit pagination
                break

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
                    'source': link,
                    'tarih': tarih,
                    'esas': esas,
                    'karar': karar
                })
                added_chunks += 1

            time.sleep(0.3)
        except Exception as e:
            print(f"    Error processing {link}: {e}")

    page += 1

# -----------------------
# Kaydet
# -----------------------
faiss.write_index(index, INDEX_FILE)
with open(META_FILE, 'w', encoding='utf-8') as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print(f"Finished. {added_chunks} chunks added from {len(processed_links)} decisions.")