import glob
import os
import re
import shutil
import time
import lancedb
from fastembed import TextEmbedding
from pypdf import PdfReader

PDF_FOLDER = "./dokumen_pdf"
LANCE_DIR = "./lancedb_uu_bench"

def chunk_uu_text(text: str, chunk_size: int = 110, overlap: int = 20):
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size])
        if len(chunk.strip()) > 30:
            chunks.append(chunk)
    return chunks

# 1. Ekstrak PDF (Tahap yang sama dengan demo ZuhraDB)
pdf_files = glob.glob(os.path.join(PDF_FOLDER, "*.pdf"))
if not pdf_files:
    print("File PDF UU tidak ditemukan di ./dokumen_pdf")
    exit(1)

filepath = pdf_files[0]
filename = os.path.basename(filepath)
reader = PdfReader(filepath)

records = []
current_pasal = "Pembukaan / Umum"
t_extract_start = time.perf_counter()

for page_num, page in enumerate(reader.pages, start=1):
    raw_text = page.extract_text() or ""
    for c_idx, chunk in enumerate(chunk_uu_text(raw_text)):
        pasal_match = re.search(r"\bPasal\s+(\d+[A-Z]?)\b", chunk)
        if pasal_match:
            current_pasal = f"Pasal {pasal_match.group(1)}"
        records.append({
            "id": f"uu_p{page_num}_c{c_idx}",
            "text": chunk,
            "dokumen": filename,
            "halaman": page_num,
            "pasal_terakhir": current_pasal,
        })

t_extract_ms = (time.perf_counter() - t_extract_start) * 1000
print(f"[1] Ekstraksi PDF: {len(records)} chunk selesai dalam {t_extract_ms:.2f} ms")

# 2. Muat Model FastEmbed (ONNX CPU)
t_model_start = time.perf_counter()
embed_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
t_model_ms = (time.perf_counter() - t_model_start) * 1000
print(f"[2] Load Model ONNX FastEmbed: {t_model_ms:.2f} ms")

# 3. Embedding + Insert ke LanceDB
if os.path.exists(LANCE_DIR):
    shutil.rmtree(LANCE_DIR)

t_ingest_start = time.perf_counter()
texts = [r["text"] for r in records]
embeddings = list(embed_model.embed(texts, batch_size=64))

for r, vec in zip(records, embeddings):
    r["vector"] = vec.tolist()

db = lancedb.connect(LANCE_DIR)
table = db.create_table("arsip_uu", data=records)
t_ingest_ms = (time.perf_counter() - t_ingest_start) * 1000

print(f"[3] Embedding + Ingest LanceDB ({len(records)} chunk): {t_ingest_ms:.2f} ms")
print(f"    -> Total End-to-End (Extract + Embed + DB): {(t_extract_ms + t_ingest_ms):.2f} ms\n")

# 4. Uji Kueri yang Sama dengan ZuhraDB
test_queries = ["apa itu omnibus law", "isi pasal 24A", "apa itu keragaman genetik"]
for q in test_queries:
    t_q = time.perf_counter()
    q_vec = next(embed_model.embed([q])).tolist()
    results = table.search(q_vec).limit(3).to_list()
    lat_ms = (time.perf_counter() - t_q) * 1000

    print(f"Cari LanceDB > '{q}' (Latensi: {lat_ms:.2f} ms)")
    for rank, r in enumerate(results, 1):
        print(f"  {rank}. [Jarak: {r['_distance']:.4f}] {r['pasal_terakhir']} | Halaman {r['halaman']}")
        print(f"     \"{r['text'][:180]}...\"")
    print()