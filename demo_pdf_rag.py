import glob
import os
import re
import time
from pypdf import PdfReader
from zuhradb_client import ZuhraClient

db = ZuhraClient(url="http://127.0.0.1:18080", api_key="rahasia-123")
COLLECTION = "arsip_uu"
PDF_FOLDER = "./dokumen_pdf"

def chunk_uu_text(text: str, chunk_size: int = 220, overlap: int = 40):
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

pdf_files = glob.glob(os.path.join(PDF_FOLDER, "*.pdf"))
if not pdf_files:
    print(f"Letakkan 1 file PDF UU di dalam folder '{PDF_FOLDER}' terlebih dahulu.")
    exit(1)

filepath = pdf_files[0]
filename = os.path.basename(filepath)
reader = PdfReader(filepath)

all_docs = []
current_pasal = "Pembukaan / Umum"
t0 = time.perf_counter()

for page_num, page in enumerate(reader.pages, start=1):
    raw_text = page.extract_text() or ""
    for c_idx, chunk in enumerate(chunk_uu_text(raw_text)):
        # Deteksi otomatis jika potongan mengandung penanda "Pasal X"
        pasal_match = re.search(r"\bPasal\s+(\d+[A-Z]?)\b", chunk)
        if pasal_match:
            current_pasal = f"Pasal {pasal_match.group(1)}"

        all_docs.append({
            "id": f"uu_p{page_num}_c{c_idx}",
            "text": chunk,
            "metadata": {
                "dokumen": filename,
                "halaman": page_num,
                "pasal_terakhir": current_pasal,
            }
        })

res = db.upsert(COLLECTION, all_docs)
elapsed_ms = (time.perf_counter() - t0) * 1000
print(f"File '{filename}' ({len(reader.pages)} halaman -> {res['upserted']} chunk) terindeks dalam {elapsed_ms:.2f} ms!\n")

# Mode Tanya-Jawab / Pencarian Pasal
print("Contoh kueri: 'sanksi pidana membocorkan data pribadi' atau 'kewajiban pengendali data'")
while True:
    query = input("\nCari UU > ").strip()
    if query.lower() in ("exit", "quit", "keluar"):
        break
    if not query:
        continue

    t_q = time.perf_counter()
    hits = db.search(COLLECTION, query=query, top_k=6)
    lat_ms = (time.perf_counter() - t_q) * 1000

    print(f"Top-{len(hits)} hasil dalam {lat_ms:.2f} ms:")
    for rank, h in enumerate(hits, 1):
        meta = h["metadata"]
        print(f"  {rank}. [Skor: {h['score']:.2f}] {meta['pasal_terakhir']} | Halaman {meta['halaman']}")
        print(f"     \"{h['text'][:200]}...\"")