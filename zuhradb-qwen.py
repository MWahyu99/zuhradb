import time
import requests
from zuhradb_client import ZuhraClient  # Sesuaikan nama modul jika berbeda di demo_pdf_rag.py

db = ZuhraClient(url="http://127.0.0.1:18080", api_key="rahasia-123")
COLLECTION_NAME = "arsip_uu"  # Sesuaikan dengan nama koleksi di demo_pdf_rag.py

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL_NAME = "qwen2.5:1.5b"

def tanya_rag(pertanyaan: str, top_k: int = 3):
    # 1. RETRIEVAL: Gunakan ZuhraClient langsung
    t0 = time.perf_counter()
    res_db = db.search(COLLECTION_NAME, query=pertanyaan, top_k=top_k)
    hits = res_db.get("results", []) if isinstance(res_db, dict) else res_db
    lat_db_ms = (time.perf_counter() - t0) * 1000

    if not hits:
        return "Tidak ditemukan dokumen relevan di ZuhraDB.", lat_db_ms, 0.0, []

    # Susun konteks referensi dari hasil ZuhraDB
    konteks_list = []
    for idx, h in enumerate(hits, 1):
        meta = h.get("metadata", {})
        pasal = meta.get("pasal_terakhir", "Tidak diketahui")
        hal = meta.get("halaman", "-")
        teks = h.get("text", "")
        konteks_list.append(f"[Sumber {idx} | {pasal} | Halaman {hal}]:\n{teks}")
    konteks_gabungan = "\n\n".join(konteks_list)

    # 2. GENERATION: Kirim konteks ke Qwen2.5-1.5B
    prompt = f"""Anda adalah asisten hukum yang menjawab pertanyaan HANYA berdasarkan sumber dokumen regulasi berikut.
Aturan wajib:
Jawab berdasarkan fakta yang tertulis dalam SUMBER DOKUMEN. Jika sumber menyebutkan sebagian informasi terkait, jelaskan bagian tersebut secara akurat beserta Pasal dan Halamannya. 
Katakan tidak ditemukan hanya jika sama sekali tidak ada keterkaitan.

SUMBER DOKUMEN:
{konteks_gabungan}

PERTANYAAN: {pertanyaan}
JAWABAN:"""

    t1 = time.perf_counter()
    res_llm = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_ctx": 2048,
                "num_predict": 300,
                "num_thread": 4
            }
        },
        timeout=120
    )
    res_llm.raise_for_status()
    jawaban = res_llm.json().get("response", "").strip()
    lat_llm_ms = (time.perf_counter() - t1) * 1000

    return jawaban, lat_db_ms, lat_llm_ms, hits

if __name__ == "__main__":
    print(f"=== RAG Lokal: ZuhraDB + {MODEL_NAME} ===")
    print("Ketik pertanyaan seputar UU Cipta Kerja (ketik 'exit' untuk keluar):\n")

    while True:
        q = input("Pertanyaan > ").strip()
        if q.lower() in ("exit", "quit", "keluar"):
            break
        if not q:
            continue

        try:
            jawaban, t_db, t_llm, hits = tanya_rag(q)
            print(f"\n[ZuhraDB Retrieval: {t_db:.2f} ms | Qwen2.5-1.5B Generation: {t_llm:.2f} ms]")
            print("-" * 60)
            print(jawaban)
            print("-" * 60)
            print("Rujukan ZuhraDB:")
            for i, h in enumerate(hits, 1):
                m = h.get("metadata", {})
                print(f"  {i}. {m.get('pasal_terakhir')} (Hal. {m.get('halaman')}) | Skor: {h.get('score', 0):.2f}")
            print()
        except Exception as e:
            print(f"Terjadi kesalahan: {e}\n")