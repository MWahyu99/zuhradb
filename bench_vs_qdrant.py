import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import ctypes
import gc
import hashlib
import mmap
import shutil
import struct
import time
import psutil
from datasets import load_dataset
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# ==============================================================================
# KONFIGURASI BENCHMARK HEAD-TO-HEAD
# ==============================================================================
EVAL_DOCS = 10_000     # Ubah ke 1_000_000 jika ingin full 1M (Qdrant butuh ~60 menit di CPU)
NUM_EVAL_QUERIES = 200  # Jumlah kueri resmi MS MARCO yang diuji
TOP_K = 10
QDRANT_PATH = "./qdrant_bench_db"

OFF_FILE = "offsets.bin"
COR_FILE = "corpus.bin"
VEC_FILE = "vectors_1024.zuhut"

process = psutil.Process(os.getpid())
def get_ram_mb():
    return process.memory_info().rss / (1024 * 1024)

# 1. Baca Korpus Lokal dari corpus.bin + offsets.bin
total_available = os.path.getsize(OFF_FILE) // 16
n_docs = min(EVAL_DOCS, total_available)
print(f"Memuat {n_docs:,} dokumen dari korpus lokal...")

f_off = open(OFF_FILE, "rb")
mm_off = mmap.mmap(f_off.fileno(), 0, access=mmap.ACCESS_READ)
f_cor = open(COR_FILE, "rb")
mm_cor = mmap.mmap(f_cor.fileno(), 0, access=mmap.ACCESS_READ)

docs_text = []
hash_to_ids = {}
for doc_id in range(n_docs):
    pos = doc_id * 16
    offset, length = struct.unpack("<QQ", mm_off[pos : pos + 16])
    raw = mm_cor[offset : offset + length]
    docs_text.append(raw.decode("utf-8", errors="replace"))
    h = hashlib.blake2b(raw, digest_size=8).digest()
    hash_to_ids.setdefault(h, set()).add(doc_id)

# 2. Kumpulkan Kueri Evaluasi Resmi MS MARCO yang Jawabannya Ada di n_docs
print(f"Mengumpulkan {NUM_EVAL_QUERIES} kueri evaluasi MS MARCO...")
dataset = load_dataset("microsoft/ms_marco", "v2.1", split="train", streaming=True)
eval_pairs = []
for row in dataset:
    query = row.get("query", "").strip()
    passages_dict = row.get("passages", {})
    texts = passages_dict.get("passage_text", [])
    is_selected = passages_dict.get("is_selected", [])
    if not query or not texts or not is_selected:
        continue

    gold_ids = set()
    for text, sel in zip(texts, is_selected):
        if sel == 1:
            h = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
            if h in hash_to_ids:
                gold_ids.update(hash_to_ids[h])

    if gold_ids:
        eval_pairs.append((query, gold_ids))
        if len(eval_pairs) >= NUM_EVAL_QUERIES:
            break

print(f"Terkumpul {len(eval_pairs)} kueri valid.\n")

# ==============================================================================
# BAGIAN A: BENCHMARK ZUHUT ENGINE 11 v5
# ==============================================================================
print("=" * 75)
print("MENJALANKAN ZUHUT ENGINE 11 v5 (ZERO-NEURAL PHASE-LATTICE)")
print("=" * 75)

# Buat slice sementara jika EVAL_DOCS < total_available agar adil 100%
TMP_VEC = b"tmp_eval_vec.zuhut"
TMP_OFF = b"tmp_eval_off.bin"
with open(TMP_VEC, "wb") as fv, open(VEC_FILE, "rb") as src_v:
    fv.write(src_v.read(n_docs * 128))
with open(TMP_OFF, "wb") as fo:
    fo.write(mm_off[: n_docs * 16])

lib = ctypes.CDLL("./zuhri_engine.dll")
lib.core_sys_open_hybrid_v5.argtypes = [
    ctypes.c_char_p, ctypes.c_size_t,
    ctypes.c_char_p, ctypes.c_size_t,
    ctypes.c_char_p, ctypes.c_size_t,
]
lib.core_sys_open_hybrid_v5.restype = ctypes.c_void_p
lib.core_sys_close_hybrid_v5.argtypes = [ctypes.c_void_p]
lib.core_sys_search_hybrid_v5.argtypes = [
    ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
    ctypes.c_size_t, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_float),
]
lib.core_sys_search_hybrid_v5.restype = ctypes.c_size_t

gc.collect()
ram_before_zuhut = get_ram_mb()
t_z_init0 = time.perf_counter()
z_handle = lib.core_sys_open_hybrid_v5(
    TMP_VEC, len(TMP_VEC), TMP_OFF, len(TMP_OFF), b"corpus.bin", 10
)
z_ingest_sec = time.perf_counter() - t_z_init0
ram_zuhut_delta = max(0.0, get_ram_mb() - ram_before_zuhut)

out_ids = (ctypes.c_int64 * TOP_K)()
out_scores = (ctypes.c_float * TOP_K)()
lib.core_sys_search_hybrid_v5(z_handle, b"warmup", 6, TOP_K, out_ids, out_scores)

z_r1 = z_r5 = z_r10 = 0
z_mrr = 0.0
z_lats = []

for query, gold_ids in eval_pairs:
    qb = query.encode("utf-8")
    t0 = time.perf_counter_ns()
    n_found = lib.core_sys_search_hybrid_v5(z_handle, qb, len(qb), TOP_K, out_ids, out_scores)
    z_lats.append((time.perf_counter_ns() - t0) / 1_000_000.0)

    ret = [out_ids[i] for i in range(n_found)]
    if any(d in gold_ids for d in ret[:1]): z_r1 += 1
    if any(d in gold_ids for d in ret[:5]): z_r5 += 1
    if any(d in gold_ids for d in ret[:10]): z_r10 += 1
    for rank, d in enumerate(ret, start=1):
        if d in gold_ids:
            z_mrr += 1.0 / rank
            break

lib.core_sys_close_hybrid_v5(z_handle)
os.remove(TMP_VEC)
os.remove(TMP_OFF)

# ==============================================================================
# BAGIAN B: BENCHMARK QDRANT + FASTEMBED (BAAI/bge-small-en-v1.5 ONNX CPU)
# ==============================================================================
print("\n" + "=" * 75)
print("MENJALANKAN QDRANT (RUST CORE) + FASTEMBED (bge-small-en-v1.5 ONNX CPU)")
print("=" * 75)

if os.path.exists(QDRANT_PATH):
    shutil.rmtree(QDRANT_PATH)

gc.collect()
ram_before_qdrant = get_ram_mb()

t_q_init0 = time.perf_counter()
embed_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
qclient = QdrantClient(path=QDRANT_PATH)
qclient.create_collection(
    collection_name="msmarco",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)

BATCH_SIZE = 256
for start_idx in range(0, n_docs, BATCH_SIZE):
    batch_texts = docs_text[start_idx : start_idx + BATCH_SIZE]
    embeddings = list(embed_model.embed(batch_texts))
    points = [
        PointStruct(id=start_idx + i, vector=vec.tolist())
        for i, vec in enumerate(embeddings)
    ]
    qclient.upsert(collection_name="msmarco", points=points, wait=True)
    if (start_idx + len(batch_texts)) % 2_500 == 0:
        el = time.perf_counter() - t_q_init0
        print(f"  Qdrant Indexed: {start_idx + len(batch_texts):,} docs ({(start_idx + len(batch_texts)) / el:,.0f} docs/sec)")

q_ingest_sec = time.perf_counter() - t_q_init0
ram_qdrant_delta = max(0.0, get_ram_mb() - ram_before_qdrant)

# Warmup Qdrant
w_vec = list(embed_model.embed(["warmup"]))[0].tolist()
qclient.query_points(collection_name="msmarco", query=w_vec, limit=TOP_K)

q_r1 = q_r5 = q_r10 = 0
q_mrr = 0.0
q_lats = []

for query, gold_ids in eval_pairs:
    t0 = time.perf_counter_ns()
    q_vec = list(embed_model.embed([query]))[0].tolist()
    res = qclient.query_points(collection_name="msmarco", query=q_vec, limit=TOP_K).points
    q_lats.append((time.perf_counter_ns() - t0) / 1_000_000.0)

    ret = [p.id for p in res]
    if any(d in gold_ids for d in ret[:1]): q_r1 += 1
    if any(d in gold_ids for d in ret[:5]): q_r5 += 1
    if any(d in gold_ids for d in ret[:10]): q_r10 += 1
    for rank, d in enumerate(ret, start=1):
        if d in gold_ids:
            q_mrr += 1.0 / rank
            break

qclient.close()

# ==============================================================================
# TABEL PERBANDINGAN FINAL HEAD-TO-HEAD
# ==============================================================================
nq = len(eval_pairs)
z_lats.sort()
q_lats.sort()

print("\n" + "=" * 82)
print(f"HASIL PERBANDINGAN HEAD-TO-HEAD ({n_docs:,} DOKUMEN | {nq} KUERI MS MARCO)")
print("=" * 82)
print(f"{'Metrik Pengukuran':<32} | {'ZUHUT Engine v5':<22} | {'Qdrant + BGE-Small':<22}")
print("-" * 82)
print(f"{'Waktu Ingest / Build Index':<32} | {z_ingest_sec:>7.2f} dtk ({n_docs/z_ingest_sec:,.0f}/s) | {q_ingest_sec:>7.2f} dtk ({n_docs/q_ingest_sec:,.0f}/s)")
print(f"{'Tambahan RAM Proses (Delta)':<32} | {ram_zuhut_delta:>18.1f} MB | {ram_qdrant_delta:>18.1f} MB")
print("-" * 82)
print(f"{'Recall@1 (Ground-Truth)':<32} | {z_r1/nq*100:>20.2f}% | {q_r1/nq*100:>20.2f}%")
print(f"{'Recall@5 (Ground-Truth)':<32} | {z_r5/nq*100:>20.2f}% | {q_r5/nq*100:>20.2f}%")
print(f"{'Recall@10 (Ground-Truth)':<32} | {z_r10/nq*100:>20.2f}% | {q_r10/nq*100:>20.2f}%")
print(f"{'MRR@10 (Mean Reciprocal Rank)':<32} | {z_mrr/nq:>21.4f} | {q_mrr/nq:>21.4f}")
print("-" * 82)
print(f"{'Latensi Pencarian P50 (Median)':<32} | {z_lats[nq//2]:>18.3f} ms | {q_lats[nq//2]:>18.3f} ms")
print(f"{'Latensi Pencarian P95':<32} | {z_lats[int(nq*0.95)]:>18.3f} ms | {q_lats[int(nq*0.95)]:>18.3f} ms")
print("=" * 82)

mm_cor.close()
f_cor.close()
mm_off.close()
f_off.close()