import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import ctypes
import hashlib
import mmap
import struct
import time
from datasets import load_dataset

lib = ctypes.CDLL("./zuhri_engine.dll")

lib.core_sys_open_hybrid_v5.argtypes = [
    ctypes.c_char_p, ctypes.c_size_t,
    ctypes.c_char_p, ctypes.c_size_t,
    ctypes.c_char_p, ctypes.c_size_t,
]
lib.core_sys_open_hybrid_v5.restype = ctypes.c_void_p

lib.core_sys_close_hybrid_v5.argtypes = [ctypes.c_void_p]
lib.core_sys_close_hybrid_v5.restype = None

lib.core_sys_search_hybrid_v5.argtypes = [
    ctypes.c_void_p,
    ctypes.c_char_p,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_float),
]
lib.core_sys_search_hybrid_v5.restype = ctypes.c_size_t

VEC_FILE = b"vectors_1024.zuhut"
OFF_FILE = b"offsets.bin"
COR_FILE = b"corpus.bin"

num_docs = os.path.getsize("offsets.bin") // 16
print(f"Membangun Sparse Phase-Lattice & membuka {num_docs:,} dokumen...")
t_init = time.perf_counter()
db_handle = lib.core_sys_open_hybrid_v5(
    VEC_FILE, len(VEC_FILE),
    OFF_FILE, len(OFF_FILE),
    COR_FILE, len(COR_FILE),
)
if not db_handle:
    raise RuntimeError("Gagal membuka database hybrid v5")
print(f"Indeks v5 siap dalam {time.perf_counter() - t_init:.2f} detik!")

f_off = open("offsets.bin", "rb")
mm_off = mmap.mmap(f_off.fileno(), 0, access=mmap.ACCESS_READ)
f_cor = open("corpus.bin", "rb")
mm_cor = mmap.mmap(f_cor.fileno(), 0, access=mmap.ACCESS_READ)

hash_to_ids = {}
for doc_id in range(num_docs):
    pos = doc_id * 16
    offset, length = struct.unpack("<QQ", mm_off[pos : pos + 16])
    raw = mm_cor[offset : offset + length]
    h = hashlib.blake2b(raw, digest_size=8).digest()
    hash_to_ids.setdefault(h, set()).add(doc_id)

NUM_EVAL_QUERIES = 500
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
            raw = text.encode("utf-8")
            h = hashlib.blake2b(raw, digest_size=8).digest()
            if h in hash_to_ids:
                gold_ids.update(hash_to_ids[h])

    if gold_ids:
        eval_pairs.append((query, gold_ids))
        if len(eval_pairs) >= NUM_EVAL_QUERIES:
            break

K = 10
out_ids = (ctypes.c_int64 * K)()
out_scores = (ctypes.c_float * K)()

hits_at_1 = 0
hits_at_5 = 0
hits_at_10 = 0
mrr_sum = 0.0
latencies_ms = []

# Warmup
lib.core_sys_search_hybrid_v5(db_handle, b"warmup", 6, K, out_ids, out_scores)

for query, gold_ids in eval_pairs:
    q_bytes = query.encode("utf-8")

    t0 = time.perf_counter_ns()
    n_found = lib.core_sys_search_hybrid_v5(
        db_handle, q_bytes, len(q_bytes), K, out_ids, out_scores
    )
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    latencies_ms.append(elapsed_ms)

    retrieved = [out_ids[r] for r in range(n_found)]

    if any(doc_id in gold_ids for doc_id in retrieved[:1]):
        hits_at_1 += 1
    if any(doc_id in gold_ids for doc_id in retrieved[:5]):
        hits_at_5 += 1
    if any(doc_id in gold_ids for doc_id in retrieved[:10]):
        hits_at_10 += 1

    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in gold_ids:
            mrr_sum += 1.0 / rank
            break

total_q = len(eval_pairs)
latencies_ms.sort()
p50_ms = latencies_ms[total_q // 2]
p95_ms = latencies_ms[int(total_q * 0.95)]
avg_ms = sum(latencies_ms) / total_q

print("\n" + "=" * 72)
print(f"HASIL EVALUASI KUANTITATIF ZUHUT ENGINE 11 v5 (ZERO-CROSSTALK SOTA)")
print("=" * 72)
print(f"Total Kueri Uji     : {total_q} kueri MS MARCO (1,000,000 Dokumen)")
print(f"Recall@1            : {hits_at_1 / total_q * 100:.2f}% ({hits_at_1}/{total_q})")
print(f"Recall@5            : {hits_at_5 / total_q * 100:.2f}% ({hits_at_5}/{total_q})")
print(f"Recall@10           : {hits_at_10 / total_q * 100:.2f}% ({hits_at_10}/{total_q})")
print(f"MRR@10              : {mrr_sum / total_q:.4f}")
print("-" * 72)
print(f"Latensi Rata-rata   : {avg_ms:.3f} ms / kueri")
print(f"Latensi P50 (Median): {p50_ms:.3f} ms / kueri")
print(f"Latensi P95         : {p95_ms:.3f} ms / kueri")
print("=" * 72)

lib.core_sys_close_hybrid_v5(db_handle)
mm_cor.close()
f_cor.close()
mm_off.close()
f_off.close()