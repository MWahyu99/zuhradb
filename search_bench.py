import ctypes
import mmap
import os
import struct
import time

lib = ctypes.CDLL("./zuhri_engine.dll")

BITMASK_U64_LEN = 8
BYTES_PER_VEC = BITMASK_U64_LEN * 8  # 64 byte (512-bit)

lib.core_sys_encode_phase_bitmask_512.argtypes = [
    ctypes.c_char_p,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_uint64),
]
lib.core_sys_encode_phase_bitmask_512.restype = None

lib.core_sys_open_bitmask_db.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
lib.core_sys_open_bitmask_db.restype = ctypes.c_void_p

lib.core_sys_close_bitmask_db.argtypes = [ctypes.c_void_p]
lib.core_sys_close_bitmask_db.restype = None

lib.core_sys_search_bitmask_handle.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_uint32),
]
lib.core_sys_search_bitmask_handle.restype = ctypes.c_size_t

VEC_FILE = "vectors.zuhut"
OFF_FILE = "offsets.bin"
COR_FILE = "corpus.bin"

vec_size = os.path.getsize(VEC_FILE)
num_docs = vec_size // BYTES_PER_VEC
db_path_bytes = VEC_FILE.encode("utf-8")

db_handle = lib.core_sys_open_bitmask_db(db_path_bytes, len(db_path_bytes))
if not db_handle:
    raise RuntimeError("Gagal membuka vectors.zuhut via core_sys_open_bitmask_db")

f_off = open(OFF_FILE, "rb")
mm_off = mmap.mmap(f_off.fileno(), 0, access=mmap.ACCESS_READ)
f_cor = open(COR_FILE, "rb")


def get_doc_text(doc_id: int) -> str:
    pos = doc_id * 16
    offset, length = struct.unpack("<QQ", mm_off[pos : pos + 16])
    f_cor.seek(offset)
    return f_cor.read(length).decode("utf-8", errors="replace")


def search(query: str, k: int = 5):
    q_bytes = query.encode("utf-8")
    q_bits = (ctypes.c_uint64 * BITMASK_U64_LEN)()
    out_ids = (ctypes.c_int64 * k)()
    out_dists = (ctypes.c_uint32 * k)()

    t0 = time.perf_counter_ns()
    lib.core_sys_encode_phase_bitmask_512(q_bytes, len(q_bytes), q_bits)
    n_found = lib.core_sys_search_bitmask_handle(
        db_handle,
        q_bits,
        k,
        out_ids,
        out_dists,
    )
    elapsed_us = (time.perf_counter_ns() - t0) / 1_000.0

    print(
        f"\nQuery: '{query}' | Latency: {elapsed_us:.2f} µs ({elapsed_us / 1000:.3f} ms) "
        f"across {num_docs:,} docs"
    )
    for rank in range(n_found):
        doc_id = out_ids[rank]
        dist = out_dists[rank]
        similarity = (1.0 - (dist / 512.0)) * 100.0
        snippet = get_doc_text(doc_id)[:180].replace("\n", " ")
        print(f"  [{rank + 1}] ID={doc_id} | Sim={similarity:.1f}% (Dist={dist}) | {snippet}...")


if __name__ == "__main__":
    search("warmup query", k=1)

    print("\n" + "=" * 80)
    print("BENCHMARK PENCARIAN ZERO-COPY ZUHUT ENGINE (ENGINE 11 v2)")
    print("=" * 80)

    queries = [
        "what causes chronic headache and high blood pressure",
        "how does solar panel charge controller prevent battery overcharge",
        "symptoms of kidney failure in elderly patients",
        "difference between tcp and udp protocol in networking",
    ]

    for q in queries:
        search(q, k=5)

    lib.core_sys_close_bitmask_db(db_handle)
    mm_off.close()
    f_off.close()
    f_cor.close()