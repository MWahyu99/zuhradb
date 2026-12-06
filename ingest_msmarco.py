import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import ctypes
import time
import struct
from datasets import load_dataset

# 1. Muat ZUHUT / Zuhri Engine DLL
lib = ctypes.CDLL("./zuhri_engine.dll")

# Signature Engine 11 di lib.rs:
# pub extern "C" fn core_sys_encode_phase_bitmask_512(text_ptr: *const u8, text_len: usize, out_bits: *mut u64)
lib.core_sys_encode_phase_bitmask_512.argtypes = [
    ctypes.c_char_p,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_uint64),
]
lib.core_sys_encode_phase_bitmask_512.restype = None

BITMASK_U64_LEN = 8  # 8 * 64-bit = 512 bit (64 byte per dokumen)
TARGET_DOCS = 1_000_000  # Mulai dengan 1 juta dokumen

print(f"Memulai streaming MS MARCO untuk {TARGET_DOCS:,} dokumen...")
dataset = load_dataset("microsoft/ms_marco", "v2.1", split="train", streaming=True)

bit_buffer = (ctypes.c_uint64 * BITMASK_U64_LEN)()
current_offset = 0
count = 0
start_time = time.perf_counter()

with open("vectors.zuhut", "wb") as f_vec, \
     open("offsets.bin", "wb") as f_off, \
     open("corpus.bin", "wb") as f_cor:

    for row in dataset:
        passages = row.get("passages", {}).get("passage_text", [])
        for text in passages:
            raw_bytes = text.encode("utf-8")
            text_len = len(raw_bytes)
            if text_len == 0:
                continue

            # Panggil Engine 11 ZUHUT untuk proyeksi fase 2π -> bitmask 512-bit
            lib.core_sys_encode_phase_bitmask_512(raw_bytes, text_len, bit_buffer)

            # Tulis 64-byte bitmask ke vectors.zuhut
            f_vec.write(bytes(bit_buffer))

            # Tulis posisi byte (offset, length) ke offsets.bin
            f_off.write(struct.pack("<QQ", current_offset, text_len))

            # Tulis teks asli ke corpus.bin
            f_cor.write(raw_bytes)
            current_offset += text_len

            count += 1
            if count % 100_000 == 0:
                elapsed = time.perf_counter() - start_time
                print(f"Indexed: {count:,} docs | Speed: {count / elapsed:,.0f} docs/sec")

            if count >= TARGET_DOCS:
                break
        if count >= TARGET_DOCS:
            break

total_time = time.perf_counter() - start_time
print(f"\nSelesai! {count:,} dokumen diindeks dalam {total_time:.2f} detik ({count / total_time:,.0f} docs/sec).")