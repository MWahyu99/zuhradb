from zuhradb_client import ZuhraClient

db = ZuhraClient(url="http://127.0.0.1:8080", api_key="rahasia-klien-2026")

# 1. Masukkan dokumen + metadata
db.upsert("arsip_sop", [
    {
        "id": "sop-001",
        "text": "Prosedur kalibrasi sensor curah hujan otomatis dan telemetri GSM lapangan",
        "metadata": {"divisi": "Hidrologi", "tahun": 2026}
    },
    {
        "id": "sop-002",
        "text": "Standar audit anggaran pengadaan perangkat keras server lokal",
        "metadata": {"divisi": "Keuangan", "tahun": 2026}
    }
])

# 2. Cari dengan filter metadata
hasil = db.search(
    collection="arsip_sop",
    query="kalibrasi sensor hujan telemetri",
    top_k=5,
    filter={"divisi": "Hidrologi"}
)

for item in hasil:
    print(f"[{item['score']:.2f}] {item['id']}: {item['text']}")