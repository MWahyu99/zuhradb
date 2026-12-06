import json
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional


class ZuhraDBError(Exception):
    """Exception standar untuk kesalahan operasi ZuhraDB."""
    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        super().__init__(f"[ZuhraDB HTTP {status_code}] {message}")


class ZuhraClient:
    """
    Klien Python resmi untuk ZuhraDB Server (Zero-Dependency).
    """

    def __init__(
        self,
        url: str = "http://127.0.0.1:8080",
        api_key: Optional[str] = None,
        timeout: float = 30.0,
    ):
        self.base_url = url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        full_url = f"{self.base_url}{path}"
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(full_url, data=data, headers=headers, method=method)

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            try:
                msg = json.loads(err_body).get("error", err_body)
            except Exception:
                msg = err_body
            raise ZuhraDBError(e.code, msg) from None
        except urllib.error.URLError as e:
            raise ZuhraDBError(0, f"Gagal terhubung ke server ZuhraDB: {e.reason}") from None

    def health(self) -> Dict[str, Any]:
        """Memeriksa status kesehatan server dan daftar collection aktif."""
        return self._request("GET", "/v1/health")

    def stats(self, collection: str) -> Dict[str, Any]:
        """Mengambil statistik jumlah dokumen aktif dan slot memori collection."""
        return self._request("GET", f"/v1/collections/{collection}/stats")

    def upsert(
        self,
        collection: str,
        docs: List[Dict[str, Any]],
        fsync: bool = True,
    ) -> Dict[str, Any]:
        """
        Menambah atau memperbarui dokumen secara real-time.
        Format setiap item docs: {"id": str, "text": str, "metadata": dict (opsional)}
        """
        return self._request(
            "POST",
            f"/v1/collections/{collection}/docs",
            {"docs": docs, "fsync": fsync},
        )

    def delete(self, collection: str, doc_id: str) -> Dict[str, Any]:
        """Menghapus dokumen secara instan (soft-delete) berdasarkan ID."""
        return self._request("DELETE", f"/v1/collections/{collection}/docs/{doc_id}")

    def search(
        self,
        collection: str,
        query: str,
        top_k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Mencari dokumen paling relevan dengan dukungan pre-filter metadata JSON.
        Mengembalikan daftar hasil berisi: id, score, text, dan metadata.
        """
        payload: Dict[str, Any] = {"query": query, "top_k": top_k}
        if filter is not None:
            payload["filter"] = filter

        res = self._request("POST", f"/v1/collections/{collection}/search", payload)
        return res.get("results", [])

    def compact(self, collection: str) -> Dict[str, Any]:
        """Memadatkan ulang file WAL dan membersihkan slot dokumen terhapus."""
        return self._request("POST", f"/v1/collections/{collection}/compact")