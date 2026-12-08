from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

GUIDE_PATH = Path(__file__).resolve().parent / "data" / "sleep_hygiene_guide.txt"

_CHUNKS: list[str] = []
_VECTORIZER = None
_MATRIX = None


def _load_knowledge_base() -> None:
    global _CHUNKS, _VECTORIZER, _MATRIX
    if _CHUNKS:
        return

    if not GUIDE_PATH.exists():
        raise FileNotFoundError(f"Dokumen panduan RAG tidak ditemukan di: {GUIDE_PATH}")

    raw_text = GUIDE_PATH.read_text(encoding="utf-8").strip()
    _CHUNKS = [chunk.strip() for chunk in raw_text.split("\n\n") if chunk.strip()]
    _VECTORIZER = TfidfVectorizer()
    _MATRIX = _VECTORIZER.fit_transform(_CHUNKS)


def retrieve_sleep_guide(query: str, top_k: int = 2) -> list[str]:
    """Mengambil potongan panduan sleep hygiene paling relevan berdasarkan query."""
    _load_knowledge_base()
    query_vec = _VECTORIZER.transform([query])
    scores = cosine_similarity(query_vec, _MATRIX).flatten()
    ranked_indices = scores.argsort()[::-1][:top_k]
    return [_CHUNKS[idx] for idx in ranked_indices if scores[idx] > 0] or _CHUNKS[:1]