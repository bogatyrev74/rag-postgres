import argparse
import asyncio
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union, cast
import aiohttp
from rank_bm25 import BM25Okapi

try:
    import psycopg2
    import psycopg2.extras
    POSTGRES_AVAILABLE = True
except ImportError:
    POSTGRES_AVAILABLE = False

# --- INTERFACE DATA ---
@dataclass
class TextChunk:
    id: str
    doc_id: str
    source_file: str
    text: str
    lemmas: List[str]
    entities: Dict[str, List[str]]
    vector: Optional[List[float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        if d.get("vector"):
            d["vector_dim"] = len(d["vector"])
            del d["vector"]
        return d

# --- INTERFACE SEARCH ---
@dataclass
class SearchResult:
    chunk_id: str
    doc_id: str
    source_file: str
    text: str
    rrf_score: float
    bm25_score: float
    dense_score: float
    metadata: Dict[str, Any]

# --- DOCUMENT READER ENGINE ---
class DocumentReader:
    """Extrahiert Text und Metadaten aus lokalen Dateien verschiedener Formate."""
    @staticmethod
    def read_file(file_path: Union[str, Path]) -> Dict[str, Any]:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Datei nicht gefunden: {path}")
        ext = path.suffix.lower().replace(".", "")
        content = ""
        meta = {
            "file_name": path.name,
            "file_path": str(path.absolute()),
            "file_size": path.stat().st_size,
            "extension": ext,
        }
        # Textdateien, Markdown und Quellcode
        if ext in ["txt", "md", "json", "log", "py", "csv"]:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        # PDF-Dokumente
        elif ext == "pdf":
            try:
                import pypdf
                reader = pypdf.PdfReader(path)
                pages = [
                    page.extract_text()
                    for page in reader.pages
                    if page.extract_text()
                ]
                content = "\n\n".join(pages)
                meta["num_pages"] = len(reader.pages)
            except ImportError:
                raise ImportError("Zum Lesen von PDFs installieren: pip install pypdf")

        # Microsoft Word
        elif ext == "docx":
            try:
                import docx
                doc = docx.Document(path)
                content = "\n".join(
                    [p.text for p in doc.paragraphs if p.text.strip()]
                )
            except ImportError:
                raise ImportError(
                    "Zum Lesen von DOCX-Dateien installieren: pip install python-docx"
                )
        # HTML
        elif ext in ["html", "htm"]:
            try:
                from bs4 import BeautifulSoup
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    soup = BeautifulSoup(f.read(), "html.parser")
                    for script in soup(["script", "style"]):
                        script.decompose()
                    content = soup.get_text(separator="\n")
            except ImportError:
                raise ImportError(
                    "Um HTML lesen zu können, installieren: pip install beautifulsoup4"
                )
        else:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        return {"content": content, "metadata": meta}

# --- SPACY NLP CORE ENGINE (OPTIMIZED) ---
class SpacyNLPProcessor:
    """Ein eigenständiger NLP-Prozessor auf Basis von spaCy mit optimierter Single-Pass-Verarbeitung."""

    def __init__(self, model_name: str = "de_core_news_lg"):
        try:
            import spacy
            self.nlp = spacy.load(model_name)
        except OSError:
            import spacy.cli
            spacy.cli.download(model_name)
            self.nlp = spacy.load(model_name)

    def analyze_doc(self, text: str):
        """Führt einen einzelnen spaCy-Durchlauf über den Text durch."""
        return self.nlp(text)

    def extract_features_from_doc(self, doc) -> Dict[str, Any]:
        """Extrahiert Lemmata und Entitäten aus einem einzelnen spaCy-Dokument ohne erneutes Parsen."""
        lemmas = [
            token.lemma_
            for token in doc
            if not token.is_stop
            and not token.is_punct
            and not token.is_space
            and len(token.lemma_) > 1
        ]
        entities: Dict[str, List[str]] = {}
        for ent in doc.ents:
            label = ent.label_
            if label not in entities:
                entities[label] = []
            if ent.text not in entities[label]:
                entities[label].append(ent.text)
        return {"lemmas": lemmas, "entities": entities}

    def lemmatize_query(self, text: str) -> List[str]:
        doc = self.nlp(text.lower())
        return [
            token.lemma_
            for token in doc
            if not token.is_stop
            and not token.is_punct
            and not token.is_space
            and len(token.lemma_) > 1
        ]

# --- SEMANTIC SPACY CHUNKER ---
class SemanticSpacyChunker:
    """Ein Chunker, der Satzgrenzen respektiert und optimiertes Single-Pass-spaCy verwendet."""

    def __init__(
        self,
        nlp_processor: SpacyNLPProcessor,
        max_chunk_size: int = 512,
        overlap_sents: int = 1,
    ):
        self.nlp = nlp_processor
        self.max_chunk_size = max_chunk_size
        self.overlap_sents = overlap_sents

    def chunk_document(
        self,
        text: str,
        doc_id: str,
        source_file: str,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> List[TextChunk]:
        full_doc = self.nlp.analyze_doc(text)
        sentences = [
            sent for sent in full_doc.sents if len(sent.text.strip()) > 0
        ]
        chunks: List[TextChunk] = []
        current_sent_objs = []
        current_len = 0
        chunk_idx = 0
        for sent in sentences:
            sent_text = sent.text.strip()
            sent_len = len(sent_text)
            if current_len + sent_len > self.max_chunk_size and current_sent_objs:
                chunk_text = " ".join([s.text.strip() for s in current_sent_objs])
                chunk_doc = self.nlp.analyze_doc(chunk_text)
                features = self.nlp.extract_features_from_doc(chunk_doc)
                meta = {"chunk_index": chunk_idx}
                if extra_meta:
                    meta.update(extra_meta)
                chunks.append(
                    TextChunk(
                        id=f"{doc_id}_c{chunk_idx}",
                        doc_id=doc_id,
                        source_file=source_file,
                        text=chunk_text,
                        lemmas=features["lemmas"],
                        entities=features["entities"],
                        metadata=meta,
                    )
                )
                chunk_idx += 1
                current_sent_objs = (
                    current_sent_objs[-self.overlap_sents :]
                    if self.overlap_sents > 0
                    else []
                )
                current_len = sum(len(s.text.strip()) for s in current_sent_objs)
            current_sent_objs.append(sent)
            current_len += sent_len
        if current_sent_objs:
            chunk_text = " ".join([s.text.strip() for s in current_sent_objs])
            chunk_doc = self.nlp.analyze_doc(chunk_text)
            features = self.nlp.extract_features_from_doc(chunk_doc)
            meta = {"chunk_index": chunk_idx}
            if extra_meta:
                meta.update(extra_meta)
            chunks.append(
                TextChunk(
                    id=f"{doc_id}_c{chunk_idx}",
                    doc_id=doc_id,
                    source_file=source_file,
                    text=chunk_text,
                    lemmas=features["lemmas"],
                    entities=features["entities"],
                    metadata=meta,
                )
            )
        return chunks

# --- MICRO-LLM QUERY REWRITER (STRICT VLLM ENGINE) ---
class QueryRewriter:
    """Generierung von Suchoptionen über vLLM (OpenAI API-kompatibel)."""

    def __init__(
        self,
        endpoint_url: Optional[str] = None,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    ):
        self.endpoint_url = endpoint_url
        self.model_name = model_name

    async def rewrite(self, original_query: str) -> List[str]:
        if not self.endpoint_url:
            return [original_query]
        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Du bist das RAG SEO-Modul. "
                        "Wandeln Sie Ihre Suchanfrage in zwei alternative Schlüsselbegriffe um. "
                        'Bitte antworten Sie NUR mit einem JSON-Objekt im folgenden Format: {"queries": ["formulation 1", "formulation 2"]}'
                    ),
                },
                {"role": "user", "content": original_query},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.3,
            "max_tokens": 150,
        }
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self.endpoint_url, json=payload, timeout=3.0
                ) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        raw_content = data["choices"][0]["message"]["content"]
                        parsed = json.loads(raw_content)
                        queries = (
                            parsed.get("queries", [])
                            if isinstance(parsed, dict)
                            else parsed
                        )
                        if isinstance(queries, list) and len(queries) > 0:
                            return list(
                                dict.fromkeys(
                                    [original_query] + [str(q) for q in queries]
                                )
                            )
        except Exception:
            pass
        return [original_query]

# --- DENSE EMBEDDER ENGINE ---
class LocalDenseEmbedder:
    """Textvektorisierung mittels Satztransformatoren (Fallback: Hash-Vektorisierer)."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self.dim = self.model.get_embedding_dimension()
            self.use_st = True
        except (ImportError, OSError, ValueError):
            self.use_st = False
            self.dim = 384

    def embed(self, text: str) -> List[float]:
        if self.use_st:
            return self.model.encode(text, normalize_embeddings=True).tolist()
        import hashlib
        words = text.lower().split()
        vec = [0.0] * self.dim
        for w in words:
            idx = int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        if self.use_st:
            embeddings = self.model.encode(
                texts, normalize_embeddings=True, show_progress_bar=False
            )
            return [e.tolist() for e in embeddings]
        return [self.embed(t) for t in texts]

# --- POSTGRESQL STORAGE BACKEND ---
class StorageBackend:

    def __init__(self, connection_str: str, vector_dim: int = 384):
        if not POSTGRES_AVAILABLE:
            raise ImportError(
                "psycopg2-binary is missing. Install via: pip install psycopg2-binary"
            )
        self.connection_str = connection_str
        self.vector_dim = vector_dim
        self._init_backend()

    def _init_backend(self):
        with psycopg2.connect(self.connection_str) as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS rag_chunks (
                        id VARCHAR(255) PRIMARY KEY,
                        doc_id VARCHAR(255),
                        source_file VARCHAR(512),
                        text TEXT,
                        lemmas JSONB,
                        entities JSONB,
                        metadata JSONB,
                        vector vector({self.vector_dim})
                    );
                """
                )
                # Optimierung der Vektorsuche mittels Kosinusdistanz unter Verwendung des HNSW-Index
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_rag_chunks_vector
                    ON rag_chunks USING hnsw (vector vector_cosine_ops);
                """
                )
            conn.commit()

    def save_chunk(self, chunk: TextChunk):
        self.save_chunks_batch([chunk])

    def save_chunks_batch(self, chunks: List[TextChunk]):
        if not chunks:
            return

        with psycopg2.connect(self.connection_str) as conn:
            with conn.cursor() as cur:
                psycopg2.extras.execute_values(
                    cur,
                    """
                    INSERT INTO rag_chunks (id, doc_id, source_file, text, lemmas, entities, metadata, vector)
                    VALUES %s
                    ON CONFLICT (id) DO UPDATE SET
                        text = EXCLUDED.text, lemmas = EXCLUDED.lemmas,
                        entities = EXCLUDED.entities, metadata = EXCLUDED.metadata, vector = EXCLUDED.vector;
                    """,
                    [
                        (
                            c.id,
                            c.doc_id,
                            c.source_file,
                            c.text,
                            json.dumps(c.lemmas, ensure_ascii=False),
                            json.dumps(c.entities, ensure_ascii=False),
                            json.dumps(c.metadata, ensure_ascii=False),
                            c.vector,
                        )
                        for c in chunks
                    ],
                )
            conn.commit()

    def fetch_all(self) -> List[TextChunk]:
        chunks = []
        with psycopg2.connect(self.connection_str) as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
                cur.execute(
                    "SELECT id, doc_id, source_file, text, lemmas, entities, metadata, vector FROM rag_chunks;"
                )
                for r in cur.fetchall():
                    vec = (
                        [float(x) for x in r["vector"].strip("[]").split(",")]
                        if r["vector"]
                        else None
                    )
                    chunks.append(
                        TextChunk(
                            id=r["id"],
                            doc_id=r["doc_id"],
                            source_file=r["source_file"],
                            text=r["text"],
                            lemmas=(
                                r["lemmas"]
                                if isinstance(r["lemmas"], list)
                                else json.loads(r["lemmas"])
                            ),
                            entities=(
                                r["entities"]
                                if isinstance(r["entities"], dict)
                                else json.loads(r["entities"])
                            ),
                            metadata=(
                                r["metadata"]
                                if isinstance(r["metadata"], dict)
                                else json.loads(r["metadata"])
                            ),
                            vector=vec,
                        )
                    )
        return chunks

    def search_dense(
        self, query_vec: List[float], top_k: int = 5
    ) -> List[tuple[str, float]]:
        vec_str = f"[{','.join(map(str, query_vec))}]"
        with psycopg2.connect(self.connection_str) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, 1 - (vector <=> %s::vector) AS similarity
                    FROM rag_chunks ORDER BY vector <=> %s::vector ASC LIMIT %s;
                """,
                    (vec_str, vec_str, top_k),
                )
                return [(r[0], float(r[1])) for r in cur.fetchall()]

# --- SEARCH ENGINE (BM25 + DENSE + RRF FUSION) ---
class HybridSearchEngine:
    def __init__(
        self,
        nlp_processor: SpacyNLPProcessor,
        embedder: LocalDenseEmbedder,
        storage: StorageBackend,
    ):
        self.nlp = nlp_processor
        self.embedder = embedder
        self.storage = storage
        self.chunks_cache: Dict[str, TextChunk] = {}
        self.bm25: Optional[BM25Okapi] = None
        self.chunk_ids_order: List[str] = []
        self.reload_index()

    def reload_index(self):
        chunks = self.storage.fetch_all()
        self.chunks_cache = {c.id: c for c in chunks}
        self.chunk_ids_order = list(self.chunks_cache.keys())
        corpus_lemmas = [c.lemmas for c in chunks]
        if corpus_lemmas:
            self.bm25 = BM25Okapi(corpus_lemmas)

    def search_sparse_only(
        self, query: str, top_k: int = 5
    ) -> List[Dict[str, Any]]:
        if not self.bm25:
            return []
        q_lemmas = self.nlp.lemmatize_query(query)
        scores = self.bm25.get_scores(q_lemmas)
        ranked = sorted(
            zip(self.chunk_ids_order, scores), key=lambda x: x[1], reverse=True
        )[:top_k]
        return [
            {
                "chunk_id": cid,
                "bm25_score": round(float(s), 4),
                "text": self.chunks_cache[cid].text,
            }
            for cid, s in ranked
        ]

    def search_dense_only(
        self, query: str, top_k: int = 5
    ) -> List[Dict[str, Any]]:
        q_vec = self.embedder.embed(query)
        results = self.storage.search_dense(q_vec, top_k=top_k)
        return [
            {
                "chunk_id": cid,
                "dense_score": round(float(s), 4),
                "text": self.chunks_cache[cid].text,
            }
            for cid, s in results
        ]

    def search_hybrid_rrf(
        self, queries: List[str], top_k: int = 5, rrf_k: int = 60
    ) -> List[SearchResult]:
        if not self.chunks_cache or not self.bm25:
            return []
        rrf_scores: Dict[str, float] = {cid: 0.0 for cid in self.chunks_cache}
        bm25_best: Dict[str, float] = {cid: 0.0 for cid in self.chunks_cache}
        dense_best: Dict[str, float] = {cid: 0.0 for cid in self.chunks_cache}
        candidate_depth = max(top_k * 5, 50)
        for q in queries:
            q_lemmas = self.nlp.lemmatize_query(q)
            q_vec = self.embedder.embed(q)
            # 1. BM25 Sparse Search
            bm25_raw = (
                self.bm25.get_scores(q_lemmas)
                if q_lemmas
                else [0.0] * len(self.chunk_ids_order)
            )
            bm25_ranked = sorted(
                zip(self.chunk_ids_order, bm25_raw),
                key=lambda x: x[1],
                reverse=True,
            )[:candidate_depth]
            for rank, (cid, score) in enumerate(bm25_ranked):
                rrf_scores[cid] += 1.0 / (rrf_k + rank + 1)
                bm25_best[cid] = max(bm25_best[cid], float(score))
            # 2. PostgreSQL Vector Search
            dense_ranked = self.storage.search_dense(
                q_vec, top_k=candidate_depth
            )
            for rank, (cid, score) in enumerate(dense_ranked):
                rrf_scores[cid] += 1.0 / (rrf_k + rank + 1)
                dense_best[cid] = max(dense_best[cid], float(score))
        sorted_rrf = sorted(
            rrf_scores.items(), key=lambda x: x[1], reverse=True
        )[:top_k]
        output = []
        for cid, score in sorted_rrf:
            if score == 0.0:
                continue
            c = self.chunks_cache[cid]
            output.append(
                SearchResult(
                    chunk_id=c.id,
                    doc_id=c.doc_id,
                    source_file=c.source_file,
                    text=c.text,
                    rrf_score=round(score, 5),
                    bm25_score=round(bm25_best[cid], 4),
                    dense_score=round(dense_best[cid], 4),
                    metadata={**c.metadata, "entities": c.entities},
                )
            )
        return output

# --- FACADE SYSTEM MANAGER & DIRECTORY SCANNER ---
class RAGEngine:

    def __init__(
        self,
        db_conn: str,
        spacy_model: str = "de_core_news_lg",
        vllm_url: Optional[str] = None,
        max_workers: int = 4,
    ):
        self.nlp = SpacyNLPProcessor(model_name=spacy_model)
        self.chunker = SemanticSpacyChunker(self.nlp)
        self.embedder = LocalDenseEmbedder()
        self.rewriter = QueryRewriter(endpoint_url=vllm_url)
        self.storage = StorageBackend(
            connection_str=db_conn, vector_dim=self.embedder.dim
        )
        self.search_engine = HybridSearchEngine(
            self.nlp, self.embedder, self.storage
        )
        self.max_workers = max_workers
        self.pool = ThreadPoolExecutor(max_workers=max_workers)

    def ingest_file(
        self, file_path: str, max_chunk_size: int = 512
    ) -> Dict[str, Any]:
        """Dokumentenanalyse mittels DocumentReader und Vektorisierung in PostgreSQL."""
        doc_data = DocumentReader.read_file(file_path)
        content = doc_data["content"]
        file_meta = doc_data["metadata"]
        if not content.strip():
            return {
                "file": file_path,
                "chunks_created": 0,
                "status": "skipped_empty",
            }
        self.chunker.max_chunk_size = max_chunk_size
        doc_id = file_meta["file_name"]
        chunks = self.chunker.chunk_document(
            content, doc_id=doc_id, source_file=file_path, extra_meta=file_meta
        )
        texts = [c.text for c in chunks]
        vectors = self.embedder.embed_batch(texts)
        for chunk, vec in zip(chunks, vectors):
            chunk.vector = vec
        self.storage.save_chunks_batch(chunks)
        return {
            "file": file_path,
            "chunks_created": len(chunks),
            "storage_backend": "POSTGRESQL",
            "metadata": file_meta,
        }

    async def ingest_file_async(
        self, file_path: str, max_chunk_size: int = 512
    ) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self.pool, self.ingest_file, file_path, max_chunk_size
        )

    def ingest_directory(
        self,
        dir_path: str,
        extensions: Optional[Set[str]] = None,
        max_chunk_size: int = 512,
    ) -> Dict[str, Any]:
        if extensions is None:
            extensions = {
                ".txt",
                ".md",
                ".json",
                ".log",
                ".py",
                ".csv",
                ".pdf",
                ".docx",
                ".html",
                ".htm",
            }
        root = Path(dir_path)
        if not root.exists() or not root.is_dir():
            raise NotADirectoryError(
                f"Das Verzeichnis {dir_path} existiert nicht oder ist kein Ordner."
            )
        files_to_process = [
            str(path)
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in extensions
        ]
        file_summary = []
        processed_files = 0
        total_chunks = 0
        futures = {
            self.pool.submit(self.ingest_file, fp, max_chunk_size): fp
            for fp in files_to_process
        }
        for future in futures:
            try:
                res = future.result()
                processed_files += 1
                total_chunks += res.get("chunks_created", 0)
                file_summary.append(res)
            except Exception as e:
                fp = futures[future]
                file_summary.append(
                    {"file": fp, "error": str(e), "chunks_created": 0}
                )
        self.search_engine.reload_index()
        return {
            "directory": str(root.absolute()),
            "processed_files_count": processed_files,
            "total_chunks_created": total_chunks,
            "total_chunks_in_db": len(self.search_engine.chunks_cache),
            "storage_backend": "POSTGRESQL",
            "files": file_summary,
        }

    async def ingest_directory_async(
        self,
        dir_path: str,
        extensions: Optional[Set[str]] = None,
        max_chunk_size: int = 512,
    ) -> Dict[str, Any]:
        if extensions is None:
            extensions = {
                ".txt",
                ".md",
                ".json",
                ".log",
                ".py",
                ".csv",
                ".pdf",
                ".docx",
                ".html",
                ".htm",
            }
        root = Path(dir_path)
        if not root.exists() or not root.is_dir():
            raise NotADirectoryError(
                f"Das Verzeichnis {dir_path} existiert nicht oder ist kein Ordner."
            )
        files_to_process = [
            str(path)
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in extensions
        ]
        loop = asyncio.get_running_loop()
        tasks = [
            loop.run_in_executor(
                self.pool, self.ingest_file, fp, max_chunk_size
            )
            for fp in files_to_process
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        file_summary = []
        processed_files = 0
        total_chunks = 0
        for fp, res in zip(files_to_process, results):
            if isinstance(res, BaseException):
                file_summary.append(
                    {"file": fp, "error": str(res), "chunks_created": 0}
                )
            else:
                res_dict = cast(Dict[str, Any], res)
                processed_files += 1
                total_chunks += res_dict.get("chunks_created", 0)
                file_summary.append(res_dict)
        self.search_engine.reload_index()
        return {
            "directory": str(root.absolute()),
            "processed_files_count": processed_files,
            "total_chunks_created": total_chunks,
            "total_chunks_in_db": len(self.search_engine.chunks_cache),
            "storage_backend": "POSTGRESQL",
            "files": file_summary,
        }

# --- CLI INTERFACE ---
def main():
    parser = argparse.ArgumentParser(
        description="RAGEngine PostgreSQL Architecture"
    )
    parser.add_argument(
        "--db-conn",
        type=str,
        default=os.getenv(
            "POSTGRES_CONN_STR",
            "postgresql://postgres:postgres@localhost:5432/rag_db",
        ),
        help="PostgreSQL Connection String",
    )
    parser.add_argument(
        "--spacy-model", type=str, default="de_core_news_lg"
    )
    parser.add_argument(
        "--vllm-url",
        type=str,
        default=None,
        help="vLLM Chat Completions URL (e.g. http://localhost:8000/v1/chat/completions)",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="ThreadPoolExecutor worker threads count",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    # NLP Commands
    chunk_p = subparsers.add_parser(
        "chunk", help="[Chunker] Test semantic chunking"
    )
    chunk_p.add_argument("--text", type=str, required=True)
    chunk_p.add_argument("--max-size", type=int, default=200)
    rw_p = subparsers.add_parser(
        "rewrite", help="[vLLM] Test query expansion"
    )
    rw_p.add_argument("--query", type=str, required=True)
    # Search Commands
    ss_p = subparsers.add_parser(
        "search-sparse", help="[Search] BM25-only search"
    )
    ss_p.add_argument("--query", type=str, required=True)
    ss_p.add_argument("--top-k", type=int, default=3)
    sd_p = subparsers.add_parser(
        "search-dense", help="[Search] Dense vector search in PostgreSQL"
    )
    sd_p.add_argument("--query", type=str, required=True)
    sd_p.add_argument("--top-k", type=int, default=3)
    sh_p = subparsers.add_parser(
        "search-hybrid",
        help="[Facade Search] Full RRF Hybrid Search (BM25 + PG Vector)",
    )
    sh_p.add_argument("--query", type=str, required=True)
    sh_p.add_argument("--top-k", type=int, default=3)
    # Ingestion Commands
    ing_f = subparsers.add_parser(
        "ingest-file", help="[Storage] Index single file into PostgreSQL"
    )
    ing_f.add_argument("--file", type=str, required=True)
    ing_d = subparsers.add_parser(
        "ingest-dir",
        help="[Storage] Recursively scan and index directory into PostgreSQL",
    )
    ing_d.add_argument("--dir", type=str, required=True)
    ing_d.add_argument(
        "--exts",
        type=str,
        default=".txt,.md,.json,.log,.py,.csv,.pdf,.docx,.html,.htm",
        help="Comma-separated file extensions",
    )
    subparsers.add_parser("mcp", help="[MCP] Launch FastMCP server")
    args = parser.parse_args()
    engine = RAGEngine(
        db_conn=args.db_conn,
        spacy_model=args.spacy_model,
        vllm_url=args.vllm_url,
        max_workers=args.max_workers,
    )
    if args.command == "chunk":
        engine.chunker.max_chunk_size = args.max_size
        chunks = engine.chunker.chunk_document(
            args.text, doc_id="cli_test", source_file="stdin"
        )
        print(
            json.dumps(
                [c.to_dict() for c in chunks], ensure_ascii=False, indent=2
            )
        )
    elif args.command == "rewrite":
        rewritten = asyncio.run(engine.rewriter.rewrite(args.query))
        print(
            json.dumps(
                {"expanded_queries": rewritten}, ensure_ascii=False, indent=2
            )
        )
    elif args.command == "search-sparse":
        res = engine.search_engine.search_sparse_only(
            args.query, top_k=args.top_k
        )
        print(
            json.dumps(
                {"type": "BM25-Sparse", "results": res},
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "search-dense":
        res = engine.search_engine.search_dense_only(
            args.query, top_k=args.top_k
        )
        print(
            json.dumps(
                {"type": "Dense-Vector (POSTGRESQL)", "results": res},
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "search-hybrid":
        queries = asyncio.run(engine.rewriter.rewrite(args.query))
        results = engine.search_engine.search_hybrid_rrf(
            queries, top_k=args.top_k
        )
        print(
            json.dumps(
                {
                    "expanded_queries": queries,
                    "backend": "POSTGRESQL",
                    "results": [asdict(cast(Any, r)) for r in results],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "ingest-file":
        info = asyncio.run(engine.ingest_file_async(args.file))
        engine.search_engine.reload_index()
        print(
            json.dumps(
                {"status": "success", "info": info},
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "ingest-dir":
        x_set = {f".{ext.strip().lstrip('.')}" for ext in args.exts.split(",")}
        info = asyncio.run(
            engine.ingest_directory_async(args.dir, extensions=x_set)
        )
        print(
            json.dumps(
                {"status": "success", "info": info},
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "mcp":
        try:
            from mcp.server.fastmcp import FastMCP
        except ImportError:
            try:
                from fastmcp import FastMCP
            except ImportError:
                print("FastMCP is missing. Install via: pip install fastmcp")
                return
        mcp = FastMCP("RAGEngine PostgreSQL Service")
        @mcp.tool()

        async def query_rag(query: str) -> str:
            q_list = await engine.rewriter.rewrite(query)
            res_ = engine.search_engine.search_hybrid_rrf(q_list, top_k=3)
            if not res_:
                return "Keine Treffer gefunden."
            return "\n\n".join(
                [
                    f"[{r.source_file} | RRF: {r.rrf_score}]\n{r.text}"
                    for r in res_
                ]
            )

        mcp.run()

if __name__ == "__main__":
    main()
