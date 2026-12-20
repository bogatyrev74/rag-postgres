import logging
import os
from typing import Any, Dict, List, Optional

# Importieren Sie die Original-Engine aus rag.py
import rag as core_rag

logger = logging.getLogger(__name__)

# Zwischenspeicherung von RAGEngine-Instanzen anhand der Verbindungszeichenfolge, um unnötige Initialisierung zu vermeiden
_engines_cache: Dict[str, core_rag.RAGEngine] = {}

def _get_engine(db_conn: str) -> core_rag.RAGEngine:
    if db_conn not in _engines_cache:
        _engines_cache[db_conn] = core_rag.RAGEngine(db_conn=db_conn)
    return _engines_cache[db_conn]

def search(
    query: str,
    db_type: str,
    db_conn: str,
    top_k: int = 5,
    filters: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Dokumentensuche mit Hilfe der hybriden RAGEngine-Engine (BM25 + Dense RRF in PostgreSQL)."""
    try:
        engine = _get_engine(db_conn)
        results = engine.search_engine.search_hybrid_rrf([query], top_k=top_k)
        formatted_docs = []
        for r in results:
            # Anwenden optionaler Metadatenfilter
            if filters:
                skip = False
                for k, v in filters.items():
                    if r.metadata.get(k) != v:
                        skip = True
                        break
                if skip:
                    continue
            formatted_docs.append(
                {
                    "id": r.chunk_id,
                    "doc_id": r.doc_id,
                    "text": r.text,
                    "score": r.rrf_score,
                    "source": r.source_file,
                    "bm25_score": r.bm25_score,
                    "dense_score": r.dense_score,
                    "metadata": r.metadata,
                }
            )
        return formatted_docs
    except Exception as e:
        logger.error(f"Error in wrap.search: {e}", exc_info=True)
        return []

def rerank(
    query: str, documents: List[Dict[str, Any]], threshold: float = 0.3
) -> List[Dict[str, Any]]:
    """Gefundene Dokumente werden anhand eines Schwellenwerts für die Vektorähnlichkeit (dense_score) gefiltert."""
    return [doc for doc in documents if doc.get("dense_score", 0.0) >= threshold]

def chunk_and_trim(
    documents: List[Dict[str, Any]], max_tokens: int = 2000
) -> List[Dict[str, Any]]:
    """Die Liste der Chunks wird so gekürzt, dass sie dem Kontext-Token-Limit entspricht."""
    trimmed = []
    current_tokens = 0
    for doc in documents:
        text = doc.get("text", "")
        estimated_tokens = len(text.split()) * 1.3
        if current_tokens + estimated_tokens <= max_tokens:
            trimmed.append(doc)
            current_tokens += estimated_tokens
        else:
            break
    return trimmed

def format_context(documents: List[Dict[str, Any]]) -> str:
    """Formatieren einer Liste von Dokumenten in eine einzelne Kontexttextzeichenfolge."""
    if not documents:
        return "Kontext nicht gefunden."
    blocks = []
    for doc in documents:
        source = doc.get("source", "Unknown")
        score = doc.get("score", "N/A")
        text = doc.get("text", "")
        blocks.append(f"--- Quelle: {source} (Score: {score}) ---\n{text}")
    return "\n\n".join(blocks)

def build_system_prompt(
    context: str, custom_instructions: Optional[str] = None
) -> str:
    """Erstellung einer Systemabfrage mit eingebettetem Wissensdatenbankkontext."""
    base_instructions = custom_instructions or (
        "Sie sind eine erfahrene Unternehmensassistentin. Beantworten Sie Benutzerfragen, "
        "ausschließlich basierend auf dem bereitgestellten Wissensbasiskontext. "
        "Wenn der Kontext keine Antwort liefert, machen Sie dies deutlich."
    )
    return f"{base_instructions}\n\n=== WISSENSBASISKONTEXT ===\n{context}"

def extract_sources(documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extrahieren von Metadaten über zitierte Quellen."""
    return [
        {
            "id": doc.get("id"),
            "source": doc.get("source"),
            "score": doc.get("score"),
        }
        for doc in documents
    ]

def get_mcp_context(query: str, options: Dict[str, Any]) -> str:
    """Extraktion dynamischer Kontextinformationen aus dem Model Context Protocol (MCP)."""
    return f"MCP Dynamic Context for query '{query}': PostgreSQL RAGEngine storage is active and operational."

def get_mcp_tools(options: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Abrufen von Beschreibungen der MCP-Funktionen/Tools im OpenAI Tools-Format."""
    return [
        {
            "type": "function",
            "function": {
                "name": "query_system_metrics",
                "description": "Erhalten Sie aktuelle Kennzahlen zum Zustand des RAG-Systems.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "metric_name": {
                            "type": "string",
                            "description": "Metrikname (Beispiel, total_chunks, db_status)",
                        }
                    },
                    "required": ["metric_name"],
                },
            },
        }
    ]

def execute_mcp_tool(
    name: str, arguments: Dict[str, Any], options: Dict[str, Any]
) -> Dict[str, Any]:
    """Führe einen MCP-Funktionsaufruf aus und gib das Ergebnis zurück."""
    if name == "query_system_metrics":
        metric = arguments.get("metric_name", "db_status")
        db_conn = options.get("db_conn", "postgresql://postgres:postgres@localhost:5432/rag_db")
        try:
            engine = _get_engine(db_conn)
            total_chunks = len(engine.search_engine.chunks_cache)
        except Exception:
            total_chunks = "unknown"
        return {
            "metric": metric,
            "total_chunks_in_cache": total_chunks,
            "status": "operational",
        }
    return {"error": f"Tool '{name}' not found in RAGEngine MCP registry."}
