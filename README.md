# RAG with PostgreSQL only

**Full article (German): [bogatyrev.de/rag.html](https://bogatyrev.de/rag.html)**

A RAG system that needs only PostgreSQL as storage: BM25 and vector search (pgvector, HNSW), combined with
Reciprocal Rank Fusion. It reads TXT, MD, JSON, CSV, PDF, DOCX, HTML and source code.

- `rag.py`: engine and command line, optionally an MCP server
- `app.py`: HTTP API in the style of OpenAI (`/v1/chat/completions`), `wrap.py` connects both
- `deploy/`: systemd, nginx, logrotate

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download de_core_news_lg
export POSTGRES_CONN_STR="postgresql://rag_user:PASSWORD@localhost:5432/rag_db"

python rag.py ingest-file --file manual.pdf
python rag.py ingest-dir --dir ./docs --exts ".md,.txt"
python rag.py search-hybrid --query "How do I ...?"

OPENAI_API_KEY=... DB_CONN="$POSTGRES_CONN_STR" gunicorn --bind 127.0.0.1:8000 app:app
```

The database needs `CREATE EXTENSION vector;`. The spaCy model is for German (`--spacy-model`). Optionally a small
model on vLLM rewrites the question (`--vllm-url`).

**The API has no login** and uses your OpenAI key: do not make it public without authentication. The BM25 index is
kept in memory and is loaded at the start, so restart the API after adding documents.

Tested with PostgreSQL and pgvector: indexing text files, hybrid search and the API with a simulated language model. Not
tested: vLLM, the MCP server and the files in `deploy/`.

## License

[MIT](LICENSE) · Alexander Bogatyrev · [bogatyrev.de](https://bogatyrev.de)
