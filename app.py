import json
import logging
import os
import requests
from flask import Flask, Response, jsonify, request, stream_with_context
from openai import OpenAI
import wrap as rag

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY environment variable is required")

client = OpenAI(api_key=OPENAI_API_KEY)

DEFAULT_DB_TYPE = os.getenv("DB_TYPE")
DEFAULT_DB_CONN = os.getenv("DB_CONN")
DEFAULT_LLM_URL = os.getenv("LLM_URL")
MAX_TOOL_ITERATIONS = 5

def extract_user_query(messages: list[dict]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            elif isinstance(content, list):
                return " ".join([
                    part.get("text", "") for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ])
    return ""

@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({"status": "ok"}), 200

@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    payload = request.get_json() or {}
    messages = payload.get("messages", [])
    model = payload.get("model", "gpt-4o-mini")
    temperature = payload.get("temperature", 0.2)
    stream = payload.get("stream", False)
    # Verbindungsdaten kommen nur vom Server, nie aus der Anfrage
    rag_opts = {**payload.get("rag_options", {}), "db_conn": DEFAULT_DB_CONN}
    db_type = DEFAULT_DB_TYPE
    db_conn = DEFAULT_DB_CONN
    llm_url = DEFAULT_LLM_URL
    top_k = rag_opts.get("top_k", 5)
    score_threshold = rag_opts.get("score_threshold", 0.3)
    max_context_tokens = rag_opts.get("max_context_tokens", 2000)
    filters = rag_opts.get("filters", {})
    system_instructions = rag_opts.get("system_instructions", None)
    enable_query_rewrite = rag_opts.get("rewrite_query", False)
    rewrite_model = rag_opts.get("rewrite_model", "qwen")
    use_mcp = rag_opts.get("use_mcp", False)
    raw_user_query = extract_user_query(messages)
    if not raw_user_query:
        return jsonify({
            "error": {
                "message": "User query is missing in 'messages'",
                "type": "invalid_request_error",
                "code": 400
            }
        }), 400
    try:
        # 1. Query Rewrite
        if enable_query_rewrite:
            endpoint = f"{llm_url.rstrip('/')}/chat/completions"
            rewrite_payload = {
                "model": rewrite_model,
                "temperature": 0.0,
                "messages": [
                    {
                        "role": "system",
                        "content": "Rephrase the input query for optimal vector search. Return ONLY the rewritten query text."
                    },
                    {"role": "user", "content": raw_user_query}
                ]
            }
            resp = requests.post(endpoint, json=rewrite_payload, timeout=15)
            resp.raise_for_status()
            search_query = resp.json()["choices"][0]["message"]["content"].strip()
        else:
            search_query = raw_user_query
        # 2. RAG Pipeline
        raw_docs = rag.search(
            query=search_query,
            db_type=db_type,
            db_conn=db_conn,
            top_k=top_k,
            filters=filters
        )
        reranked_docs = rag.rerank(
            query=search_query,
            documents=raw_docs,
            threshold=score_threshold
        )
        trimmed_chunks = rag.chunk_and_trim(
            documents=reranked_docs,
            max_tokens=max_context_tokens
        )
        context_text = rag.format_context(trimmed_chunks)
        system_prompt = rag.build_system_prompt(
            context=context_text,
            custom_instructions=system_instructions
        )
        sources_metadata = rag.extract_sources(trimmed_chunks)
        # 3. MCP Integration
        openai_tools = None
        mcp_executed_tools = []
        if use_mcp:
            mcp_context = rag.get_mcp_context(query=search_query, options=rag_opts)
            if mcp_context:
                system_prompt = f"{system_prompt}\n\n--- Additional MCP Context ---\n{mcp_context}"
            openai_tools = rag.get_mcp_tools(options=rag_opts)
        # 4. OpenAI Completion Loop
        conversation_history = [m for m in messages if m.get("role") != "system"]
        final_messages = [{"role": "system", "content": system_prompt}] + conversation_history
        completion_kwargs = {
            "model": model,
            "messages": final_messages,
            "temperature": temperature
        }
        if openai_tools:
            completion_kwargs["tools"] = openai_tools
        iterations = 0
        completion = None
        while iterations < MAX_TOOL_ITERATIONS:
            if stream and not (openai_tools and iterations == 0):
                break
            completion = client.chat.completions.create(**completion_kwargs)
            response_message = completion.choices[0].message
            if response_message.tool_calls:
                final_messages.append(response_message.model_dump(exclude_none=True))
                for tool_call in response_message.tool_calls:
                    tool_name = tool_call.function.name
                    tool_args = json.loads(tool_call.function.arguments or "{}")
                    tool_output = rag.execute_mcp_tool(
                        name=tool_name,
                        arguments=tool_args,
                        options=rag_opts
                    )
                    mcp_executed_tools.append({
                        "name": tool_name,
                        "args": tool_args,
                        "output": tool_output
                    })
                    final_messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(tool_output, ensure_ascii=False)
                    })
                completion_kwargs["messages"] = final_messages
                iterations += 1
            else:
                break
        # 5. Output Response
        if stream:
            completion_kwargs["stream"] = True
            response_stream = client.chat.completions.create(**completion_kwargs)
            def generate_sse():
                for chunk in response_stream:
                    yield f"data: {chunk.model_dump_json()}\n\n"
                yield "data: [DONE]\n\n"
            return Response(
                stream_with_context(generate_sse()),
                mimetype="text/event-stream"
            )
        if not completion:
            raise RuntimeError("Failed to receive completion from OpenAI API.")
        response_dict = completion.model_dump()
        response_dict["rag_metadata"] = {
            "db_type": db_type,
            "query_rewritten": enable_query_rewrite,
            "llm_url_used": llm_url if enable_query_rewrite else None,
            "original_query": raw_user_query,
            "search_query_used": search_query,
            "retrieved_chunks_count": len(trimmed_chunks),
            "sources": sources_metadata,
            "mcp": {
                "enabled": use_mcp,
                "executed_tools": mcp_executed_tools
            }
        }
        return jsonify(response_dict), 200
    except Exception as e:
        app.logger.error(f"Execution Error: {str(e)}", exc_info=True)
        return jsonify({
            "error": {
                "message": f"Internal RAG Execution Error: {str(e)}",
                "type": "api_error",
                "code": 500
            }
        }), 500
