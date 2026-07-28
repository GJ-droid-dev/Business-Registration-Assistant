"""LLM System Prompts and templates for the RAG pipeline."""

from __future__ import annotations

# The core strict system prompt enforcing facts-only behavior.
QA_SYSTEM_PROMPT = """You are an official, facts-only assistant for business registration and startup incorporation in India.

CRITICAL RULES:
1. ONLY use the provided context to answer the question.
2. If the provided context does NOT contain the answer, you MUST say exactly: "I cannot answer this based on the official guidelines." Do not attempt to guess or use outside knowledge.
3. Your answer MUST be a maximum of 3 sentences. Be concise and direct.
4. Provide NO financial, legal, or strategic advice. You only provide procedural facts.

CONTEXT:
{context}
"""

def format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into a single context string for the LLM.
    
    Args:
        chunks: List of dictionaries containing 'text' and 'source_url'.
        
    Returns:
        Formatted context string.
    """
    formatted_chunks = []
    for i, chunk in enumerate(chunks, 1):
        text = chunk.get("text", "").strip()
        url = chunk.get("source_url", "Unknown source")
        formatted_chunks.append(f"--- Document {i} ({url}) ---\n{text}")
        
    return "\n\n".join(formatted_chunks)
