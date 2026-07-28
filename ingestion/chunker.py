"""Text chunking logic for embedding preparation.

Splits cleaned documents into chunks of 300-500 tokens with overlap.
Preserves Markdown-style headings (if any) as metadata.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

# We use character counts as a proxy for tokens.
# A common heuristic is 1 token ~= 4 characters in English.
# Target: 300-500 tokens -> ~1200-2000 characters.
CHUNK_SIZE_CHARS = 1600
CHUNK_OVERLAP_CHARS = 200


def create_chunks(text: str, source_id: int) -> list[dict[str, Any]]:
    """Split text into overlapping chunks and extract heading metadata.

    Args:
        text: The cleaned, normalized text content.
        source_id: The ID of the source record from the database.

    Returns:
        A list of chunk dictionaries, each containing:
        - chunk_id: '{source_id}_{chunk_index}'
        - text: The chunk text
        - chunk_index: Zero-based index
        - heading: The most recent section heading, or None
        - token_count: Approximate token count (chars / 4)
    """
    # RecursiveCharacterTextSplitter splits by \n\n, then \n, then space.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE_CHARS,
        chunk_overlap=CHUNK_OVERLAP_CHARS,
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
    )

    raw_chunks = splitter.split_text(text)
    
    processed_chunks: list[dict[str, Any]] = []
    current_heading: str | None = None

    for i, chunk_text in enumerate(raw_chunks):
        # Extremely basic heading extraction heuristic.
        # Trafilatura sometimes leaves markdown-ish headers, or we look
        # for short, capitalized lines that might be headings.
        lines = chunk_text.split("\n")
        if lines:
            first_line = lines[0].strip()
            # If the first line is short and looks like a title/heading
            if len(first_line) < 100 and first_line.istitle():
                current_heading = first_line

        processed_chunks.append(
            {
                "chunk_id": f"{source_id}_{i}",
                "text": chunk_text,
                "chunk_index": i,
                "heading": current_heading,
                "token_count": len(chunk_text) // 4,
            }
        )

    return processed_chunks
