"""CrossEncoder Reranker - Reranking final avec CrossEncoder pour précision maximale

Utilise un CrossEncoder (sentence-transformers) pour rescorer les chunks récupérés
en évaluant la pertinence réelle query-chunk (pas juste similarité embedding).

Principe:
- CrossEncoder score chaque paire (query, chunk) directement
- Plus précis que bi-encoder (embeddings séparés)
- Plus lent → utiliser seulement sur top-K candidates (10-20 chunks)

Usage:
    reranker = CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    reranked = reranker.rerank("Prix iPhone?", chunks, top_k=5)
    # → Top-5 chunks triés par score CrossEncoder
"""

import logging
from typing import List, Dict
import numpy as np
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Rerank chunks using CrossEncoder for final precision

    Rescores retrieved chunks avec un CrossEncoder qui évalue directement
    la pertinence (query, chunk) au lieu de comparer embeddings.

    Examples:
        >>> reranker = CrossEncoderReranker()
        >>> chunks = [{"content": "...", "score": 0.8, ...}, ...]
        >>> reranked = reranker.rerank("query", chunks, top_k=5)
        [{"content": "...", "score": 0.95, "metadata": {"reranker": "cross-encoder"}}, ...]

        >>> # Custom model
        >>> reranker = CrossEncoderReranker(model_name="cross-encoder/ms-marco-TinyBERT-L-2-v2")
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """Initialize CrossEncoder Reranker

        Args:
            model_name: HuggingFace CrossEncoder model
                        Default: ms-marco-MiniLM-L-6-v2 (fast, accurate)
                        Alternatives:
                        - ms-marco-TinyBERT-L-2-v2 (faster, slightly less accurate)
                        - ms-marco-MiniLM-L-12-v2 (slower, more accurate)
        """
        import torch

        # Detect device explicitly (workaround for torch.distributed compatibility issue on ROCm)
        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

        self.model = CrossEncoder(model_name, device=device)
        self.model_name = model_name
        logger.info(f"CrossEncoderReranker initialized (model={model_name}, device={device})")

    def rerank(
        self,
        query: str,
        chunks: List[Dict],
        top_k: int = 5
    ) -> List[Dict]:
        """Rerank chunks using CrossEncoder

        Pipeline:
            1. Build (query, chunk) pairs
            2. Score with CrossEncoder.predict()
            3. Sort by CrossEncoder score (descending)
            4. Return top-k

        Args:
            query: User query
            chunks: Retrieved chunks (from retriever)
                    Format: [{"content": str, "metadata": dict, "score": float}, ...]
            top_k: Number of top chunks to return

        Returns:
            Top-k chunks sorted by CrossEncoder score

        Examples:
            >>> rerank("Prix iPhone?", chunks, top_k=5)
            [
                {"content": "...", "score": 0.95, "metadata": {"reranker": "cross-encoder"}},
                {"content": "...", "score": 0.87, "metadata": {"reranker": "cross-encoder"}},
                ...
            ]
        """
        # Handle empty chunks
        if not chunks:
            return []

        # STEP 1: Prepare (query, chunk) pairs
        pairs = [[query, chunk["content"]] for chunk in chunks]

        # STEP 2: Score with CrossEncoder
        scores = self.model.predict(pairs)

        # STEP 3: Sort by score (descending)
        ranked_indices = np.argsort(scores)[::-1][:top_k]

        # STEP 4: Build results
        reranked = []
        for idx in ranked_indices:
            chunk = chunks[idx].copy()
            chunk["score"] = float(scores[idx])

            # Add reranker metadata
            if "metadata" not in chunk:
                chunk["metadata"] = {}
            chunk["metadata"]["reranker"] = "cross-encoder"

            reranked.append(chunk)

        logger.debug(f"Reranked {len(chunks)} chunks → top-{len(reranked)} returned")
        return reranked
