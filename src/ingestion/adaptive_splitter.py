"""Adaptive text splitter using LLM-analyzed configurations"""
import logging
from typing import List
from pathlib import Path
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.ingestion.chunk_config import ChunkConfig
from config.config import config

logger = logging.getLogger(__name__)


class AdaptiveTextSplitter:
    """Text splitter that adapts to document-specific configurations

    Uses ChunkConfig (from LLM analysis or profile defaults) to
    create RecursiveCharacterTextSplitter with optimal parameters.

    Enriches metadata with chunking provenance:
    - chunk_size_tokens/chars
    - chunk_type, structure, complexity
    - chunking_version: "v2_llm_guided"
    - llm_analysis_timestamp
    - fallback_used flag
    """

    def __init__(self, separators: List[str] = None):
        """Initialize adaptive splitter

        Args:
            separators: Text separators (default: config.SEPARATORS)
        """
        self.separators = separators or config.SEPARATORS
        logger.info("AdaptiveTextSplitter initialized")

    def split_with_config(
        self,
        documents: List[Document],
        chunk_config: ChunkConfig
    ) -> List[Document]:
        """Split documents using ChunkConfig parameters

        Args:
            documents: LangChain Documents to split
            chunk_config: Configuration from LLM analysis

        Returns:
            List of chunk Documents with enriched metadata
        """
        if not documents:
            logger.warning("split_with_config called with empty document list")
            return []

        logger.info(
            f"Splitting {len(documents)} doc(s) with adaptive config: "
            f"{chunk_config.chunk_size_chars} chars, "
            f"{chunk_config.chunk_overlap_chars} overlap"
        )

        # Create RecursiveCharacterTextSplitter with config
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_config.chunk_size_chars,
            chunk_overlap=chunk_config.chunk_overlap_chars,
            separators=self.separators,
            length_function=len,
            is_separator_regex=False
        )

        # Split documents
        chunks = splitter.split_documents(documents)

        # Enrich metadata
        enriched_chunks = []
        for i, chunk in enumerate(chunks):
            # Copy original metadata
            metadata = chunk.metadata.copy()

            # Add adaptive chunking metadata
            metadata.update({
                # Chunk parameters
                "chunk_size_tokens": chunk_config.chunk_size_tokens,
                "chunk_size_chars": chunk_config.chunk_size_chars,
                "chunk_overlap_tokens": chunk_config.chunk_overlap_tokens,
                "chunk_overlap_chars": chunk_config.chunk_overlap_chars,

                # Analysis results
                "chunk_type": chunk_config.chunk_type,
                "structure": chunk_config.structure,
                "complexity": chunk_config.chunk_type,  # Alias for backward compat

                # Provenance tracking
                "chunking_version": "v2_llm_guided",
                "llm_analysis_timestamp": chunk_config.analyzed_at,
                "fallback_used": chunk_config.fallback_used,
                "llm_model": chunk_config.llm_model or "none",

                # Actual chunk length
                "chunk_length": len(chunk.page_content)
            })

            enriched_chunks.append(
                Document(page_content=chunk.page_content, metadata=metadata)
            )

        logger.info(
            f"✓ Created {len(enriched_chunks)} chunks "
            f"(ratio: {len(enriched_chunks)/len(documents):.1f}x)"
        )

        return enriched_chunks

    def split_hierarchical(
        self,
        documents: List[Document],
        chunk_config: ChunkConfig,
        embedding_manager: 'EmbeddingManager'
    ) -> tuple:
        """Split documents hierarchically using SemanticChunker + RecursiveCharacterTextSplitter

        NEW METHOD (Phase 2): Implements 3-tier hierarchical architecture.

        Process:
        1. Generate parent chunks with SemanticChunker (semantic boundaries)
        2. Split each parent into children with RecursiveCharacterTextSplitter
        3. Link via parent_id metadata
        4. Enrich with v3_hierarchical_semantic version

        Args:
            documents: LangChain Documents to split
            chunk_config: Configuration for child chunk sizing
            embedding_manager: EmbeddingManager for SemanticChunker embeddings

        Returns:
            Tuple of (parent_chunks, child_chunks)
            - parent_chunks: List[Document] with semantic boundaries
            - child_chunks: List[Document] linked via parent_id

        Example:
            from src.core.embedding_manager import EmbeddingManager

            emb_mgr = EmbeddingManager()
            splitter = AdaptiveTextSplitter()

            parents, children = splitter.split_hierarchical(
                documents=[doc],
                chunk_config=config,
                embedding_manager=emb_mgr
            )

            # Parents: Large semantic chunks (2000+ chars)
            # Children: Small retrieval chunks (400-512 tokens)
        """
        if not documents:
            logger.warning("split_hierarchical called with empty document list")
            return [], []

        logger.info(
            f"Hierarchical splitting {len(documents)} doc(s) "
            f"(child config: {chunk_config.chunk_size_chars} chars)"
        )

        # Import SemanticChunker (experimental)
        try:
            from langchain_experimental.text_splitter import SemanticChunker
        except ImportError:
            logger.error("langchain_experimental not available - falling back to fixed-size parents")
            # Fallback: use fixed-size parents (2000 chars)
            return self._split_hierarchical_fixed_fallback(documents, chunk_config)

        # STEP 1: Generate semantic parent chunks
        logger.info("Generating parent chunks with SemanticChunker...")

        semantic_splitter = SemanticChunker(
            embeddings=embedding_manager.get_embeddings_model(),
            breakpoint_threshold_type="percentile",  # Adaptive to content
            breakpoint_threshold_amount=50  # Median sensitivity (balanced)
        )

        all_parent_chunks = []
        all_child_chunks = []

        for doc in documents:
            # Generate semantic parents for this document
            try:
                semantic_parents = semantic_splitter.split_documents([doc])
            except Exception as e:
                logger.warning(f"SemanticChunker failed for {doc.metadata.get('source')}: {e}")
                # Fallback: create single parent from entire document
                semantic_parents = [doc]

            # Enrich parent metadata
            import uuid
            for parent_idx, parent in enumerate(semantic_parents):
                # Generate parent_id with UUID for global uniqueness
                source = parent.metadata.get("source", "unknown")
                doc_id = parent.metadata.get("doc_id", f"doc_{hash(source)}")
                parent_id = f"{doc_id}_parent_{parent_idx}_{uuid.uuid4().hex[:8]}"

                parent.metadata.update({
                    "parent_id": parent_id,
                    "doc_id": doc_id,
                    "profile": parent.metadata.get("profile", chunk_config.profile),
                    "semantic_boundary": True,
                    "parent_index": parent_idx,
                    "parent_length": len(parent.page_content)
                })

                all_parent_chunks.append(parent)

        logger.info(f"✓ Created {len(all_parent_chunks)} parent chunks")

        # STEP 2: Generate child chunks from each parent
        logger.info("Generating child chunks from parents...")

        child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_config.chunk_size_chars,
            chunk_overlap=chunk_config.chunk_overlap_chars,
            separators=self.separators,
            length_function=len,
            is_separator_regex=False
        )

        for parent in all_parent_chunks:
            # Split parent into children
            children = child_splitter.split_documents([parent])

            # Enrich child metadata with parent reference + adaptive config
            for child_idx, child in enumerate(children):
                child.metadata.update({
                    # Hierarchical linkage
                    "parent_id": parent.metadata["parent_id"],
                    "doc_id": parent.metadata["doc_id"],
                    "profile": parent.metadata["profile"],
                    "chunk_index": child_idx,

                    # Chunk parameters (from config)
                    "chunk_size_tokens": chunk_config.chunk_size_tokens,
                    "chunk_size_chars": chunk_config.chunk_size_chars,
                    "chunk_overlap_tokens": chunk_config.chunk_overlap_tokens,
                    "chunk_overlap_chars": chunk_config.chunk_overlap_chars,

                    # Analysis results
                    "chunk_type": chunk_config.chunk_type,
                    "structure": chunk_config.structure,
                    "complexity": chunk_config.chunk_type,

                    # Provenance tracking (NEW VERSION)
                    "chunking_version": "v3_hierarchical_semantic",
                    "llm_analysis_timestamp": chunk_config.analyzed_at,
                    "fallback_used": chunk_config.fallback_used,
                    "llm_model": chunk_config.llm_model or "none",

                    # Actual chunk length
                    "chunk_length": len(child.page_content)
                })

                all_child_chunks.append(child)

        logger.info(
            f"✓ Created {len(all_child_chunks)} child chunks "
            f"(ratio: {len(all_child_chunks)/len(all_parent_chunks):.1f} children/parent)"
        )

        return all_parent_chunks, all_child_chunks

    def _split_hierarchical_fixed_fallback(
        self,
        documents: List[Document],
        chunk_config: ChunkConfig
    ) -> tuple:
        """Fallback hierarchical splitting with fixed-size parents

        Used when SemanticChunker is unavailable or fails.
        Creates parents with fixed 2000-char size.
        """
        logger.warning("Using fixed-size parent fallback (SemanticChunker unavailable)")

        all_parent_chunks = []
        all_child_chunks = []

        # Create parent splitter (fixed 2000 chars)
        parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=2000,
            chunk_overlap=200,
            separators=self.separators
        )

        # Create child splitter (from config)
        child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_config.chunk_size_chars,
            chunk_overlap=chunk_config.chunk_overlap_chars,
            separators=self.separators
        )

        for doc in documents:
            # Generate fixed-size parents
            parents = parent_splitter.split_documents([doc])

            import uuid
            for parent_idx, parent in enumerate(parents):
                source = parent.metadata.get("source", "unknown")
                doc_id = parent.metadata.get("doc_id", f"doc_{hash(source)}")
                parent_id = f"{doc_id}_parent_{parent_idx}_{uuid.uuid4().hex[:8]}"

                parent.metadata.update({
                    "parent_id": parent_id,
                    "doc_id": doc_id,
                    "profile": parent.metadata.get("profile", chunk_config.profile),
                    "semantic_boundary": False,  # NOT semantic
                    "parent_index": parent_idx
                })

                all_parent_chunks.append(parent)

                # Generate children from this parent
                children = child_splitter.split_documents([parent])

                for child_idx, child in enumerate(children):
                    child.metadata.update({
                        "parent_id": parent_id,
                        "doc_id": doc_id,
                        "chunk_index": child_idx,
                        "chunk_size_tokens": chunk_config.chunk_size_tokens,
                        "chunk_type": chunk_config.chunk_type,
                        "structure": chunk_config.structure,
                        "chunking_version": "v3_hierarchical_fixed",  # Different version
                        "fallback_used": True
                    })

                    all_child_chunks.append(child)

        logger.info(f"Fallback: {len(all_parent_chunks)} parents, {len(all_child_chunks)} children")

        return all_parent_chunks, all_child_chunks

    def split_documents(
        self,
        documents: List[Document],
        chunk_size: int = None,
        chunk_overlap: int = None
    ) -> List[Document]:
        """Backward-compatible split method (fixed-size chunking)

        This method maintains compatibility with existing code that
        doesn't use adaptive chunking. Creates a temporary config
        with fixed parameters.

        Args:
            documents: Documents to split
            chunk_size: Fixed chunk size in chars (default: config.CHUNK_SIZE)
            chunk_overlap: Fixed overlap in chars (default: config.CHUNK_OVERLAP)

        Returns:
            List of chunks with v1_fixed metadata
        """
        chunk_size = chunk_size or config.CHUNK_SIZE
        chunk_overlap = chunk_overlap or config.CHUNK_OVERLAP

        # Create temporary config for fixed-size chunking
        temp_config = ChunkConfig(
            chunk_size_tokens=chunk_size // 4,  # Approximate chars -> tokens
            chunk_overlap_tokens=chunk_overlap // 4,
            chunk_type="hybrid",
            structure="linear",
            source_file="unknown",
            profile="generic",
            rationale="Fixed-size chunking (backward compatibility)",
            fallback_used=True
        )

        chunks = self.split_with_config(documents, temp_config)

        # Override chunking_version for clarity
        for chunk in chunks:
            chunk.metadata["chunking_version"] = "v1_fixed"

        return chunks


# Test module
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.ingestion.chunk_config import ChunkConfig

    print("=== Test AdaptiveTextSplitter ===\n")

    # Create test document
    test_doc = Document(
        page_content="Paragraph 1.\n\n" * 100 + "Paragraph 2.\n\n" * 100,
        metadata={"source": "test.txt", "page": 1}
    )

    # Create test config
    test_config = ChunkConfig(
        chunk_size_tokens=128,
        chunk_overlap_tokens=25,
        chunk_type="technical",
        structure="hierarchical",
        source_file="test.txt",
        profile="astrology"
    )

    # Test adaptive splitting
    splitter = AdaptiveTextSplitter()
    chunks = splitter.split_with_config([test_doc], test_config)

    print(f"✓ Created {len(chunks)} chunks")
    print(f"\nSample chunk metadata:")
    for key, value in chunks[0].metadata.items():
        print(f"  {key}: {value}")

    print("\n=== Test complete ===")
