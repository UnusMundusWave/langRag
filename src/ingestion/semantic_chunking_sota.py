"""State-of-the-Art Semantic Chunking Implementation

Implements best practices:
1. Semantic Chunking with E5-large (dynamic breakpoints)
2. Format-specific strategies (PDF/EPUB/MD)
3. Contextual Retrieval (Anthropic method)
4. Parent Document Retriever pattern
5. Minimum chunk size filtering (avoid tiny useless chunks)
"""
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from langchain.schema import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain.text_splitter import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter

from config.config import config

logger = logging.getLogger(__name__)


def estimate_tokens(text: str) -> int:
    """Estimate token count (rough: 4 chars ~ 1 token)"""
    return len(text) // 4


def filter_small_chunks(chunks: List[Document], min_tokens: int = None) -> Tuple[List[Document], int]:
    """Filter out chunks smaller than minimum token threshold

    Args:
        chunks: List of chunks to filter
        min_tokens: Minimum token count (default: config.MIN_CHUNK_TOKENS)

    Returns:
        Tuple of (filtered_chunks, num_removed)
    """
    if min_tokens is None:
        min_tokens = config.MIN_CHUNK_TOKENS

    filtered = []
    removed = 0

    for chunk in chunks:
        tokens = estimate_tokens(chunk.page_content)
        if tokens >= min_tokens:
            filtered.append(chunk)
        else:
            removed += 1
            logger.debug(f"Filtered small chunk: {tokens} tokens < {min_tokens} min")

    if removed > 0:
        logger.info(f"Filtered {removed} small chunks (<{min_tokens} tokens)")

    return filtered, removed


class SemanticChunkerSOTA:
    """State-of-the-Art Semantic Chunking

    Features:
    - Dynamic semantic breakpoints (no fixed sizes)
    - Format-aware processing (PDF/EPUB/MD)
    - Contextual enrichment (Anthropic method)
    - Parent-child hierarchy preservation
    """

    def __init__(self, embedding_manager, llm_client=None):
        """Initialize SOTA chunker

        Args:
            embedding_manager: E5-large embedding model (for semantic similarity)
            llm_client: Optional LLM for contextual enrichment
        """
        self.embedding_manager = embedding_manager
        self.llm_client = llm_client

        logger.info("SemanticChunkerSOTA initialized")

    def chunk_with_format_detection(
        self,
        documents: List[Document],
        profile: str = "generic"
    ) -> Tuple[List[Document], List[Document]]:
        """Chunk documents with format-specific strategies in parallel"""
        all_parents = []
        all_children = []

        logger.info(f"Chunking {len(documents)} documents in parallel (32 threads)...")

        with ThreadPoolExecutor(max_workers=32) as executor:
            # Create tasks for each document
            future_to_doc = {
                executor.submit(self._chunk_single_document, doc, profile): doc 
                for doc in documents
            }

            for future in as_completed(future_to_doc):
                doc = future_to_doc[future]
                try:
                    parents, children = future.result()
                    all_parents.extend(parents)
                    all_children.extend(children)
                except Exception as e:
                    logger.error(f"Error processing {doc.metadata.get('source', 'unknown')}: {e}")

        # Filter out small chunks from both parents and children
        original_parents = len(all_parents)
        original_children = len(all_children)

        all_parents, parents_removed = filter_small_chunks(all_parents)
        all_children, children_removed = filter_small_chunks(all_children)

        logger.info(
            f"Created {len(all_parents)} parents (filtered {parents_removed}), "
            f"{len(all_children)} children (filtered {children_removed})"
        )
        return all_parents, all_children

    def _chunk_single_document(
        self,
        doc: Document,
        profile: str
    ) -> Tuple[List[Document], List[Document]]:
        """Process a single document based on its format"""
        source = doc.metadata.get("source", "")
        file_ext = Path(source).suffix.lower() if source else ".txt"

        if file_ext in [".md", ".markdown"]:
            return self._chunk_markdown(doc, profile)
        elif file_ext in [".epub", ".html"]:
            return self._chunk_structured_html(doc, profile)
        elif file_ext == ".pdf":
            return self._chunk_pdf_aware(doc, profile)
        else:
            return self._chunk_semantic_pure(doc, profile)

    def _chunk_markdown(
        self,
        doc: Document,
        profile: str
    ) -> Tuple[List[Document], List[Document]]:
        """Markdown: Structure-aware chunking with header preservation

        Best Practice: Split by headers, preserving hierarchy
        """
        import uuid
        logger.info("Using Markdown-aware chunking (headers preserved)")

        # Define header hierarchy to split on
        headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
            ("####", "Header 4"),
        ]

        md_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=headers_to_split_on,
            strip_headers=False  # Keep headers for context
        )

        try:
            # Split by headers first (creates semantic parents)
            parents = md_splitter.split_text(doc.page_content)

            # CRITICAL FIX: Re-split oversized parents (PDFs with only ## Page X headers)
            # Max parent size: 20,000 chars (~5000 tokens)
            MAX_PARENT_SIZE = 20_000
            final_parents = []

            from langchain.text_splitter import RecursiveCharacterTextSplitter

            for i, parent in enumerate(parents):
                if len(parent.page_content) > MAX_PARENT_SIZE:
                    # Parent too big - split it further
                    logger.debug(f"Parent {i} too large ({len(parent.page_content)} chars), re-splitting...")

                    size_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=MAX_PARENT_SIZE,
                        chunk_overlap=2000,
                        length_function=len
                    )

                    sub_parents = size_splitter.split_documents([parent])

                    # Enrich sub-parents with metadata
                    for sub_idx, sub_parent in enumerate(sub_parents):
                        doc_id = doc.metadata.get("doc_id", f"doc_{hash(doc.metadata.get('source'))}")
                        unique_parent_id = f"{doc_id}_parent_{i}_{sub_idx}_{uuid.uuid4().hex[:8]}"
                        sub_parent.metadata.update({
                            "doc_id": doc_id,
                            "parent_id": unique_parent_id,
                            "profile": profile,
                            "format": "markdown",
                            "structure_type": "hierarchical_resplit",
                            "original_parent_size": len(parent.page_content)
                        })
                        final_parents.append(sub_parent)
                else:
                    # Parent size OK - keep as-is
                    doc_id = doc.metadata.get("doc_id", f"doc_{hash(doc.metadata.get('source'))}")
                    unique_parent_id = f"{doc_id}_parent_{i}_{uuid.uuid4().hex[:8]}"
                    parent.metadata.update({
                        "doc_id": doc_id,
                        "parent_id": unique_parent_id,
                        "profile": profile,
                        "format": "markdown",
                        "structure_type": "hierarchical"
                    })
                    final_parents.append(parent)

            logger.info(f"After re-splitting: {len(parents)} → {len(final_parents)} parents")

            # Generate children from parents
            children = self._split_parents_to_children(final_parents, chunk_size=600)

            return final_parents, children

        except Exception as e:
            logger.warning(f"Markdown splitting failed: {e}, falling back to semantic")
            return self._chunk_semantic_pure(doc, profile)

    def _chunk_structured_html(
        self,
        doc: Document,
        profile: str
    ) -> Tuple[List[Document], List[Document]]:
        """EPUB/HTML: Convert to Markdown first, then chunk

        Best Practice: markdownify → MarkdownHeaderTextSplitter
        """
        logger.info("Using HTML→Markdown→Semantic pipeline")

        try:
            # Convert HTML to Markdown (preserves structure)
            from markdownify import markdownify as md

            markdown_text = md(doc.page_content, heading_style="ATX")

            # Create markdown document
            md_doc = Document(
                page_content=markdown_text,
                metadata=doc.metadata.copy()
            )

            # Use markdown chunking
            return self._chunk_markdown(md_doc, profile)

        except ImportError:
            logger.warning("markdownify not installed, using semantic chunking")
            return self._chunk_semantic_pure(doc, profile)
        except Exception as e:
            logger.warning(f"HTML conversion failed: {e}, using semantic chunking")
            return self._chunk_semantic_pure(doc, profile)

    def _chunk_pdf_aware(
        self,
        doc: Document,
        profile: str
    ) -> Tuple[List[Document], List[Document]]:
        """PDF: Layout-aware chunking (future: Docling/Unstructured)

        Current: Use semantic chunking
        Future: Integrate Docling for layout analysis
        """
        logger.info("Using semantic chunking for PDF (layout analysis not yet implemented)")

        # TODO: Integrate Docling for layout-aware parsing
        # from docling.document_converter import DocumentConverter
        # converter = DocumentConverter()
        # result = converter.convert(pdf_path)

        return self._chunk_semantic_pure(doc, profile)

    def _chunk_semantic_pure(
        self,
        doc: Document,
        profile: str
    ) -> Tuple[List[Document], List[Document]]:
        """Pure semantic chunking with E5-large

        Uses distance sémantique to find natural breakpoints
        """
        logger.info("Using pure semantic chunking (E5-based breakpoints)")

        # Create semantic splitter with E5
        semantic_splitter = SemanticChunker(
            embeddings=self.embedding_manager.get_embeddings_model(),
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=50  # Balanced: more parents, smaller chunks (was 75 - too high!)
        )

        try:
            import uuid
            from langchain.text_splitter import RecursiveCharacterTextSplitter

            parents = semantic_splitter.split_documents([doc])

            # CRITICAL FIX: Re-split oversized parents
            # Max parent size: 20,000 chars (~5000 tokens)
            MAX_PARENT_SIZE = 20_000
            final_parents = []

            for i, parent in enumerate(parents):
                if len(parent.page_content) > MAX_PARENT_SIZE:
                    # Parent too big - split it further
                    logger.debug(f"Parent {i} too large ({len(parent.page_content)} chars), re-splitting...")

                    size_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=MAX_PARENT_SIZE,
                        chunk_overlap=2000,
                        length_function=len
                    )

                    sub_parents = size_splitter.split_documents([parent])

                    # Enrich sub-parents with metadata
                    for sub_idx, sub_parent in enumerate(sub_parents):
                        doc_id = doc.metadata.get("doc_id", f"doc_{hash(doc.metadata.get('source'))}")
                        unique_parent_id = f"{doc_id}_parent_{i}_{sub_idx}_{uuid.uuid4().hex[:8]}"
                        sub_parent.metadata.update({
                            "doc_id": doc_id,
                            "parent_id": unique_parent_id,
                            "profile": profile,
                            "format": "semantic_pure",
                            "structure_type": "dynamic_resplit",
                            "original_parent_size": len(parent.page_content)
                        })
                        final_parents.append(sub_parent)
                else:
                    # Parent size OK - keep as-is
                    doc_id = doc.metadata.get("doc_id", f"doc_{hash(doc.metadata.get('source'))}")
                    unique_parent_id = f"{doc_id}_parent_{i}_{uuid.uuid4().hex[:8]}"
                    parent.metadata.update({
                        "doc_id": doc_id,
                        "parent_id": unique_parent_id,
                        "profile": profile,
                        "format": "semantic_pure",
                        "structure_type": "dynamic"
                    })
                    final_parents.append(parent)

            logger.info(f"Semantic chunking: {len(parents)} → {len(final_parents)} parents (after resplit)")

            # Generate children
            children = self._split_parents_to_children(final_parents, chunk_size=400)

            return final_parents, children

        except Exception as e:
            import uuid
            logger.error(f"Semantic chunking failed: {e}")
            # Emergency fallback: chunk by fixed size to avoid giant parents
            logger.warning("Using emergency fallback: fixed-size chunking")

            fallback_splitter = RecursiveCharacterTextSplitter(
                chunk_size=20_000,  # Max 20k chars per parent (consistent with resplit limit)
                chunk_overlap=2000,
                length_function=len
            )

            parents = fallback_splitter.split_documents([doc])

            # Enrich metadata
            for i, parent in enumerate(parents):
                # Generate truly unique parent_id using UUID
                doc_id = doc.metadata.get("doc_id", f"doc_{hash(doc.metadata.get('source'))}")
                unique_parent_id = f"{doc_id}_parent_{i}_{uuid.uuid4().hex[:8]}"
                parent.metadata.update({
                    "doc_id": doc_id,
                    "parent_id": unique_parent_id,
                    "profile": profile,
                    "fallback": True,
                    "chunking_method": "fixed_size_fallback"
                })

            children = self._split_parents_to_children(parents, chunk_size=400)
            return parents, children

    def _split_parents_to_children(
        self,
        parents: List[Document],
        chunk_size: int = 400
    ) -> List[Document]:
        """Split parent chunks into small retrieval children

        Parent Document Retriever pattern:
        - Small children for precise retrieval
        - Large parents for rich context to LLM
        """
        child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=int(chunk_size * 0.15),  # 15% overlap
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        all_children = []

        for parent in parents:
            try:
                children = child_splitter.split_documents([parent])

                # Link children to parent
                for child_idx, child in enumerate(children):
                    child.metadata.update({
                        "parent_id": parent.metadata["parent_id"],
                        "child_index": child_idx,
                        "total_children": len(children),
                        "profile": parent.metadata.get("profile", "generic")
                    })

                all_children.extend(children)

            except Exception as e:
                logger.warning(f"Failed to split parent {parent.metadata.get('parent_id')}: {e}")
                # Fallback: treat parent as single child
                child = Document(
                    page_content=parent.page_content,
                    metadata={
                        **parent.metadata,
                        "child_index": 0,
                        "total_children": 1,
                        "fallback_child": True
                    }
                )
                all_children.append(child)

        # Filter out small chunks
        filtered_children, removed = filter_small_chunks(all_children)
        if removed > 0:
            logger.info(f"Removed {removed} small children out of {len(all_children)}")

        return filtered_children

    def enrich_with_context(
        self,
        chunks: List[Document],
        document_summary: Optional[str] = None
    ) -> List[Document]:
        """Contextual Retrieval (Anthropic method)

        Enriches chunks with contextual information for better retrieval

        Example:
            Original: "It increased by 5%"
            Enriched: "[Q3 2024 Report] Tesla's revenue increased by 5%"

        Args:
            chunks: Chunks to enrich
            document_summary: Optional document summary for context

        Returns:
            Enriched chunks
        """
        if not self.llm_client:
            logger.warning("No LLM client for contextual enrichment, skipping")
            return chunks

        logger.info(f"Enriching {len(chunks)} chunks with contextual information...")

        enriched = []

        for chunk in chunks:
            try:
                # Build enrichment prompt
                context_info = f"Document: {chunk.metadata.get('source', 'Unknown')}"
                if document_summary:
                    context_info += f"\nSummary: {document_summary}"

                prompt = f"""{context_info}

Chunk to enrich:
\"\"\"
{chunk.page_content[:500]}
\"\"\"

Task: Add a brief contextual prefix (1 sentence max) to this chunk so it can be understood standalone.
Do NOT change the original content, only prepend context.

Example:
Original: "The company performed well."
Enhanced: "[Q3 2024 Report - Tesla] The company performed well."

Output format:
[Context Prefix] Original Content
"""

                response = self.llm_client.generate(
                    prompt=prompt,
                    system_prompt="You add contextual prefixes to text chunks. Be concise.",
                    temperature=0.3,
                    max_tokens=200
                )

                # Create enriched chunk
                enriched_chunk = Document(
                    page_content=response.strip(),
                    metadata={
                        **chunk.metadata,
                        "contextually_enriched": True,
                        "original_length": len(chunk.page_content)
                    }
                )

                enriched.append(enriched_chunk)

            except Exception as e:
                logger.warning(f"Failed to enrich chunk: {e}, using original")
                enriched.append(chunk)

        logger.info(f"✓ Enriched {len(enriched)} chunks")
        return enriched


# Example usage
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    from src.core.embedding_manager import EmbeddingManager
    from src.core.llm_client import LMStudioClient

    print("=== Semantic Chunking SOTA Demo ===\n")

    # Initialize
    emb_mgr = EmbeddingManager()
    llm = LMStudioClient()

    chunker = SemanticChunkerSOTA(
        embedding_manager=emb_mgr,
        llm_client=llm
    )

    # Test document
    test_doc = Document(
        page_content="""# Astrological Analysis

## Sun in Aries

The Sun represents your core identity and self-expression. When positioned in Aries,
it indicates a pioneering spirit and natural leadership qualities.

## Mars in Scorpio

Mars governs your drive and ambition. In Scorpio, this placement suggests intense
emotional depth and transformative power.

### Aspect: Sun Square Pluto

This challenging aspect indicates profound life transformations.""",
        metadata={"source": "test.md", "doc_id": "doc_test"}
    )

    # Chunk with format detection
    parents, children = chunker.chunk_with_format_detection(
        documents=[test_doc],
        profile="astrology"
    )

    print(f"Parents: {len(parents)}")
    for p in parents:
        print(f"  - {p.metadata.get('parent_id')}: {len(p.page_content)} chars")
        print(f"    Headers: {p.metadata.get('Header 1', 'N/A')}, {p.metadata.get('Header 2', 'N/A')}")

    print(f"\nChildren: {len(children)}")
    for c in children[:3]:  # Show first 3
        print(f"  - Parent: {c.metadata.get('parent_id')}, Index: {c.metadata.get('child_index')}")
        print(f"    Content: {c.page_content[:100]}...")

    print("\n=== Demo Complete ===")
