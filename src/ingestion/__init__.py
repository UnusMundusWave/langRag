"""Modules ingestion documents"""
from .document_loader import DocumentLoader
from .text_splitter import TextSplitterManager
from .indexer import IngestionPipeline

__all__ = ["DocumentLoader", "TextSplitterManager", "IngestionPipeline"]
