"""LlamaIndex ingestion transforms (used in an IngestionPipeline by index.Chunker).

LawCleaner       TransformComponent: Document -> cleaned Document (+ title, type, status … metadata)
DocDedup         TransformComponent: drop exact / same-number near-duplicate Documents
ArticleNodeParser   NodeParser: one node per Điều (article)
"""
from corpus.ingest.cleaner import LawCleaner
from corpus.ingest.dedup import DocDedup
from corpus.ingest.article_parser import ArticleNodeParser

__all__ = ["ArticleNodeParser", "DocDedup", "LawCleaner"]
