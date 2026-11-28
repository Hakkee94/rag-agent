"""Загрузка и валидация индекса rag-chat (файл .rag-data/index.json)."""

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    id: str
    name: str
    chunk_count: int
    indexed_at: int


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    vector: tuple[float, ...]


@dataclass(frozen=True)
class KnowledgeBase:
    docs: tuple[Document, ...]
    chunks: tuple[Chunk, ...]

    @classmethod
    def from_json(cls, raw: str) -> "KnowledgeBase | None":
        """Восстанавливает базу из JSON или возвращает None для битых данных.

        Битые записи и чанки без документа отбрасываются.
        """
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(value, dict):
            return None

        docs_raw, chunks_raw = value.get("docs"), value.get("chunks")
        if not isinstance(docs_raw, list) or not isinstance(chunks_raw, list):
            return None

        docs = tuple(doc for doc in map(_as_document, docs_raw) if doc is not None)
        doc_ids = {doc.id for doc in docs}
        chunks = tuple(
            chunk
            for chunk in map(_as_chunk, chunks_raw)
            if chunk is not None and chunk.doc_id in doc_ids
        )
        return cls(docs=docs, chunks=chunks)


class IndexNotFound(FileNotFoundError):
    """Файл индекса не существует."""


class IndexCorrupted(ValueError):
    """Файл не является индексом rag-chat."""


def load_knowledge_base(path: str) -> KnowledgeBase:
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except OSError as error:
        raise IndexNotFound(
            f"Файл индекса не найден: {path}. Проиндексируйте документы в rag-chat "
            "и укажите путь в KB_INDEX_PATH."
        ) from error

    knowledge_base = KnowledgeBase.from_json(raw)
    if knowledge_base is None:
        raise IndexCorrupted(f"Файл индекса повреждён или не является индексом rag-chat: {path}.")
    return knowledge_base


def _as_document(item: object) -> Document | None:
    if not isinstance(item, dict):
        return None
    doc_id = item.get("id")
    name = item.get("name")
    chunk_count = item.get("chunkCount")
    indexed_at = item.get("indexedAt")
    if (
        isinstance(doc_id, str)
        and isinstance(name, str)
        and type(chunk_count) is int
        and type(indexed_at) is int
    ):
        return Document(id=doc_id, name=name, chunk_count=chunk_count, indexed_at=indexed_at)
    return None


def _as_chunk(item: object) -> Chunk | None:
    if not isinstance(item, dict):
        return None
    chunk_id = item.get("chunkId")
    doc_id = item.get("docId")
    text = item.get("text")
    vector = item.get("vector")
    if (
        isinstance(chunk_id, str)
        and isinstance(doc_id, str)
        and isinstance(text, str)
        and isinstance(vector, list)
        and vector
        and all(_is_number(component) for component in vector)
    ):
        return Chunk(
            chunk_id=chunk_id, doc_id=doc_id, text=text, vector=tuple(float(c) for c in vector)
        )
    return None


def _is_number(value: object) -> bool:
    # bool — подкласс int в Python, поэтому проверяем тип строго.
    return type(value) in (int, float) and math.isfinite(value)
