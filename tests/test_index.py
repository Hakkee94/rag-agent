import json

import pytest

from app.index import IndexCorrupted, IndexNotFound, KnowledgeBase, load_knowledge_base

VALID = {
    "docs": [{"id": "d1", "name": "Отчёт", "chunkCount": 1, "indexedAt": 1}],
    "chunks": [{"chunkId": "d1:0", "docId": "d1", "text": "текст", "vector": [1, 0]}],
}


def _dump(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def test_restores_a_valid_index():
    knowledge_base = KnowledgeBase.from_json(_dump(VALID))
    assert knowledge_base is not None
    assert [doc.name for doc in knowledge_base.docs] == ["Отчёт"]
    assert knowledge_base.chunks[0].vector == (1.0, 0.0)


@pytest.mark.parametrize("raw", ["not json{", "{}", "null", "[]", '{"docs": []}'])
def test_rejects_broken_json_and_wrong_shapes(raw):
    assert KnowledgeBase.from_json(raw) is None


def test_drops_broken_entries_and_dangling_chunks():
    raw = _dump(
        {
            "docs": [
                VALID["docs"][0],
                {"id": "no-name", "chunkCount": 1, "indexedAt": 1},
                {"id": "bool-count", "name": "x", "chunkCount": True, "indexedAt": 1},
                "not-a-doc",
            ],
            "chunks": [
                VALID["chunks"][0],
                {"chunkId": "b", "docId": "missing", "text": "без документа", "vector": [1]},
                {"chunkId": "c", "docId": "d1", "text": "NaN-вектор", "vector": [float("nan"), 0]},
                {"chunkId": "d", "docId": "d1", "text": "строковый вектор", "vector": ["1", "0"]},
                {"chunkId": "e", "docId": "d1", "vector": [1, 0]},
                {"chunkId": "f", "docId": "d1", "text": "пустой вектор", "vector": []},
            ],
        }
    )
    knowledge_base = KnowledgeBase.from_json(raw)
    assert knowledge_base is not None
    assert [doc.id for doc in knowledge_base.docs] == ["d1"]
    assert [chunk.chunk_id for chunk in knowledge_base.chunks] == ["d1:0"]


def test_load_missing_file(tmp_path):
    with pytest.raises(IndexNotFound, match="KB_INDEX_PATH"):
        load_knowledge_base(str(tmp_path / "missing.json"))


def test_load_corrupted_file(tmp_path):
    path = tmp_path / "index.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(IndexCorrupted):
        load_knowledge_base(str(path))


def test_load_valid_file(tmp_path):
    path = tmp_path / "index.json"
    path.write_text(_dump(VALID), encoding="utf-8")
    knowledge_base = load_knowledge_base(str(path))
    assert len(knowledge_base.chunks) == 1
