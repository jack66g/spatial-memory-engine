from concurrent.futures import ThreadPoolExecutor
from threading import Event

from fastapi.testclient import TestClient
import pytest

from sme.api import server
from sme.models import Region, RegionEdge


def test_region_stats_match_incident_edges(fresh_engine):
    space = fresh_engine.space
    space.regions.update({key: Region(id=key) for key in ("a", "b", "c")})
    for src, dst in [("a", "b"), ("b", "missing"), ("c", "c")]:
        space.region_edges[frozenset((src, dst))] = RegionEdge(src, dst, 0)
    stats = fresh_engine.region_stats()
    assert stats.edge_count == 3
    assert stats.avg_neighbors == 4 / 3


def test_live_config_keeps_index_and_rolls_back_on_save_failure(fresh_engine, tmp_path, monkeypatch):
    e = fresh_engine
    memory = e.add("Atlas keeps a stable region")
    old_region = memory.region_id
    client = TestClient(server.create_app(e, str(tmp_path / "config.json")))

    def unexpected(*args):
        raise AssertionError("live update rebuilt the engine")

    monkeypatch.setattr(server, "rebuild_engine_with", unexpected)
    payload = {"values": {"retrieval.top_k": 11}, "save": True}
    assert client.put("/config", json=payload).json()["applied"] == 1
    assert client.put("/config", json=payload).json()["applied"] == 0
    assert e.retriever.config.top_k == 11
    assert client.get("/memories/" + memory.id).json()["region_id"] == old_region

    def fail(*args):
        raise OSError("disk failure")

    monkeypatch.setattr(server, "save_config", fail)
    payload["values"]["retrieval.top_k"] = 12
    assert client.put("/config", json=payload).json()["ok"] is False
    assert e.retriever.config.top_k == 11


def test_health_responds_during_structural_rebuild(fresh_engine, tmp_path, monkeypatch):
    entered, release = Event(), Event()
    original = server.rebuild_engine_with

    def delayed(*args):
        entered.set()
        assert release.wait(4)
        return original(*args)

    monkeypatch.setattr(server, "rebuild_engine_with", delayed)
    with TestClient(server.create_app(fresh_engine, str(tmp_path / "config.json"))) as client:
        with ThreadPoolExecutor(max_workers=2) as pool:
            update = pool.submit(client.put, "/config", json={
                "values": {"retrieval.cjk_bigram": False}, "save": False,
            })
            try:
                assert entered.wait(2)
                assert pool.submit(client.get, "/health").result(timeout=1).json()["status"] == "ok"
            finally:
                release.set()
            assert update.result(timeout=4).json()["ok"]


def test_mcp_reports_child_exit_and_never_spawns_for_busy_service(tmp_path, monkeypatch):
    import tempfile
    import pytest
    from sme import mcp_server

    class FailedChild:
        def poll(self):
            return 7

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("SME_MCP_AUTO_START", "1")
    monkeypatch.setattr(mcp_server, "_service_state", lambda timeout: "offline")
    starts = []

    def spawn(log):
        starts.append(log)
        return FailedChild()

    monkeypatch.setattr(mcp_server, "_spawn_service", spawn)
    with pytest.raises(mcp_server.ToolError, match="7"):
        mcp_server._ensure_service(wait_seconds=3)
    monkeypatch.setattr(mcp_server, "_service_state", lambda timeout: "busy")
    with pytest.raises(mcp_server.ToolError, match="暂未就绪"):
        mcp_server._ensure_service(wait_seconds=3)
    assert len(starts) == 1


def test_factversion_prefers_matching_attribute_and_honors_threshold(fresh_engine):
    from sme.models import Fact

    e = fresh_engine
    e.config.factversion.enabled = True
    e.config.factversion.correction_threshold = 0.99
    residence = {"subject_key": "user:1", "fact_key": "residence"}
    work = {"subject_key": "user:1", "fact_key": "work"}
    text = "用户住在北京"
    older = e.add(text, metadata={**residence, "fact_kind": "fact"})
    unrelated = e.add(text, metadata={**work, "fact_kind": "fact"})
    correction = Fact(text="其实用户住在上海", kind="correction")
    assert e.factversion.resolve(correction, e, residence) == (None, True)
    new, _ = e.factversion.resolve(correction, e, {**residence, "correction_target_id": older.id})
    assert new.metadata["supersedes"] == older.id
    assert unrelated.metadata.get("superseded_by") is None


def test_verified_correction_does_not_invalidate_unknown_target(fresh_engine):
    from sme.models import Fact

    e = fresh_engine
    e.config.factversion.enabled = True
    e.config.factversion.correction_policy = "verified"
    old = e.add("用户喜欢喝咖啡", metadata={"fact_kind": "fact"})
    outcome = e.factversion.resolve(Fact("其实用户喜欢喝咖啡", kind="correction"), e)
    assert outcome == (None, True)
    assert "superseded_by" not in old.metadata


def test_similarity_floor_fills_slots_and_identifier_mode_is_exact(fresh_engine, monkeypatch):
    import numpy as np

    e = fresh_engine
    v = np.zeros(e.embeddings.dim)
    v[0] = 1
    off = np.roll(v, 1)
    monkeypatch.setattr(e.embeddings, "embed_query", lambda text: v)
    e.config.retrieval.keyword_weight = 1
    e.config.retrieval.vector_weight = 0
    e.config.retrieval.keyword_candidates = 8
    exact = e.add("错误码 ERR_9F73 可重启服务", embedding=off)
    longer = e.add("错误码 ERR_9F73_ALT", embedding=off)
    semantic = e.add("一般处理步骤", embedding=v)
    e.config.retrieval.min_similarity = 0.5
    assert [h.memory.id for h in e.search("ERR_9F73", top_k=1)] == [semantic.id]
    e.config.retrieval.similarity_policy = "exact_identifier"
    ids = {h.memory.id for h in e.search("ERR_9F73", top_k=5)}
    assert ids == {exact.id, semantic.id}
    assert longer.id not in ids


@pytest.mark.parametrize("module", ["factversion", "noise", "qapair"])
def test_two_hop_evidence_survives_post_processing(fresh_engine, module, monkeypatch):
    import numpy as np

    e = fresh_engine
    e.config.region.min_join_cosine = 0
    e.config.retrieval.keyword_weight = 0
    e.config.retrieval.vector_weight = 1
    getattr(e.config, module).enabled = True
    for name in vars(e.config.ranking):
        setattr(e.config.ranking, name, float(name == "semantic"))

    def vector(cos):
        result = np.zeros(e.embeddings.dim)
        result[:2] = [cos, np.sqrt(1-cos*cos)]
        return result

    monkeypatch.setattr(e.embeddings, "embed_query", lambda text: vector(1))
    seeds = [e.memory_manager.add_memory(f"Atlas entry {i}", embedding=vector(.99-i*.003))
             for i in range(40)]
    bridge = e.memory_manager.add_memory("Blue team", embedding=vector(.001))
    target = e.memory_manager.add_memory("/var/log/blue", embedding=vector(.4))
    e.graph.add_edge(seeds[0].id, bridge.id, "reference")
    e.graph.add_edge(bridge.id, target.id, "reference")

    def ids(depth):
        return [h.memory.id for h in e.search("Atlas", top_k=5, graph_expand=depth)]

    original = ids(0)
    assert target.id not in original and target.id not in ids(1)
    assert ids(2) == original[:4] + [target.id]


def test_region_threshold_mode_survives_round_trip(fresh_engine):
    from sme.config import SMEConfig

    e = fresh_engine
    e.embeddings.name = "non-hashing"
    e.config = SMEConfig.from_dict({"region": {"join_threshold_mode": "auto",
                                              "min_join_cosine": .70}})
    e._calibrate_region_threshold()
    assert e.config.region.min_join_cosine == .55
    e.config = SMEConfig.from_dict(e.config.to_dict())
    e.embeddings.name = "hashing"
    e._calibrate_region_threshold()
    assert e.config.region.min_join_cosine == .70


def test_identity_evidence_confirmation_recovery(fresh_engine, tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from sme.config import SMEConfig
    from sme.engine import SpatialMemoryEngine

    e = fresh_engine
    e.config.persistence.enabled = True
    e.config.extraction.store_assistant = True
    e.config.extraction.identity_mode = "interactive"
    answer = {"facts": [
        {"text": "我负责排查", "kind": "fact", "subject_ref": "speaker"},
        {"text": "张伟负责升级", "kind": "fact", "subject_ref": "entity", "subject_name": "张伟"},
        {"text": "编造的原文", "kind": "fact", "subject_ref": "speaker"},
    ]}
    monkeypatch.setattr(e.extraction, "llm", SimpleNamespace(
        configured=True, chat=lambda *a, **k: json.dumps(answer)))
    subjects = {"speaker": "assistant:a", "candidates": ["entity:colleague", "entity:friend"]}
    outcome = e.add_result("我负责排查，张伟负责升级", source="assistant", ns="project",
                           metadata={"identity_subjects": subjects})
    assert outcome.effects["identity"]["pending"] == [1]
    memory = outcome.memory
    assert len(memory.metadata["identity_evidence"]["facts"]) == 2
    assert [h.memory.id for h in e.search("排查", metadata_filters={"subject_key": "assistant:a"})] == [memory.id]
    client = TestClient(server.create_app(e, str(tmp_path / "config.json")))
    url = f"/memories/{memory.id}/identity/confirm"
    payload = {"index": 1, "revision": 0, "subject_key": "entity:colleague", "confirmed_by": "host:u"}
    assert client.post(url, json={**payload, "ns": "other"}).status_code == 404
    assert client.post(url, json={**payload, "ns": "project", "subject_key": "user:outsider"}).status_code == 422
    payload["ns"] = "project"
    confirmed = client.post(url, json=payload)
    assert confirmed.status_code == 200
    assert client.post(url, json=payload).json()["metadata"] == confirmed.json()["metadata"]
    assert client.post(url, json={**payload, "subject_key": "entity:friend"}).status_code == 409
    e.wal.close()
    restored = SpatialMemoryEngine(SMEConfig.from_dict(e.config.to_dict()))
    assert restored.load()
    state = restored.get(memory.id).metadata["identity_evidence"]
    assert state["revision"] == 1
    assert state["facts"][1]["subject_key"] == "entity:colleague"
    assert len(state["facts"][1]["confirmations"]) == 1
    assert restored.delete(memory.id)
    assert restored.get(memory.id) is None
    restored.wal.close()


def test_identity_mode_keeps_raw_without_inventing_facts(fresh_engine, monkeypatch):
    from types import SimpleNamespace
    e = fresh_engine
    e.config.extraction.identity_mode = "raw"
    calls = []
    monkeypatch.setattr(e.extraction, "llm", SimpleNamespace(
        configured=True, chat=lambda *a, **k: calls.append(1) or '{"facts":[]}'))
    r = e.add_result("保留原文", metadata={"identity_subjects": {"speaker": "user:u"}})
    assert r.memory.metadata["identity_evidence"]["speaker_id"] == "user:u"
    assert calls == []
    assert e.add_result("助手发言", source="assistant").status == "skipped"
    e.config.extraction.identity_mode = "conservative"
    assert e.add_result("没有可提取事实的原文").effects["identity"]["extraction"] == "no_facts"
    assert calls == [1]
    e.config.region.join_threshold_mode = "manual"
    e.embeddings.name = "non-hashing"
    e._calibrate_region_threshold()
    assert e.config.region.min_join_cosine == .70
