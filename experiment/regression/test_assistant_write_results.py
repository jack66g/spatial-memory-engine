"""Assistant storage wiring, truthful results, compatibility and recovery."""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from fastapi.testclient import TestClient

from sme import SMEConfig, SpatialMemoryEngine, Memory, MemoryWriteSkippedWarning
from sme.api.client import MemoryClient
from sme.api.server import create_app
from sme.config_items import ITEM_BY_PATH
from sme.models import Fact


@pytest.fixture
def factory(tmp_path):
    engines = []
    def make(*, extraction=True, store=False, wal=False, qapair=False,
             backend="json", mode="fsync", path=None):
        c = SMEConfig()
        directory=tmp_path/str(len(engines));directory.mkdir(exist_ok=True)
        c.storage.path=str(path or directory/("state.db" if backend=="sqlite" else "state.json"))
        c.storage.backend=backend;c.storage.autosave=False;c.storage.compress=False
        c.extraction.enabled=extraction;c.extraction.mode="rules";c.extraction.store_assistant=store
        c.llm.base_url="";c.policy.decay_enabled=False;c.maintenance.background=False
        c.persistence.enabled=wal;c.persistence.checkpoint_every=100000;c.persistence.sync_mode=mode
        c.qapair.enabled=qapair
        e=SpatialMemoryEngine(c);engines.append(e);return e
    yield make
    for e in engines:e.wal.close()


def app_for(e,tmp_path):
    return TestClient(create_app(e,config_file=str(tmp_path/"config.json")))


def test_config_registered_exposed_saved_reloaded_and_rebuilt(factory,tmp_path):
    assert ITEM_BY_PATH["extraction.store_assistant"].default is False
    e=factory();client=app_for(e,tmp_path)
    groups=client.get("/config").json()["groups"]
    item=next(i for g in groups for i in g["items"] if i["path"]=="extraction.store_assistant")
    assert item["type"]=="bool" and item["value"] is False
    result=client.put("/config",json={"values":{"extraction.store_assistant":True},"save":True})
    assert result.json()["ok"] is True
    a=client.post("/memories",json={"text":"助手的项目编号是 ASSISTANT-ENABLE。","source":"assistant"}).json()
    assert a["stored"] and a["status"]=="stored"
    assert client.get("/memories/"+a["id"]).status_code==200
    c=SMEConfig.from_dict(json.loads((tmp_path/"config.json").read_text(encoding="utf-8")))
    assert c.extraction.store_assistant is True
    assert client.put("/config",json={"values":{"retrieval.top_k":7},"save":True}).json()["ok"]
    assert client.get("/memories/"+a["id"]).json()["source"]=="assistant"
    assert client.put("/config",json={"values":{"extraction.store_assistant":False}}).json()["ok"]
    b=client.post("/memories",json={"text":"助手的另一个项目编号是 ASSISTANT-DISABLE。","source":"assistant"}).json()
    assert b["status"]=="skipped" and b["id"] is None


@pytest.mark.parametrize("feature",["none","extraction","wal","qapair"])
@pytest.mark.parametrize("store",[False,True])
def test_explicit_outcome_and_legacy_basic_mode(factory,feature,store):
    e=factory(extraction=feature=="extraction",wal=feature=="wal",qapair=feature=="qapair",store=store)
    user=e.add_result("用户的独立项目编号是 USER-NEW。",source="user")
    assert user.stored and e.get(user.memory.id)
    result=e.add_result("助手的独立项目编号是 ASSISTANT-NEW。",source="assistant")
    expected=store or feature=="none"
    assert result.stored is expected
    if expected:
        assert result.memory.source=="assistant"
        assert result.to_dict()["id"] in e.memories
    else:
        assert result.to_dict()["id"] is None and result.reason=="assistant_storage_disabled"


def test_legacy_skip_warns_without_breaking_memory_return(factory):
    e=factory()
    with pytest.warns(MemoryWriteSkippedWarning,match="assistant_storage_disabled"):
        legacy=e.add("助手的项目编号是 LEGACY-SKIP。",source="assistant")
    assert isinstance(legacy,Memory) and e.get(legacy.id) is None


def test_skip_does_not_encode_or_create_fake_api_id(factory,tmp_path,monkeypatch):
    e=factory()
    monkeypatch.setattr(e.embeddings,"embed",lambda *_: (_ for _ in ()).throw(AssertionError("skip encoded")))
    c=app_for(e,tmp_path)
    body=c.post("/memories",json={"text":"助手的项目编号是 NO-ENCODE。","source":"assistant"}).json()
    assert body=={"id":None,"status":"skipped","stored":False,"reason":"assistant_storage_disabled","memory_ids":[],"effects":{}}
    assert not e.memories


def test_no_fact_and_question_reasons(factory):
    e=factory()
    assert e.add_result("哈哈").reason=="no_facts"
    assert e.add_result("你的项目代号是什么？").reason=="question_not_stored"


def test_duplicate_reports_existing_real_id_without_new_record(factory):
    e=factory(store=True)
    a=e.add_result("助手的项目编号是 REUSE-ONE。",source="assistant",ns="a")
    b=e.add_result("助手的项目编号是 REUSE-ONE。",source="assistant",ns="a")
    assert b.status=="reused" and b.stored and b.memory.id==a.memory.id
    assert b.memory_ids==[a.memory.id] and len(e.memories)==1
    c=e.add_result("助手的项目编号是 REUSE-ONE。",source="assistant",ns="b")
    assert c.status=="stored" and c.memory.id!=a.memory.id


def test_all_facts_and_raw_are_reported(factory,monkeypatch):
    e=factory();e.config.extraction.keep_raw=True
    monkeypatch.setattr(e.extraction,"extract",lambda *a,**kw:[Fact(text="用户住在北京"),Fact(text="用户喜欢养猫")])
    outcome=e.add_result("北京是用户长期居住的城市，同时用户喜欢饲养猫。")
    assert outcome.status=="stored" and len(outcome.memory_ids)>=2
    assert set(outcome.memory_ids)==set(e.memories)


def test_qa_effect_separate_from_ordinary_assistant_storage(factory):
    e=factory(qapair=True)
    q=e.add_result("你的项目代号是什么？",ns="a",conversation_id="c")
    a=e.add_result("我的项目代号是 QA-KEEP。",source="assistant",ns="a",conversation_id="c")
    assert not a.stored and a.effects=={"qapair_saved":True}
    assert e.qapair.count()==1 and e.get(q.memory.id)
    assert any("QA-KEEP" in h.memory.text for h in e.search("你的项目代号是什么？",ns="a",conversation_id="c"))


@pytest.mark.parametrize("backend",["json","sqlite"])
@pytest.mark.parametrize("mode",["fsync","grouped"])
def test_stored_assistant_and_qa_skip_survive_wal(factory,backend,mode):
    e=factory(store=True,wal=True,qapair=True,backend=backend,mode=mode)
    a=e.add_result("助手的项目代号是 WAL-REAL。",source="assistant",ns="a")
    e.save()
    e.config.extraction.store_assistant=False
    e.add_result("你的项目代号是什么？",ns="a",conversation_id="c")
    skipped=e.add_result("我的项目代号是 QA-WAL。",source="assistant",ns="a",conversation_id="c")
    assert skipped.effects.get("qapair_saved")
    e.wal.flush();e.wal.close()
    restored=factory(store=True,wal=True,qapair=True,backend=backend,mode=mode,path=e.config.storage.path)
    assert restored.load()
    assert restored.get(a.memory.id).source=="assistant"
    assert restored.qapair.count()==1
    assert all(m.text!="我的项目代号是 QA-WAL。" for m in restored.memories.values())


def test_batch_reports_stored_reused_skipped_with_small_results(factory,tmp_path):
    e=factory();c=app_for(e,tmp_path)
    body=c.post("/memories/batch",json={"memories":[
        {"text":"用户的项目编号是 BATCH-REAL。"},
        {"text":"用户的项目编号是 BATCH-REAL。"},
        {"text":"助手的项目编号是 BATCH-SKIP。","source":"assistant"}]}).json()
    assert (body["added"],body["reused"],body["dropped"],body["total"])==(1,1,1,3)
    assert [r["status"] for r in body["results"]]==["stored","reused","skipped"]
    assert body["results"][0]["id"]==body["results"][1]["id"]
    assert body["results"][2]["id"] is None
    assert all("embedding" not in r and "text" not in r for r in body["results"])


def test_public_client_preserves_status_fields(factory,tmp_path):
    e=factory();transport=app_for(e,tmp_path)
    client=MemoryClient(base_url="http://isolated-sme.test")
    client._client.close();client._client=transport
    try:
        result=client.add("助手的项目编号是 SDK-SKIP。",source="assistant")
        assert result["stored"] is False and result["id"] is None
    finally:transport.close()


def test_correction_preserves_assistant_source(factory):
    e=factory(store=True);e.config.factversion.enabled=True
    e.add_result("用户喜欢喝咖啡",source="assistant")
    result=e.add_result("其实用户不喜欢喝咖啡了",source="assistant")
    assert result.memory.source=="assistant"
    assert result.memory.metadata.get("supersedes")


def test_concurrent_outcomes_are_per_call(factory):
    e=factory()
    def worker(i):
        if i%2:return e.add_result("助手项目编号为 "+str(i),source="assistant")
        return e.add_result("用户独特项目编号为 "+str(i),ns=str(i))
    with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(worker,range(24)))
    assert all((r.status=="skipped")==(i%2==1) for i,r in enumerate(results))
    assert all(r.memory is None or e.get(r.memory.id) is r.memory for r in results)


@pytest.mark.parametrize("kind",["stored","reused","skipped","qa_only"])
def test_mcp_truthful_message_and_optional_source(monkeypatch,kind):
    import sme.mcp_server as m
    calls=[]
    def api(method,path,payload=None):
        calls.append((method,path,payload))
        if path=="/stats":return {"memories":{"total":1}}
        return {"id":"real" if kind in ["stored","reused"] else None,
                "stored":kind in ["stored","reused"],"status":"skipped" if kind=="qa_only" else kind,
                "reason":"assistant_storage_disabled","effects":{"qapair_saved":kind=="qa_only"}}
    monkeypatch.setattr(m,"_api",api)
    text=m.remember("助手的项目编号是 MCP-ONE。",source="assistant")
    assert calls[0][2]["source"]=="assistant"
    if kind in ["skipped","qa_only"]:
        assert "已记住" not in text and "未保存普通记忆" in text
    if kind=="qa_only":assert "问答对已保存" in text
    if kind=="reused":assert "已复用" in text


def test_mcp_legacy_response_must_resolve_id(monkeypatch):
    import sme.mcp_server as m
    from mcp.server.mcpserver.exceptions import ToolError
    def api(method,path,payload=None):
        if method=="POST":return {"id":"legacy-placeholder"}
        request=httpx.Request("GET","http://isolated-sme.test"+path)
        raise httpx.HTTPStatusError("missing",request=request,response=httpx.Response(404,request=request))
    monkeypatch.setattr(m,"_api",api)
    with pytest.raises(ToolError,match="未确认记忆入库"):
        m.remember("助手的旧服务记录。")
