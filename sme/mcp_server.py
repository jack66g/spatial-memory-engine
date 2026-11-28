"""SME 记忆插件的 MCP 服务器（stdio）。

把 Spatial Memory Engine 暴露为 Model Context Protocol 工具，供任意 MCP 宿主
（ZCode / Claude Code 等智能体）在会话中自动读写长期记忆：

    remember(text, tags, importance, ns)   写入一条记忆（决策/偏好/发现；ns 可选隔离）
    recall(query, top_k, ns)               语义检索记忆（返回 id 便于强化；ns 可选隔离视图）
    reinforce(memory_id)               标记"用上了"（Ebbinghaus 强化，越用越牢）
    memory_stats()                     引擎状态（记忆数/Region 数）

架构：本进程是薄代理，唯一数据落盘方是常驻的 REST 服务
（``python -m sme.api``，端口随配置 ``api.port``（缺省 8000），单写者，
自带热重建锁/WAL）。服务未运行时自动拉起（Windows 分离进程）并等待
就绪。这样主会话与多个子智能体各自 spawn 的 MCP 进程都指向同一个
记忆库，不会出现多进程并发写同一快照文件。

用法（宿主配置示例）::

    {"mcpServers": {"sme-memory": {
        "command": "python",
        "args": ["C:/path/to/sme/mcp_server.py"],
        "env": {"SME_MCP_PORT": "8000"}   # 可选，默认 8000（与 api.port 缺省一致；
                                          # 自定义 api.port 时需同设此变量）
    }}}
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if not __package__:
    sys.path.insert(0, REPO_ROOT)
from sme.storage.xlock import CrossProcessLockTimeout, xlock

_RAW_PORT = os.environ.get("SME_MCP_PORT", "8000")
try:
    _PORT = int(_RAW_PORT)
except ValueError:
    raise SystemExit(f"SME_MCP_PORT must be an integer, got: {_RAW_PORT!r}") from None
BASE_URL = f"http://127.0.0.1:{_PORT}"
# 回环直连：httpx 不读环境代理（trust_env=False），但不修改环境变量本身——
# 拉起的子服务要继承完整环境。模型已本地缓存，服务侧另设 HF_HUB_OFFLINE=1
# 跳过 HF 线上校验（无代理/断网时校验会超时重试拖死启动）。
_NO_ENV_PROXY = {"trust_env": False}
mcp = MCPServer(
    name="sme-memory",
    title="SME 长期记忆",
    description="Spatial Memory Engine 长期记忆：跨会话记住用户偏好、项目决策与工作流",
    instructions=(
        "会话开始时先 recall 恢复上下文（用户偏好/项目状态/待办）；"
        "出现新决策、新偏好、重要发现或用户纠正时立即 remember；"
        "用上了某条记忆后 reinforce 它。记忆永不删除，引擎自动融合近重复项。"
    ),
)


def _service_state(timeout: float) -> str:
    try:
        r = httpx.get(f"{BASE_URL}/health", timeout=timeout, **_NO_ENV_PROXY)
        return "ready" if r.status_code == 200 else "busy"
    except httpx.ConnectError:
        return "offline"
    except httpx.HTTPError:
        return "busy"


def _ensure_service(wait_seconds: float = 90.0) -> None:
    """Start at most one local service per port and report early child failures."""
    deadline = time.monotonic() + wait_seconds

    def probe() -> str:
        return _service_state(max(0.01, min(3, deadline - time.monotonic())))

    state = probe()
    if state == "ready":
        return
    if state == "busy":
        raise ToolError("SME 已监听，但暂未就绪，请稍后重试")
    if os.environ.get("SME_MCP_AUTO_START", "1").lower() in {"0", "false", "off"}:
        raise ToolError(f"SME 服务未运行：{BASE_URL}（MCP 自动启动已关闭）")
    run_dir = os.path.join(tempfile.gettempdir(), "sme-mcp")
    log_path = os.path.join(run_dir, f"service-{_PORT}.log")
    try:
        with xlock(os.path.join(run_dir, f"startup-{_PORT}"),
                   timeout=max(0, deadline - time.monotonic())):
            state = probe()
            if state == "ready":
                return
            if state == "busy":
                raise ToolError("SME 已监听，但暂未就绪，请稍后重试")
            if time.monotonic() >= deadline:
                raise ToolError("等待 SME 启动协调超时")
            child = _spawn_service(log_path)
            while time.monotonic() < deadline:
                code = child.poll()
                if code is not None:
                    if probe() == "ready":
                        return  # A separately managed service became ready.
                    raise ToolError(f"SME 子进程已退出（{code}），日志：{log_path}")
                if probe() == "ready":
                    return
                time.sleep(min(0.2, max(0, deadline - time.monotonic())))
            # Reap only the child we own before releasing the startup lock.
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=2)
            raise ToolError(f"SME 启动超时，日志：{log_path}")
    except CrossProcessLockTimeout as exc:
        if probe() == "ready":
            return
        raise ToolError("其他 MCP 正在启动 SME，请稍后重试") from exc
    except OSError as exc:
        raise ToolError(f"无法启动 SME：{exc}") from exc


def _spawn_service(log_path: str) -> subprocess.Popen:
    command = [sys.executable, "-m", "sme.api", "--port", str(_PORT)]
    config_path = os.environ.get("SME_CONFIG_PATH")
    if config_path:
        command += ["--config", os.path.abspath(config_path)]
    flags = 0
    popen_kwargs: dict = {}
    if os.name == "nt":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True
    with open(log_path, "ab") as log_fh:
        return subprocess.Popen(
            command, cwd=REPO_ROOT, creationflags=flags,
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
            stdout=log_fh, stderr=subprocess.STDOUT, close_fds=True,
            **popen_kwargs,
        )


def _api(method: str, path: str, payload: dict | None = None) -> dict:
    _ensure_service()
    token = os.environ.get("SME_MCP_AUTH_TOKEN") or os.environ.get("SME_API_AUTH_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    r = httpx.request(method, f"{BASE_URL}{path}", json=payload, headers=headers, timeout=300, **_NO_ENV_PROXY)
    if r.status_code in (401, 403):
        raise ToolError("SME authentication failed; check SME_MCP_AUTH_TOKEN / SME_API_AUTH_TOKEN")
    r.raise_for_status()
    return r.json()


@mcp.tool()
def remember(
    text: str,
    tags: list[str] | None = None,
    importance: float = 0.5,
    ns: str | None = None,
    conversation_id: str | None = None,
    source: str = "session",
    identity_subjects: dict | None = None,
) -> str:
    """写入一条长期记忆。用于：用户偏好/要求、项目决策、重要发现、工作流约定。

    Args:
        text: 记忆内容（一句话自包含，将来要能脱离上下文看懂）
        tags: 分类标签，如 ["user_pref"] / ["project","decision"] / ["todo"]
        importance: 0.3-0.9，用户明确要求/核心决策用高值
        ns: 可选命名空间（多 agent/多项目隔离）。传入后本条记忆只对
            同 ns 的检索可见；不传 = 全局共享（默认，与 v1 行为一致）
        source: 内容来源，默认 session 保持兼容；助手自述显式传 assistant，
            用户发言传 user。来源不等于事实主语。
        identity_subjects: 宿主确认的主体引用映射，可选。说话者用 speaker，
            候选用 candidates，不要从历史原文中猜造标识。
    """
    payload: dict = {
        "text": text, "tags": tags or [], "importance": importance, "source": source,
    }
    if ns is not None:
        payload["ns"] = ns
    if conversation_id is not None:
        payload["conversation_id"] = conversation_id
    if identity_subjects is not None:
        payload["metadata"] = {"identity_subjects": identity_subjects}
    d = _api("POST", "/memories", payload)
    if d.get("stored") is False or d.get("status") == "skipped":
        reason = {
            "assistant_storage_disabled": "助手发言存储未开启",
            "question_not_stored": "问题未作为普通记忆保存",
            "no_facts": "没有可保存的事实（可能被提取策略过滤）",
        }.get(d.get("reason"), d.get("reason") or "写入被跳过")
        effect = "；问答对已保存" if d.get("effects", {}).get("qapair_saved") else ""
        return f"未保存普通记忆：{reason}{effect}"
    mid = d.get("id") or (d.get("memory") or {}).get("id", "?")
    if not mid or mid == "?":
        raise ToolError("SME returned no stored memory ID")
    if "stored" not in d:
        # Older servers returned placeholder IDs on skips. Verify existence
        # instead of claiming success from an unverified legacy response.
        try:
            existing = _api("GET", f"/memories/{mid}")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                raise ToolError("SME 未确认记忆入库；旧服务可能返回了占位 ID，请检查配置或升级服务") from None
            raise
        if existing.get("id") != mid:
            raise ToolError("SME 未确认记忆入库：返回的 ID 无法核对")
    identity = d.get("effects", {}).get("identity")
    if identity:
        pending = identity.get("pending", [])
        suffix = f"，待确认片段 {pending}" if pending else ""
        return f"原文已保存 [{mid}]，提取状态 {identity['extraction']}{suffix}"
    n = _api("GET", "/stats").get("memories", {}).get("total", "?")
    if d.get("status") == "reused":
        return f"已复用已有记忆 [{mid}]（库内共 {n} 条）"
    return f"已记住 [{mid}]（库内共 {n} 条）：{text[:80]}"


@mcp.tool()
def recall(query: str, top_k: int = 3, ns: str | None = None,
           conversation_id: str | None = None) -> str:
    """语义检索长期记忆（口语化查询即可）。会话开始恢复上下文、工作中查"之前怎么定的"都用它。

    Args:
        query: 查询（如"用户对提交代码的要求" / "项目现在最重要的策略"）
        top_k: 返回条数（默认 3）
        ns: 可选命名空间——只检索该 ns 的记忆（隔离视图）。不传 = 全库
            （默认）。注意隔离是双向的：带 ns 检索看不到全局记忆，全局
            检索看得到带标签记忆（写入方决定归哪个空间）
    """
    payload: dict = {"text": query, "top_k": top_k}
    if ns is not None:
        payload["ns"] = ns
    if conversation_id is not None:
        payload["conversation_id"] = conversation_id
    d = _api("POST", "/memories/search", payload)
    results = d.get("results", [])
    if not results:
        return "（记忆库中无相关记忆）"
    lines = []
    for h in results:
        tags = ",".join(h.get("tags") or [])
        lines.append(
            f"[{h['id']}] score={h.get('score', 0):.2f} #{tags} {h['text']}"
        )
    return "\n".join(lines) + "\n（用上了某条就调 reinforce(memory_id) 强化它）"


@mcp.tool()
def reinforce(memory_id: str) -> str:
    """标记一条记忆"本次用上了"：Ebbinghaus 强化，越常用的记忆越牢固、排序越靠前。"""
    _api("POST", f"/memories/{memory_id}/hit")
    return f"已强化 {memory_id}"


@mcp.tool()
def memory_stats() -> str:
    """记忆库状态：记忆总数、Region 数、graph 边数、演化计数。"""
    d = _api("GET", "/stats")
    m = d.get("memories", {})
    r = d.get("regions", {})
    return (
        f"记忆 {m.get('total', '?')} 条（活跃 {m.get('active', '?')} / 归档 "
        f"{m.get('archived', '?')}），Region {r.get('count', '?')} 个，"
        f"graph 边 {d.get('graph_edges', 0)}，splits={d.get('splits', 0)} "
        f"merges={d.get('merges', 0)}"
    )


if __name__ == "__main__":
    _ensure_service()
    mcp.run(transport="stdio")
