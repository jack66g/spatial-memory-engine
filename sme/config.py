"""Configuration for the Spatial Memory Engine.

Every subsystem is configurable. Sensible defaults make the engine runnable
out of the box with a deterministic offline hashing embedding provider.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EmbeddingConfig:
    provider: str = "hashing"  # hashing | openai | sentence-transformers
    model: str = "text-embedding-3-small"
    dim: int = 64
    base_url: str = ""          # e.g. https://api.openai.com/v1 or any compatible
    api_key: str = ""
    batch_size: int = 32
    normalize: bool = True
    # for the hashing fallback provider
    hash_factors: int = 3
    hash_window: int = 3        # n-gram window for the hashing embedding
    # 模型无关化（换 embedding = 换向量空间）：
    # revision 由用户在换模型时手动更换（配置中心可编辑）；engine 持久化时
    # 会把 provider/model/dim/mrl_dim 组合成 revision_stamp 一并写进快照，
    # load 时不一致即告警提示重建（SDK 直连软防护；REST PUT /config 有硬闸门）
    revision: str = ""          # 向量空间版本标记，换模型必须换 revision 并重建
    mrl_dim: int = 0            # MRL 截断维度：0=不截断；>0 且 < 原生维度时截前 N 维再 L2 归一
    hash_seed: int = 0          # hashing provider 种子（0=默认 42；测试/隔离空间用，未注册配置中心）
    revision_stamp: str = ""    # 引擎 save() 写入的自动组合标记（provider|model|dim|...），勿手工编辑
    query_prefix: str = ""      # query-only task instruction; documents unchanged


@dataclass
class RegionConfig:
    """Density-based region evolution tuning."""

    min_region_size: int = 3
    min_join_cosine: float = 0.70   # join a region when cos(centroid, v) >= this
    join_threshold_mode: str = "legacy"  # legacy | auto | manual
    split_threshold: int = 48      # members above this may trigger a split
    max_density: float = 120.0     # members / (1 + avg dist to centroid)
    merge_distance: float = 0.12   # centroid distance below which regions may merge
    neighbor_factor: float = 1.8   # neighbor edge if dist < (r1+r2)*factor
    auto_evolve: bool = True
    evolve_interval: int = 40      # run an evolution pass every N write ops
    # ANN acceleration (hnswlib optional; falls back to exact scanning)
    ann_enabled: bool = True
    ann_min_regions: int = 256     # use ANN once regions exceed this count


@dataclass
class RetrievalConfig:
    top_regions: int = 3
    region_options: list[int] = field(default_factory=lambda: [1, 3, 5])
    top_k: int = 10
    vector_weight: float = 0.60
    keyword_weight: float = 0.30
    metadata_weight: float = 0.10
    region_dampening: float = 0.10  # penalty for memories outside top regions
    summary_penalty: float = 0.5  # score multiplier for source="summary" (1.0 = off)
    # BM25 keyword channel: CJK 1-2 grams (iteration 1.2; English unaffected)
    cjk_bigram: bool = True
    # minimum candidate pool for hybrid scoring (iteration 2.2); the pool is
    # max(top_k * 2, candidate_window), so the default keeps top_k=10 behavior
    candidate_window: int = 20
    # hybrid channel normalization mode:
    #   minmax   = per-channel candidate-set min-max normalization; the dead
    #              metadata constant is dropped and its weight is folded
    #              proportionally into vector/keyword (0.6->2/3, 0.3->1/3).
    #              Default since the fusion A/B (3 seeds x 40 questions:
    #              sme_chat +2.5pp / sme_minimal +4.2pp, misled halved)
    #   weighted = legacy peak normalization (BM25 divides by the pool peak,
    #              vector uses (cos+1)/2, metadata adds a constant 0.1 shift),
    #              kept as the byte-identical compatibility tier
    fusion: str = "minmax"  # weighted | minmax
    keyword_candidates: int = 0  # independent BM25 recall; 0 preserves legacy pool
    min_similarity: float = -1.0  # raw cosine floor; -1 disables rejection
    similarity_policy: str = "strict"  # strict | exact_identifier
    query_cache_size: int = 128  # bounded query-vector LRU; 0 disables cache


@dataclass
class RankingConfig:
    """Weights of the final score. Must sum to 1.0."""

    semantic: float = 0.40
    importance: float = 0.12
    freshness: float = 0.10
    weight: float = 0.10
    decay: float = 0.08
    hit_count: float = 0.08
    recency: float = 0.06
    region: float = 0.06


@dataclass
class PolicyConfig:
    """Global switches.

    full_memory: True  -> record and keep everything, never filtered out.
                  False -> memories below importance_threshold are excluded.
    decay_enabled:     -> whether weight/importance decay over time.
    """

    full_memory: bool = True
    importance_threshold: float = 0.25
    decay_enabled: bool = True


@dataclass
class ReinforcementConfig:
    """Ebbinghaus-style reinforcement on memory hits."""

    hit_weight_delta: float = 0.10
    hit_importance_delta: float = 0.05
    max_weight: float = 5.0
    max_importance: float = 1.0
    min_importance: float = 0.0
    ebbinghaus_half_life_days: float = 7.0
    ebbinghaus_power: float = 1.2


@dataclass
class DecayConfig:
    half_life_days: float = 30.0
    max_weight_decay: float = 0.85   # weight can decay down to (1 - this)
    max_importance_decay: float = 0.85


@dataclass
class ConsolidationConfig:
    similarity_threshold: float = 0.50
    min_group_size: int = 3
    max_group_size: int = 12
    summary_source: str = "template"  # template | llm


@dataclass
class CompressionConfig:
    age_days_threshold: float = 3.0
    min_region_compact: int = 8
    summary_source: str = "template"


@dataclass
class LLMConfig:
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    model: str = "gpt-4o-mini"
    timeout: float = 60.0
    temperature: float = 0.3
    max_tokens: int = 1024
    reasoning_effort: str | None = None  # e.g. "none" for reasoning-capable models
    extra_headers: dict[str, str] = field(default_factory=dict)


@dataclass
class StorageConfig:
    path: str = "data/engine.json"
    autosave: bool = True
    autosave_interval: int = 100
    compress: bool = True
    backend: str = "json"  # json | sqlite (module 08, default json = v1 behavior)


# --------------------------------------------------------------------------- #
# v2 modules (v2 模块设计). Every module has `enabled` defaulting to False;
# with all modules disabled the engine behaves exactly like v1.
# --------------------------------------------------------------------------- #
@dataclass
class ExtractionConfig:
    """Module 01 - LLM/rules fact extraction on the write path."""

    enabled: bool = False
    mode: str = "llm"            # llm | rules | off
    store_assistant: bool = False  # AI answers are NOT stored by default
    identity_mode: str = "legacy"  # legacy | raw | conservative | interactive
    dedup_threshold: float = 0.92  # cosine above this => skip as duplicate
    fallback_rules: bool = True  # fall back to rules when LLM is unconfigured


@dataclass
class FactVersionConfig:
    """Module 05 - fact versioning and correction handling."""

    enabled: bool = False
    correct_markers: list[str] = field(
        default_factory=lambda: [
            "其实", "不对", "更正", "纠正", "说错", "搞错", "记错",
            "其实不是", "改一下", "不是的", "错了",
        ]
    )
    stale_penalty: float = 0.3      # score multiplier lost by superseded facts
    dedup_threshold: float = 0.92   # cosine for "same fact, repeated statement"
    correction_threshold: float = -1.0  # -1 selects the legacy provider threshold
    correction_policy: str = "compatible"  # compatible | verified


@dataclass
class NoiseConfig:
    """Module 06 - retrieval-side noise suppression."""

    enabled: bool = False
    dup_penalty: float = 0.5        # same-sentence repetition penalty
    template_penalty: float = 0.3   # n-gram template coverage penalty
    min_density: float = 0.10       # info-density floor below which penalize
    ngram_window: int = 4           # template n-gram size
    dup_window: int = 300           # how many memories are scanned for dup counts


@dataclass
class QAPairConfig:
    """Module 02 - question/answer pairs with direct replay."""

    enabled: bool = False
    max_age_days: float = 180.0
    answer_top_k: int = 3
    similarity_threshold: float = 0.85  # question-match cosine for replay


@dataclass
class FactGraphConfig:
    """Module 03 - entity/relation temporal knowledge graph."""

    enabled: bool = False
    extract_mode: str = "llm"       # llm | rules | off
    max_depth: int = 3
    hop_decay: float = 0.5
    max_entities: int = 50


@dataclass
class ProfileConfig:
    """Module 04 - per-user profile facts and snapshots."""

    enabled: bool = False
    snapshot_every: int = 50        # profile facts written before auto-snapshot
    top_facts: int = 20             # facts per snapshot
    boost_weight: float = 0.15      # retrieval boost for profile facts


@dataclass
class PersistenceConfig:
    """Module 07 - write-ahead log + periodic full checkpoints."""

    enabled: bool = False
    wal_path: str = ""              # empty => <storage.path>.wal
    checkpoint_every: int = 10      # full snapshot every N write ops
    # fsync（默认）= 每 append 一次 write+flush+fsync（现行为不变）；
    # grouped = 组提交：append 只进内存攒批，后台线程按 group_window_ms
    # 窗口合并落盘（文件模式合并 write+fsync；sqlite 攒批事务 +
    # PRAGMA synchronous=NORMAL）。其他值保持旧行为（write+flush 不 fsync）。
    sync_mode: str = "fsync"
    group_window_ms: int = 15       # grouped 攒批窗口（毫秒，1-200）


@dataclass
class MaintenanceConfig:
    """空闲期后台整理（sleep-time compute，Letta/Anthropic 路线）。

    background=True 时引擎构造即启动 daemon 维护线程：写活动静默
    idle_after_s 秒后，每 every_s 秒在引擎锁内依次执行 apply_decay /
    consolidate / compress，把记忆维护从写路径挪到空闲后台——长时间
    运行的服务不会在用户请求里卡顿做重活。默认 False = 零漂移
    （不启线程，一切照旧）。间隔实时读配置，改配置后下次唤醒生效。
    """

    background: bool = False      # 空闲整理开关（默认关 = 零行为变化）
    idle_after_s: float = 30.0    # 写活动静默多少秒才算空闲
    every_s: float = 300.0        # 空闲整理的执行周期（秒）


@dataclass
class ApiConfig:
    """Module 09 - REST server + SDK.

    The server is started explicitly via ``python -m sme.api`` (the legacy
    ``enabled`` flag was removed; the key is tolerated on old snapshots and
    simply ignored by ``from_dict``'s hasattr guard).
    """

    host: str = "127.0.0.1"
    port: int = 8000
    auth_token: str = ""


@dataclass
class ObservabilityConfig:
    """Module 10 - telemetry events and reports."""

    enabled: bool = False
    sample_rate: float = 1.0
    max_events: int = 20000


@dataclass
class ContextConfig:
    """Module 11 - layered context management."""

    enabled: bool = False
    budget_tokens: int = 4096
    reserve_profile: int = 500
    recent_rounds: int = 20


@dataclass
class RerankConfig:
    """Module 13 (optional) - cross-encoder re-ranking (iteration 2.3)."""

    enabled: bool = False
    model: str = "BAAI/bge-reranker-base"   # any CrossEncoder-compatible model
    top_n: int = 50                         # hits considered for re-ranking


@dataclass
class NamespaceConfig:
    """Module 12 - multi-user / multi-scene isolation."""

    enabled: bool = False
    default_ns: str = "default"


@dataclass
class VisualizationConfig:
    projection: str = "pca"  # pca | random | tsne(fallback to pca)
    figure_size: tuple[int, int] = (12, 9)
    dpi: int = 120
    color_map: str = "tab20"
    show_graph: bool = True


def _validate_field(section: str, field: str, value: object) -> None:
    """from_dict 入口走注册表校验（P3-15：零校验会让非法值延迟到深层崩溃）。

    只校验注册表里登记过的 path；None 一律放行（= 显式回退默认值，
    如 llm.reasoning_effort=None 是合法状态）。惰性导入避免环。
    豁免表 = 引擎语义上合法、仅 UI 口径收紧的字段（如测试用 every_s=0.1
    加速维护线程打点；注册表最小 1s 只是配置中心的输入约束）。
    """
    if value is None or f"{section}.{field}" in _FROMDICT_SKIP_VALIDATION:
        return
    from sme.config_items import ITEM_BY_PATH
    item = ITEM_BY_PATH.get(f"{section}.{field}")
    if item is None:
        return
    from sme.config_items import validate_value
    error = validate_value(item, value)
    if error:
        raise ValueError(f"config {section}.{field}: {error}")


# from_dict 校验豁免：引擎内部往返会合法携带、但低于注册表 UI 下限的字段
_FROMDICT_SKIP_VALIDATION = frozenset({
    "maintenance.every_s",   # 测试/高频打点用 0.1s；UI 下限 1s 仅为人工输入约束
})


@dataclass
class SMEConfig:
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    region: RegionConfig = field(default_factory=RegionConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    ranking: RankingConfig = field(default_factory=RankingConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    reinforcement: ReinforcementConfig = field(default_factory=ReinforcementConfig)
    decay: DecayConfig = field(default_factory=DecayConfig)
    consolidation: ConsolidationConfig = field(default_factory=ConsolidationConfig)
    compression: CompressionConfig = field(default_factory=CompressionConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    maintenance: MaintenanceConfig = field(default_factory=MaintenanceConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    # v2 modules (v2 模块设计) - all disabled by default
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    factversion: FactVersionConfig = field(default_factory=FactVersionConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    qapair: QAPairConfig = field(default_factory=QAPairConfig)
    factgraph: FactGraphConfig = field(default_factory=FactGraphConfig)
    profile: ProfileConfig = field(default_factory=ProfileConfig)
    persistence: PersistenceConfig = field(default_factory=PersistenceConfig)
    api: ApiConfig = field(default_factory=ApiConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    namespaces: NamespaceConfig = field(default_factory=NamespaceConfig)
    rerank: RerankConfig = field(default_factory=RerankConfig)
    seed: int | None = 42
    # keys explicitly present in the source dict (from_dict): used by
    # engine._calibrate_region_threshold to tell "user wrote 0.70" from
    # "default 0.70" (never serialized, runtime-only bookkeeping)
    _explicit_keys: set = field(default_factory=set, repr=False, compare=False)

    @classmethod
    def from_dict(cls, data: dict) -> "SMEConfig":
        """Build a config from a nested dict (JSON friendly)."""
        cfg = cls()
        mapping = {
            "embedding": EmbeddingConfig,
            "region": RegionConfig,
            "retrieval": RetrievalConfig,
            "ranking": RankingConfig,
            "policy": PolicyConfig,
            "reinforcement": ReinforcementConfig,
            "decay": DecayConfig,
            "consolidation": ConsolidationConfig,
            "compression": CompressionConfig,
            "llm": LLMConfig,
            "storage": StorageConfig,
            "maintenance": MaintenanceConfig,
            "visualization": VisualizationConfig,
            "extraction": ExtractionConfig,
            "factversion": FactVersionConfig,
            "noise": NoiseConfig,
            "qapair": QAPairConfig,
            "factgraph": FactGraphConfig,
            "profile": ProfileConfig,
            "persistence": PersistenceConfig,
            "api": ApiConfig,
            "observability": ObservabilityConfig,
            "context": ContextConfig,
            "namespaces": NamespaceConfig,
            "rerank": RerankConfig,
        }
        for key, ctor in mapping.items():
            if key in data and isinstance(data[key], dict):
                current = getattr(cfg, key)
                for k, v in data[key].items():
                    if hasattr(current, k):
                        _validate_field(key, k, v)
                        setattr(current, k, v)
                        cfg._explicit_keys.add(f"{key}.{k}")
        if "seed" in data:
            cfg.seed = data["seed"]
        return cfg

    def to_dict(self) -> dict:
        out: dict = {"seed": self.seed}
        for key in (
            "embedding",
            "region",
            "retrieval",
            "ranking",
            "policy",
            "reinforcement",
            "decay",
            "consolidation",
            "compression",
            "llm",
            "storage",
            "maintenance",
            "visualization",
            "extraction",
            "factversion",
            "noise",
            "qapair",
            "factgraph",
            "profile",
            "persistence",
            "api",
            "observability",
            "context",
            "namespaces",
            "rerank",
        ):
            out[key] = {k: v for k, v in getattr(self, key).__dict__.items()}
        return out
