"""Two-stage retrieval.

Stage 1 - Region Retrieval: rank spatial regions by query relevance.
Stage 2 - Memory Retrieval: hybrid search INSIDE the top regions.

The hybrid memory search combines:
    - vector similarity  (embedding cosine)
    - keyword similarity (BM25-style, IDF weighted token overlap)
    - metadata filter    (exact match on the query's metadata filters)
    - region contribution (memories in better regions get a boost)

The final ranking then applies the MemoryRanker (semantic / importance /
freshness / weight / decay / hits / recency / region).

Hybrid scoring inside a region:
    hybrid = vector_weight * vector_score
           + keyword_weight * keyword_score
           + metadata_weight * metadata_match

Normalization modes (``retrieval.fusion``):
    minmax (default): each channel is min-max normalized inside the current
        candidate pool ((s-min)/(max-min), all-equal pool -> 0.5). This
        removes the absolute peak anchoring (the pool's weakest keyword
        match no longer ties the strongest at 1.0 whenever it happens to
        top the pool) and the (cos+1)/2 compression that hands orthogonal
        documents a free 0.5 vector score. The metadata channel is dropped
        (it is a constant 1.0 offset after pre-filtering - a dead signal
        for ordering) and its weight is folded proportionally into
        vector/keyword.
    weighted (legacy compatibility): BM25 scores are divided by the pool
        peak, vector uses the linear (cos+1)/2 map, metadata adds a
        constant shift. Kept byte-identical for compatibility.

Graph expansion (optional ``graph_expand`` hops): the memory graph is
walked from the final top-k with a Personalized PageRank (HippoRAG 2
route) - teleport mass returns to the vector hits proportionally to
their hybrid scores, so a node linked from MANY relevant memories
surfaces even several hops out, where the depth-penalized BFS buries it
under shallow noisy edges. The legacy BFS survives as the control path
(``_graph_expand_bfs``) and as the tiny-graph fallback.
"""

from __future__ import annotations

import math
import re
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, Optional

import numpy as np

from sme.config import RetrievalConfig
from sme.models import RegionHit, SearchHit
from sme.modules.identity import IDENTITY_KEY
from sme.retrieval.ranking import MemoryRanker
from sme.utils import cosine_similarity, now, tokenize

WEIGHTED = "weighted"
MINMAX = "minmax"

# --- Personalized PageRank expansion (HippoRAG 2 route) ------------------- #
_PPR_DAMPING = 0.85   # walk-vs-teleport balance (HippoRAG 2 default)
_PPR_MAX_ITERS = 20   # power-iteration step cap (d^20 ~= BFS depth-20 decay)
_PPR_TOL = 1e-6       # L1 convergence threshold (early exit)
_PPR_NODE_CAP = 500   # subgraph node cap: large-graph explosion guard
_PPR_MIN_EDGES = 5    # below this edge count the stationary distribution is
                      # statistically meaningless -> degenerate to the BFS


@dataclass
class SearchQuery:
    text: str
    top_k: int = 10
    top_regions: Optional[int] = None
    metadata_filters: dict[str, Any] = field(default_factory=dict)
    tags: Optional[list[str]] = None
    include_archived: bool = False
    region_retrieval: Optional[str] = None  # top1 | top3 | top5
    graph_expand: int = 0  # walk the memory graph for related memories (0=off)
    conversation_id: Optional[str] = None  # limits QA replay, not ordinary memories
    include_history: bool = False  # bypass current-version preference


class BM25Index:
    """Incremental BM25-style keyword index over memory texts.

    Document-frequency statistics are maintained incrementally on
    add/remove, so query-time scoring is O(candidates x query tokens)
    with no full rebuild (unlike the previous set_documents design).
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75,
                 cjk_bigram: bool = True) -> None:
        self.k1 = k1
        self.b = b
        self.cjk_bigram = cjk_bigram  # CJK 1-2 gram tokenization (iteration 1.2)
        self._doc_tokens: dict[str, list[str]] = {}
        self._df: dict[str, int] = {}
        self._postings: dict[str, set[str]] = {}
        self._sum_len = 0
        self._n_docs = 0

    @property
    def n_docs(self) -> int:
        return self._n_docs

    def _tok(self, text: str) -> list[str]:
        return tokenize(text, cjk_bigram=self.cjk_bigram)

    def set_documents(self, documents: dict[str, str]) -> None:
        """Replace the whole index (used after deserialization)."""
        self._doc_tokens = {mid: self._tok(text) for mid, text in documents.items()}
        self._df = {}
        self._postings = {}
        self._sum_len = 0
        self._n_docs = 0
        for mid, toks in self._doc_tokens.items():
            self._n_docs += 1
            self._sum_len += len(toks)
            for tok in set(toks):
                self._df[tok] = self._df.get(tok, 0) + 1
                self._postings.setdefault(tok, set()).add(mid)

    def add_document(self, memory_id: str, text: str) -> None:
        toks = self._tok(text)
        old = self._doc_tokens.get(memory_id)
        if old is not None:
            for tok in set(old):
                self._df[tok] -= 1
                if self._df[tok] <= 0:
                    self._df.pop(tok, None)
                posting = self._postings.get(tok)
                if posting is not None:
                    posting.discard(memory_id)
                    if not posting:
                        self._postings.pop(tok, None)
            self._sum_len -= len(old)
        else:
            self._n_docs += 1
        self._doc_tokens[memory_id] = toks
        self._sum_len += len(toks)
        for tok in set(toks):
            self._df[tok] = self._df.get(tok, 0) + 1
            self._postings.setdefault(tok, set()).add(memory_id)

    def remove_document(self, memory_id: str) -> None:
        old = self._doc_tokens.pop(memory_id, None)
        if old is None:
            return
        self._n_docs -= 1
        self._sum_len -= len(old)
        for tok in set(old):
            self._df[tok] -= 1
            if self._df[tok] <= 0:
                self._df.pop(tok, None)
            posting = self._postings.get(tok)
            if posting is not None:
                posting.discard(memory_id)
                if not posting:
                    self._postings.pop(tok, None)

    @property
    def _avg_len(self) -> float:
        return self._sum_len / max(1, self._n_docs)

    def scores(self, query_tokens: list[str], memory_ids: list[str],
               normalize: bool = True) -> dict[str, float]:
        """Score the given memories against the query tokens.

        ``normalize=True`` (default) divides by the pool peak - the legacy
        weighted-fusion behavior, kept byte-identical. ``normalize=False``
        returns raw BM25 scores so the caller can apply its own (min-max)
        normalization under the ``minmax`` fusion mode.
        """
        out: dict[str, float] = {mid: 0.0 for mid in memory_ids}
        if not query_tokens or not memory_ids:
            return out
        # inverted-index pruning: only documents containing at least one
        # query token can have a non-zero score
        candidate_set: set[str] | None = None
        for qt in query_tokens:
            post = self._postings.get(qt)
            if not post:
                continue
            if candidate_set is None:
                candidate_set = set(post)
            else:
                candidate_set.update(post)
        if not candidate_set:
            return out
        requested = set(memory_ids)
        to_score = requested & candidate_set
        if not to_score:
            return out

        avg_len = self._avg_len
        n_docs = self._n_docs
        df = self._df
        # hoist the per-token idf (independent of the candidate document)
        idf: dict[str, float] = {}
        for qt in query_tokens:
            idf[qt] = math.log(
                1 + (n_docs - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5)
            )
        for mid in to_score:
            toks = self._doc_tokens.get(mid, [])
            doc_len = len(toks)
            freq: dict[str, int] = {}
            for t in toks:
                freq[t] = freq.get(t, 0) + 1
            score = 0.0
            for qt in query_tokens:
                f = freq.get(qt, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * doc_len / max(avg_len, 1))
                score += idf[qt] * (f * (self.k1 + 1)) / max(denom, 1e-9)
            out[mid] = score
        if normalize and max(out.values()) > 0:
            peak = max(out.values())
            out = {k: v / peak for k, v in out.items()}
        return out

    def top_candidates(self, text: str, limit: int, allows) -> list[str]:
        """Independent lexical recall, filtered before spending the budget."""
        tokens = self._tok(text)
        ids = set()
        for token in tokens:
            ids.update(self._postings.get(token, ()))
        eligible = [mid for mid in ids if allows(mid)]
        scores = self.scores(tokens, eligible, normalize=False)
        return sorted((mid for mid in eligible if scores[mid] > 0),
                      key=lambda mid: (-scores[mid], mid))[:limit]


class TwoStageRetriever:
    def __init__(self, config: RetrievalConfig, ranker: MemoryRanker) -> None:
        self.config = config
        self.ranker = ranker
        self.bm25 = BM25Index(cjk_bigram=config.cjk_bigram)
        self._query_cache = OrderedDict()
        self._query_cache_lock = threading.Lock()

    def prepare_query(self, provider, text: str) -> np.ndarray:
        """Cache vectors only, never memory hits; writes cannot stale results."""
        limit = max(0, self.config.query_cache_size)
        try:
            provider_ref = weakref.ref(provider)
        except TypeError:
            # A non-weakrefable custom provider remains usable, uncached.
            provider_ref = None
            limit = 0
        key = (id(provider), getattr(provider, "query_prefix", ""), text)
        if limit:
            with self._query_cache_lock:
                cached = self._query_cache.get(key)
                if cached is not None and cached[0]() is provider:
                    self._query_cache.move_to_end(key)
                    while len(self._query_cache) > limit:
                        self._query_cache.popitem(last=False)
                    return cached[1]
        encode = getattr(provider, "embed_query", provider.embed_one)
        vector = np.asarray(encode(text)).copy()
        vector.setflags(write=False)
        with self._query_cache_lock:
            if limit:
                # Identity is verified through a weakref: cached vectors must
                # neither pin an old multi-GB model nor match a reused id.
                self._query_cache[key] = (provider_ref, vector)
                self._query_cache.move_to_end(key)
            while len(self._query_cache) > limit:
                self._query_cache.popitem(last=False)
        return vector

    # ------------------------------------------------------------------ #
    def refresh_keywords(self, engine: object) -> None:
        # keep the tokenizer in sync with the (possibly re-bound) config
        self.bm25.cjk_bigram = self.config.cjk_bigram
        texts = {
            mid: m.text
            for mid, m in engine.memories.items()
            if not m.archived
        }
        self.bm25.set_documents(texts)

    def index_memory(self, memory: object) -> None:
        """Incrementally add/update a memory in the keyword index."""
        if memory.archived:
            self.bm25.remove_document(memory.id)
        else:
            self.bm25.add_document(memory.id, memory.text)

    def drop_memory(self, memory_id: str) -> None:
        self.bm25.remove_document(memory_id)

    def warm_keywords(self, engine: object) -> None:
        """Build the global keyword index once (after load / import)."""
        if self.bm25.n_docs > 0 or not engine.memories:
            return
        self.refresh_keywords(engine)

    # ------------------------------------------------------------------ #
    def search(self, engine: object, query: SearchQuery,
               query_vector: Optional[np.ndarray] = None,
               *, output_k: int | None = None) -> list[SearchHit]:
        """Two-stage search: regions first, then memories inside them."""
        ref = now()
        self.warm_keywords(engine)
        query_vec = (self.prepare_query(engine.embeddings, query.text)
                     if query_vector is None else query_vector)

        # stage 1: region retrieval
        # explicit query override -> region_retrieval string -> config default
        k_regions = query.top_regions
        if k_regions is None and query.region_retrieval:
            try:
                k_regions = int(query.region_retrieval.replace("top", ""))
            except ValueError:
                k_regions = None
        if k_regions is None:
            k_regions = self.config.top_regions
        region_hits = engine.space.query_regions(query_vec, k_regions)

        # stage 2: hybrid memory retrieval inside candidate regions
        candidate_ids: set[str] = set()
        region_scores: dict[str, float] = {
            hit.region.id: hit.score for hit in region_hits
        }
        # metadata/tags/ns 过滤必须前移到候选收集阶段（而不是只在最终
        # 结果上过滤）：Region 是跨命名空间聚合的，top-N Region 可能全是
        # 别人的记忆——若不在此过滤，candidate_ids 会被过滤后必然出局的
        # 记忆填满，补全池不触发，多用户检索直接饿死为 0 命中。
        has_filters = bool(query.metadata_filters) or bool(query.tags)
        for rhit in region_hits:
            if has_filters:
                candidate_ids.update(
                    mid
                    for mid in engine.space.candidates_in_region(rhit.region.id)
                    if mid in engine.memories
                    and self._metadata_matches(
                        engine.memories[mid], query.metadata_filters
                    )
                    and self._tags_match(engine.memories[mid], query.tags)
                )
            else:
                candidate_ids.update(
                    engine.space.candidates_in_region(rhit.region.id)
                )

        # budgeted global supplement: always add the best globally-similar
        # memories so a strong memory inside a mediocre region is never
        # missed by the region gate. The pool target is max(top_k*2,
        # candidate_window) (iteration 2.2): template sentences crowding the
        # top-k no longer cut off a real memory that ranks just outside.
        pool_target = max(query.top_k * 2, self.config.candidate_window)
        if len(candidate_ids) < pool_target:
            budget = pool_target - len(candidate_ids)
            pool = [
                (mid, m)
                for mid, m in engine.memories.items()
                if mid not in candidate_ids
                and (not m.archived or query.include_archived)
                and (engine.policy.allows_retrieval(m) or query.include_archived)
                and m.embedding is not None
                # 补全池同样带过滤：否则预算被别人记忆吃光，自己的相关
                # 记忆根本进不了候选集
                and (
                    not has_filters
                    or (
                        self._metadata_matches(m, query.metadata_filters)
                        and self._tags_match(m, query.tags)
                    )
                )
            ]
            if pool:
                pool_ids = [mid for mid, _ in pool]
                q = query_vec.reshape(1, -1)
                # chunked matmul: identical results, bounded peak memory even
                # when the global supplement has to scan a very large store
                sims = np.empty(len(pool), dtype=np.float64)
                step = 4096
                for start in range(0, len(pool), step):
                    part = pool[start : start + step]
                    mat = np.stack([m.embedding for _, m in part])
                    mat = mat / np.clip(
                        np.linalg.norm(mat, axis=1, keepdims=True), 1e-12, None
                    )
                    sims[start : start + len(part)] = (mat @ q.T).reshape(-1)
                order = np.argsort(sims)[::-1][:budget]
                for idx in order:
                    mid = pool_ids[int(idx)]
                    candidate_ids.add(mid)
                    rid = engine.space.region_for(mid)
                    # these memories come from unranked regions, so they get
                    # the flat dampening boost (keyed by their region id)
                    region_scores.setdefault(rid or "", self.config.region_dampening)

        if self.config.keyword_candidates > 0 and self.config.keyword_weight > 0:
            def allows(mid):
                m = engine.memories.get(mid)
                return m is not None and (not m.archived or query.include_archived) and (
                    engine.policy.allows_retrieval(m) or query.include_archived
                ) and self._metadata_matches(m, query.metadata_filters) and self._tags_match(m, query.tags)
            for mid in self.bm25.top_candidates(query.text, self.config.keyword_candidates, allows):
                candidate_ids.add(mid)
                rid = engine.space.region_for(mid)
                region_scores.setdefault(rid or "", self.config.region_dampening)

        if not candidate_ids:
            return []

        candidates = [engine.memories[mid] for mid in candidate_ids]
        candidates = [m for m in candidates if not m.archived or query.include_archived]
        # apply the global memory policy (full_memory / importance filter);
        # archived memories may bypass it when explicitly requested
        candidates = [
            m
            for m in candidates
            if engine.policy.allows_retrieval(m) or query.include_archived
        ]

        # metadata + tag filters
        candidates = [
            m
            for m in candidates
            if self._metadata_matches(m, query.metadata_filters)
            and self._tags_match(m, query.tags)
        ]

        # hybrid scores
        vector_scores = self._vector_scores(query_vec, candidates)
        keyword_scores = self._keyword_scores(query.text, candidates)
        metadata_matches = {
            m.id: self._metadata_matches(m, query.metadata_filters) for m in candidates
        }

        scored: list[SearchHit] = []
        for memory in candidates:
            vector_score = vector_scores.get(memory.id, 0.0)
            keyword_score = keyword_scores.get(memory.id, 0.0)
            region_id = engine.space.region_for(memory.id) or ""
            region_score = region_scores.get(region_id, 0.0)
            meta_score = 1.0 if metadata_matches.get(memory.id) else 0.0

            hybrid = self._hybrid(vector_score, keyword_score, meta_score)
            final, _ = self.ranker.score(
                memory,
                query_vec,
                region_score,
                engine,
                reference=ref,
                semantic=hybrid,
                detailed=False,
            )
            if memory.source == "summary":
                # summary memories are navigation aids: keep them retrievable
                # but let real facts outrank their generic template text
                final *= self.config.summary_penalty
            scored.append(
                SearchHit(
                    memory=memory,
                    score=final,
                    region_id=region_id,
                    region_score=region_score,
                    keyword_score=round(keyword_score, 4),
                    vector_score=round(vector_score, 4),
                    metadata_match=metadata_matches.get(memory.id, True),
                )
            )

        scored.sort(key=lambda hit: hit.score, reverse=True)
        if self.config.min_similarity > -1:
            scored = [h for h in scored if self.passes_similarity(query, query_vec, h.memory)]
        top = scored[: query.top_k]
        # graph expansion: pull in memories that are graph-related to the
        # hits even when their embeddings are far from the query (P0)
        if query.graph_expand > 0 and engine.graph.edges:
            if output_k is not None and output_k < query.top_k:
                expansion_query = replace(query, top_k=output_k)
                expanded = self._graph_expand(
                    engine, expansion_query, top[:output_k], scored, query_vec, region_scores, ref,
                )
                additions = {hit.memory.id: hit for hit in expanded if hit.graph_expanded}
                if additions:
                    top = [hit for hit in top if hit.memory.id not in additions]
                    top.extend(additions.values())
                    top.sort(key=lambda hit: hit.score, reverse=True)
            else:
                top = self._graph_expand(engine, query, top, scored, query_vec, region_scores, ref)
        # compute the transparent breakdown only for the final top-k
        for hit in top:
            _, breakdown = self.ranker.score(
                hit.memory,
                query_vec,
                hit.region_score,
                engine,
                reference=ref,
                semantic=self._hybrid(
                    hit.vector_score,
                    hit.keyword_score,
                    1.0 if hit.metadata_match else 0.0,
                ),
                detailed=True,
            )
            if hit.memory.source == "summary":
                # keep breakdown.final consistent with the scored (penalized) score
                breakdown.final *= self.config.summary_penalty
            hit.breakdown = breakdown
        return top

    def passes_similarity(self, query: SearchQuery, vec: np.ndarray, memory: object) -> bool:
        floor = self.config.min_similarity
        if floor <= -1:
            return True
        if memory.embedding is not None and cosine_similarity(vec, memory.embedding) >= floor:
            return True
        identifier = query.text.strip()
        if (self.config.similarity_policy != "exact_identifier" or self.config.keyword_weight <= 0
                or not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*[-_][A-Za-z0-9_-]+", identifier)
                or not any(c.isdigit() for c in identifier)):
            return False
        return re.search(r"(?<![A-Za-z0-9_-])" + re.escape(identifier) + r"(?![A-Za-z0-9_-])",
                         memory.text, flags=re.IGNORECASE) is not None

    # ------------------------------------------------------------------ #
    def _graph_expand(
        self,
        engine: object,
        query: SearchQuery,
        top: list[SearchHit],
        scored: list[SearchHit],
        query_vec: np.ndarray,
        region_scores: dict[str, float],
        ref: float,
    ) -> list[SearchHit]:
        """Route the graph expansion.

        Personalized PageRank (HippoRAG 2 route) is the main path; the
        legacy BFS survives in ``_graph_expand_bfs`` as the control path
        for A/B comparison and as the tiny-graph fallback.
        """
        if query.graph_expand <= 0:
            return top
        return self._graph_expand_ppr(
            engine, query, top, scored, query_vec, region_scores, ref
        )

    # ------------------------------------------------------------------ #
    def _graph_expand_bfs(
        self,
        engine: object,
        query: SearchQuery,
        top: list[SearchHit],
        scored: list[SearchHit],
        query_vec: np.ndarray,
        region_scores: dict[str, float],
        ref: float,
    ) -> list[SearchHit]:
        """BFS the memory graph from the current hits (depth-gated).

        Expanded memories are scored with the same hybrid pipeline but their
        final score is decayed by 0.5**depth so related-but-far memories
        surface without drowning the vector-similar ones. The expansion is
        capped so a dense neighbor graph cannot explode the candidate pool.
        Control path for ``_graph_expand_ppr``; kept as the tiny-graph
        fallback (< ``_PPR_MIN_EDGES`` edges in the walkable subgraph).
        """
        if query.graph_expand <= 0:
            return top
        # only the final top-k counts as "already surfaced"; a memory that
        # was scored but lost the ranking may still be rescued by the graph
        included: set[str] = {h.memory.id for h in top}
        expanded: list[tuple[str, int]] = []
        seen: set[str] = set(included)
        frontier = [h.memory.id for h in top]
        cap = max(query.top_k * 6, 30)
        for depth in range(1, query.graph_expand + 1):
            if len(expanded) >= cap:
                break
            nxt: list[str] = []
            for mid in frontier:
                for nb in engine.graph.neighbors_of(mid):
                    if nb in seen or nb not in engine.memories:
                        continue
                    nb_memory = engine.memories[nb]
                    if not self.visible(engine, nb_memory, query):
                        # Ineligible nodes cannot relay the chain.
                        seen.add(nb)
                        continue
                    seen.add(nb)
                    expanded.append((nb, depth))
                    nxt.append(nb)
                    if len(expanded) >= cap:
                        break
                if len(expanded) >= cap:
                    break
            frontier = nxt
            if not frontier:
                break

        depth_by_id = dict(expanded)
        new_mems = [engine.memories[mid] for mid in depth_by_id]
        new_mems = [
            m
            for m in new_mems
            if (not m.archived or query.include_archived)
            and (engine.policy.allows_retrieval(m) or query.include_archived)
            and self._metadata_matches(m, query.metadata_filters)
            and self._tags_match(m, query.tags)
        ]
        if not new_mems:
            return top

        vector_scores = self._vector_scores(query_vec, new_mems)
        keyword_scores = self._keyword_scores(query.text, new_mems)
        hits: list[SearchHit] = []
        for memory in new_mems:
            depth = depth_by_id[memory.id]
            rid = engine.space.region_for(memory.id) or ""
            region_score = region_scores.get(rid, self.config.region_dampening)
            vector_score = vector_scores.get(memory.id, 0.0)
            keyword_score = keyword_scores.get(memory.id, 0.0)
            meta_score = 1.0 if self._metadata_matches(memory, query.metadata_filters) else 0.0
            hybrid = self._hybrid(vector_score, keyword_score, meta_score)
            final, _ = self.ranker.score(
                memory,
                query_vec,
                region_score,
                engine,
                reference=ref,
                semantic=hybrid,
                detailed=False,
            )
            final *= 0.5 ** depth  # depth decay: hops lose relevance
            if memory.source == "summary":
                # summary penalty applies to graph-recovered nodes too
                final *= self.config.summary_penalty
            hits.append(
                SearchHit(
                    memory=memory,
                    score=final,
                    region_id=rid,
                    region_score=region_score,
                    keyword_score=round(keyword_score, 4),
                    vector_score=round(vector_score, 4),
                    metadata_match=meta_score > 0,
                    graph_expanded=True,
                )
            )
        if self.config.min_similarity > -1:
            hits = [h for h in hits if self.passes_similarity(query, query_vec, h.memory)]
        if not hits:
            return scored[: query.top_k]
        hits.sort(key=lambda hit: hit.score, reverse=True)
        # reserve a few top-k slots for expanded memories: pure score-based
        # merging would starve graph-recovered nodes (their decayed scores
        # are far below vector hits), so at least `reserved` slots always
        # surface related-but-far memories. top_k < 5 时 reserved 会至少为 1，
        # 但不能吃掉全部直接命中槽位（top_k=1 时曾把精确匹配整个挤掉）。
        reserved = max(1, query.top_k // 5)
        reserved = min(reserved, max(0, query.top_k - 1))
        merged = scored[: max(0, query.top_k - reserved)] + hits[:reserved]
        merged.sort(key=lambda hit: hit.score, reverse=True)
        return merged[: query.top_k]

    # ------------------------------------------------------------------ #
    def _graph_expand_ppr(
        self,
        engine: object,
        query: SearchQuery,
        top: list[SearchHit],
        scored: list[SearchHit],
        query_vec: np.ndarray,
        region_scores: dict[str, float],
        ref: float,
    ) -> list[SearchHit]:
        """Personalized-PageRank graph expansion (HippoRAG 2 route).

        The final top-k hits personalize the walk: teleport mass returns to
        the seeds proportionally to their hybrid scores and edge weights
        normalize into transition probabilities, so a node linked from MANY
        relevant memories accumulates mass even several hops out - exactly
        the signal the BFS 0.5**depth penalty buries under shallow noisy
        edges. Output contract matches the BFS path: same hybrid + ranker
        pipeline, same top_k//5 reserved-slot merge. Only the decay factor
        differs - the strongest PPR expansion decays exactly like a BFS
        depth-1 node (x0.5 anchor) and the rest scale by relative PPR mass,
        so both paths' multipliers live on the same [0, 0.5] scale.
        """
        if query.graph_expand <= 0:
            return top

        # seeds: personalization weights = hybrid scores of the direct hits
        seed_w: dict[str, float] = {}
        for hit in top:
            hybrid = self._hybrid(
                hit.vector_score,
                hit.keyword_score,
                1.0 if hit.metadata_match else 0.0,
            )
            seed_w[hit.memory.id] = (
                seed_w.get(hit.memory.id, 0.0) + max(hybrid, 0.0)
            )
        if not seed_w:
            return top
        total = sum(seed_w.values())
        if total <= 0.0:
            # all-zero hybrids: uniform personalization over the seeds
            seed_w = {mid: 1.0 for mid in seed_w}
            total = float(len(seed_w))

        # walkable subgraph: BFS collection within the graph_expand hop
        # budget; the frontier starts at the BEST seed, so hitting the node
        # cap starves the LOW-score seeds' neighborhoods first
        nodes = self._ppr_subgraph(
            engine, query, sorted(seed_w, key=lambda m: seed_w[m], reverse=True)
        )

        # weighted undirected adjacency over the subgraph (parallel edges of
        # any kind aggregate; the walk treats every edge type as a relay)
        node_set = set(nodes)
        adj: dict[str, dict[str, float]] = {mid: {} for mid in nodes}
        n_edges = 0
        for edge in engine.graph.edges:
            src, dst = edge.source, edge.target
            if src not in node_set or dst not in node_set:
                continue
            w = max(float(edge.weight), 0.0)
            adj[src][dst] = adj[src].get(dst, 0.0) + w
            adj[dst][src] = adj[dst].get(src, 0.0) + w
            n_edges += 1
        if n_edges < _PPR_MIN_EDGES:
            # too little structure for a stable stationary distribution -
            # degenerate to the BFS control path (byte-identical behavior)
            return self._graph_expand_bfs(
                engine, query, top, scored, query_vec, region_scores, ref
            )

        ppr = self._ppr_rank(nodes, adj, seed_w, total)

        # score the expansion candidates through the BFS-path pipeline
        included: set[str] = {h.memory.id for h in top}
        cand = [
            mid
            for mid in nodes
            if mid not in included and ppr.get(mid, 0.0) > 0.0
        ]
        new_mems = [engine.memories[mid] for mid in cand]
        new_mems = [
            m
            for m in new_mems
            if (not m.archived or query.include_archived)
            and (engine.policy.allows_retrieval(m) or query.include_archived)
            and self._metadata_matches(m, query.metadata_filters)
            and self._tags_match(m, query.tags)
        ]
        if not new_mems:
            return top

        # decay anchor: the highest-mass expansion decays exactly like a
        # BFS depth-1 node; weaker mass scales it down on the same scale
        peak = max(ppr[m.id] for m in new_mems)

        vector_scores = self._vector_scores(query_vec, new_mems)
        keyword_scores = self._keyword_scores(query.text, new_mems)
        hits: list[SearchHit] = []
        for memory in new_mems:
            rid = engine.space.region_for(memory.id) or ""
            region_score = region_scores.get(rid, self.config.region_dampening)
            vector_score = vector_scores.get(memory.id, 0.0)
            keyword_score = keyword_scores.get(memory.id, 0.0)
            meta_score = 1.0 if self._metadata_matches(memory, query.metadata_filters) else 0.0
            hybrid = self._hybrid(vector_score, keyword_score, meta_score)
            final, _ = self.ranker.score(
                memory,
                query_vec,
                region_score,
                engine,
                reference=ref,
                semantic=hybrid,
                detailed=False,
            )
            final *= 0.5 * ppr[memory.id] / peak
            if memory.source == "summary":
                # summary penalty applies to graph-recovered nodes too
                final *= self.config.summary_penalty
            hits.append(
                SearchHit(
                    memory=memory,
                    score=final,
                    region_id=rid,
                    region_score=region_score,
                    keyword_score=round(keyword_score, 4),
                    vector_score=round(vector_score, 4),
                    metadata_match=meta_score > 0,
                    graph_expanded=True,
                )
            )
        if self.config.min_similarity > -1:
            hits = [h for h in hits if self.passes_similarity(query, query_vec, h.memory)]
        if not hits:
            return scored[: query.top_k]
        hits.sort(key=lambda hit: hit.score, reverse=True)
        # same reserved-slot merge as the BFS path: at least `reserved`
        # slots always surface related-but-far memories (top_k < 5 keeps
        # >= 1 direct-hit slot)
        reserved = max(1, query.top_k // 5)
        reserved = min(reserved, max(0, query.top_k - 1))
        merged = scored[: max(0, query.top_k - reserved)] + hits[:reserved]
        merged.sort(key=lambda hit: hit.score, reverse=True)
        return merged[: query.top_k]

    # ------------------------------------------------------------------ #
    @staticmethod
    def _ppr_subgraph(
        engine: object, query: SearchQuery, seeds: list[str]
    ) -> list[str]:
        """Collect the PPR subgraph: every node within ``graph_expand``
        hops of a seed (archived nodes neither surface nor relay), capped
        at ``_PPR_NODE_CAP``. ``seeds`` arrive pre-sorted by weight so the
        cap truncates the low-score seeds' neighborhoods first."""
        seen: set[str] = set(seeds)
        nodes: list[str] = list(seeds)
        frontier = list(seeds)
        for _depth in range(1, query.graph_expand + 1):
            nxt: list[str] = []
            for mid in frontier:
                for nb in sorted(engine.graph.neighbors_of(mid)):
                    if nb in seen or nb not in engine.memories:
                        continue
                    if len(nodes) >= _PPR_NODE_CAP:
                        break
                    nb_memory = engine.memories[nb]
                    if not TwoStageRetriever.visible(engine, nb_memory, query):
                        seen.add(nb)
                        continue
                    seen.add(nb)
                    nodes.append(nb)
                    nxt.append(nb)
                if len(nodes) >= _PPR_NODE_CAP:
                    break
            frontier = nxt
            if not frontier:
                break
        return nodes

    # ------------------------------------------------------------------ #
    @staticmethod
    def _ppr_rank(
        nodes: list[str],
        adj: dict[str, dict[str, float]],
        seed_w: dict[str, float],
        total: float,
    ) -> dict[str, float]:
        """Power iteration for the personalized PageRank vector.

        v <- d * (M^T v + dangling * p) + (1 - d) * p with the
        personalization p proportional to the seed hybrid scores; M rows
        are the edge-weight-normalized transition distributions and the
        dangling mass is routed back to the seeds (topic-sensitive
        PageRank), keeping the walk anchored on retrieval evidence.
        """
        n = len(nodes)
        index = {mid: i for i, mid in enumerate(nodes)}
        p = np.zeros(n, dtype=np.float64)
        for mid, w in seed_w.items():
            i = index.get(mid)
            if i is not None:
                p[i] += w / total

        src_list: list[int] = []
        dst_list: list[int] = []
        prob_list: list[float] = []
        for i, mid in enumerate(nodes):
            nbrs = adj[mid]
            if not nbrs:
                continue  # dangling node: its mass returns to the seeds
            wsum = sum(nbrs.values())
            for nb, w in nbrs.items():
                src_list.append(i)
                dst_list.append(index[nb])
                prob_list.append(w / wsum if wsum > 0.0 else 1.0 / len(nbrs))
        src = np.asarray(src_list, dtype=np.int64)
        dst = np.asarray(dst_list, dtype=np.int64)
        prob = np.asarray(prob_list, dtype=np.float64)
        dangling_mask = np.ones(n, dtype=bool)
        dangling_mask[src] = False

        v = p.copy()
        for _ in range(_PPR_MAX_ITERS):
            nxt = (1.0 - _PPR_DAMPING) * p
            dangling = float(v[dangling_mask].sum())
            if dangling > 0.0:
                nxt = nxt + (_PPR_DAMPING * dangling) * p
            nxt = nxt + np.bincount(
                dst, weights=_PPR_DAMPING * v[src] * prob, minlength=n
            )
            err = float(np.abs(nxt - v).sum())
            v = nxt
            if err < _PPR_TOL:
                break
        return {mid: float(v[i]) for mid, i in index.items()}

    # ------------------------------------------------------------------ #
    def search_regions(self, engine: object, text: str, top_k: int) -> list[RegionHit]:
        """Region-only retrieval (stage 1 standalone)."""
        query_vec = self.prepare_query(engine.embeddings, text)
        return engine.space.query_regions(query_vec, top_k)

    # ------------------------------------------------------------------ #
    def _channel_weights(self) -> tuple[float, float, float]:
        """(vector, keyword, metadata) channel weights under the fusion mode.

        weighted: the three configured weights verbatim.
        minmax: metadata is a dead signal here (candidates are already
            pre-filtered by ``_metadata_matches``, so its score is a constant
            1.0 offset that cannot change ordering) - the channel is dropped
            and its weight folded proportionally into vector/keyword so the
            hybrid keeps the same [0, 1] scale the Ranker's ``semantic``
            weight was calibrated against (0.6/0.9 = 2/3, 0.3/0.9 = 1/3).
        """
        if self.config.fusion == MINMAX:
            total = self.config.vector_weight + self.config.keyword_weight
            if total > 0.0:
                return (
                    self.config.vector_weight / total,
                    self.config.keyword_weight / total,
                    0.0,
                )
            return (1.0, 0.0, 0.0)
        return (
            self.config.vector_weight,
            self.config.keyword_weight,
            self.config.metadata_weight,
        )

    def _hybrid(
        self, vector_score: float, keyword_score: float, meta_score: float
    ) -> float:
        vw, kw, mw = self._channel_weights()
        return vw * vector_score + kw * keyword_score + mw * meta_score

    @staticmethod
    def _minmax_apply(
        out: dict[str, float], ids: list[str], raw: np.ndarray
    ) -> dict[str, float]:
        """Overwrite ``ids`` entries in ``out`` with in-pool min-max values.

        For the keyword channel ``ids``/``raw`` cover only the candidates with
        a non-zero raw BM25 score: the full-pool min would be a structural 0
        (most candidates share no query term), which degenerates min-max into
        exactly the legacy peak normalization. Anchoring the min at the weakest
        actually-matched candidate removes the peak-only anchoring and lets
        weak matches keep stable sub-1.0 scores. Entries not in ``ids`` keep
        their existing (0.0) score.
        """
        lo = float(raw.min())
        hi = float(raw.max())
        if hi <= lo:
            for mid in ids:
                out[mid] = 0.5
            return out
        span = hi - lo
        for mid, s in zip(ids, raw):
            out[mid] = (float(s) - lo) / span
        return out

    def _vector_scores(
        self, query_vec: np.ndarray, candidates: list
    ) -> dict[str, float]:
        """Batch cosine similarity via one matmul instead of per-item calls."""
        with_emb = [(m.id, m.embedding) for m in candidates if m.embedding is not None]
        out: dict[str, float] = {m.id: 0.0 for m in candidates}
        if not with_emb:
            return out
        ids = [mid for mid, _ in with_emb]
        mat = np.stack([emb for _, emb in with_emb])
        q = query_vec.reshape(1, -1)
        # normalize defensively, then one matmul == cosine similarities
        mat = mat / np.clip(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12, None)
        q = q / np.clip(np.linalg.norm(q), 1e-12, None)
        sims = (mat @ q.T).reshape(-1)
        if self.config.fusion == MINMAX:
            # candidate-pool min-max: restores the discrimination the
            # (cos+1)/2 linear map squeezed out of Qwen3-style embeddings
            # (real cosines cluster in ~[0.3, 0.9]) and stops orthogonal
            # documents from collecting a free 0.5
            return self._minmax_apply(out, ids, sims)
        sims = np.clip((sims + 1.0) / 2.0, 0.0, 1.0)
        for mid, sim in zip(ids, sims):
            out[mid] = float(sim)
        return out

    def _keyword_scores(self, query_text: str, candidates: list) -> dict[str, float]:
        # the query must be tokenized with the SAME scheme as the index
        # (cjk_bigram): otherwise document-side CJK bigrams can never match
        tokens = tokenize(query_text, cjk_bigram=self.bm25.cjk_bigram)
        if not tokens:
            return {m.id: 0.0 for m in candidates}
        ids = [m.id for m in candidates]
        if self.config.fusion == MINMAX:
            raw = self.bm25.scores(tokens, ids, normalize=False)
            matched = {k: v for k, v in raw.items() if v > 0.0}
            if not matched:
                return raw
            mids = list(matched)
            return self._minmax_apply(raw, mids, np.array([matched[m] for m in mids]))
        return self.bm25.scores(tokens, ids)

    @staticmethod
    def visible(engine, memory, query: SearchQuery) -> bool:
        """The same eligibility rules apply to every recall channel."""
        return ((not memory.archived or query.include_archived)
                and (engine.policy.allows_retrieval(memory) or query.include_archived)
                and TwoStageRetriever._metadata_matches(memory, query.metadata_filters)
                and TwoStageRetriever._tags_match(memory, query.tags))

    @staticmethod
    def _metadata_matches(memory, filters: dict[str, Any]) -> bool:
        for key, value in filters.items():
            if key == "subject_key" and IDENTITY_KEY in memory.metadata:
                subjects = {item["subject_key"] for item in memory.metadata[IDENTITY_KEY]["facts"]
                            if item.get("subject_key")}
                values = value if isinstance(value, (list, set, tuple)) else [value]
                if not any(isinstance(entry, str) and entry in subjects for entry in values):
                    return False
                continue
            if key not in memory.metadata:
                return False
            if isinstance(value, (list, set, tuple)):
                if memory.metadata[key] not in value:
                    return False
            elif memory.metadata[key] != value:
                return False
        return True

    @staticmethod
    def _tags_match(memory, tags: Optional[list[str]]) -> bool:
        if not tags:
            return True
        return any(tag in memory.tags for tag in tags)
