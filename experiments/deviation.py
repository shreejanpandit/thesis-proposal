"""Embedding deviation scoring for failure step ranking."""

from __future__ import annotations

import math
import re
import statistics
from typing import Iterable

CODE_BLOCK_RE = re.compile(r"```[\w]*\n(.*?)```", re.DOTALL)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")

PREFIX_OVERLAP_THRESHOLD = 0.92
MIN_REGEN_SPREAD = 0.08
REGEN_AGREEMENT_FALLBACK = 0.99
TIEBREAK_MARGIN = 0.05


def extract_code_blocks(text: str) -> list[str]:
    return [m.group(1).strip() for m in CODE_BLOCK_RE.finditer(text) if m.group(1).strip()]


def is_tool_step(name: str) -> bool:
    lowered = name.lower()
    return "terminal" in lowered or lowered == "computer_terminal"


def is_skippable_step(content: str) -> bool:
    return not content.strip()


def split_segments(text: str, min_chars: int = 40) -> list[str]:
    segments: list[str] = []
    last = 0
    for match in CODE_BLOCK_RE.finditer(text):
        prose = text[last : match.start()].strip()
        if prose:
            segments.extend(_split_prose(prose, min_chars))
        code = match.group(1).strip()
        if code:
            segments.append(code)
        last = match.end()
    tail = text[last:].strip()
    if tail:
        segments.extend(_split_prose(tail, min_chars))
    if not segments and text.strip():
        segments = [text.strip()]
    return segments


def _split_prose(text: str, min_chars: int) -> list[str]:
    parts = [p.strip() for p in SENTENCE_SPLIT_RE.split(text) if p.strip()]
    if not parts:
        return []
    chunks: list[str] = []
    buf = ""
    for part in parts:
        candidate = f"{buf} {part}".strip() if buf else part
        if len(candidate) < min_chars:
            buf = candidate
            continue
        if buf:
            chunks.append(buf)
            buf = part if len(part) < min_chars else ""
            if len(part) >= min_chars:
                chunks.append(part)
        else:
            chunks.append(part)
    if buf:
        chunks.append(buf)
    return chunks


def cosine_sim(a: Iterable[float], b: Iterable[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _median(values: list[float]) -> float:
    return statistics.median(values) if values else 0.0


def segments_not_in_prefix(embedder, segments: list[str], prefix_text: str) -> list[str]:
    if not prefix_text.strip():
        return segments
    prefix_segments = split_segments(prefix_text)
    if not prefix_segments:
        return segments
    prefix_vecs = embedder.encode(prefix_segments, normalize_embeddings=True)
    novel: list[str] = []
    seg_vecs = embedder.encode(segments, normalize_embeddings=True)
    for seg, sv in zip(segments, seg_vecs):
        max_prefix_sim = max(float(cosine_sim(sv, pv)) for pv in prefix_vecs)
        if max_prefix_sim < PREFIX_OVERLAP_THRESHOLD:
            novel.append(seg)
    return novel


def _regen_agreement(regen_vecs) -> float:
    if len(regen_vecs) < 2:
        return 1.0
    sims = [
        float(cosine_sim(regen_vecs[i], regen_vecs[j]))
        for i in range(len(regen_vecs))
        for j in range(i + 1, len(regen_vecs))
    ]
    return statistics.mean(sims)


def spread_normalized_deviation(real_vec, regen_vecs, min_spread: float = MIN_REGEN_SPREAD) -> float:
    import numpy as np

    regen = np.stack(regen_vecs)
    centroid = regen.mean(axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm > 0:
        centroid = centroid / norm
    raw = float(np.linalg.norm(real_vec - centroid))
    spread = float(np.mean([np.linalg.norm(r - centroid) for r in regen]))
    return raw / max(spread, min_spread)


def _score_cosine(embedder, real_text: str, regens: list[str], prefix_text: str = "") -> dict:
    regen_vecs = embedder.encode(regens, normalize_embeddings=True)
    real_vec = embedder.encode(real_text, normalize_embeddings=True)
    whole_sims = [float(cosine_sim(real_vec, rv)) for rv in regen_vecs]
    whole_dev = 1.0 - _median(whole_sims)

    segments = segments_not_in_prefix(embedder, split_segments(real_text), prefix_text)
    seg_vecs = embedder.encode(segments, normalize_embeddings=True) if segments else []
    seg_devs = []
    for sv in seg_vecs:
        best = max(float(cosine_sim(sv, rv)) for rv in regen_vecs)
        seg_devs.append(1.0 - best)
    segment_dev = _median(seg_devs) if seg_devs else whole_dev
    return {"deviation": segment_dev, "scorer": "cosine"}


def score_step_spread(embedder, real_text: str, regens: list[str], prefix_text: str = "") -> dict:
    regen_vecs = embedder.encode(regens, normalize_embeddings=True)
    if _regen_agreement(regen_vecs) >= REGEN_AGREEMENT_FALLBACK:
        out = _score_cosine(embedder, real_text, regens, prefix_text)
        out["scorer"] = "spread_fallback_cosine"
        return out

    segments = segments_not_in_prefix(embedder, split_segments(real_text), prefix_text)
    if not segments:
        segments = [real_text.strip()] if real_text.strip() else [""]
    seg_vecs = embedder.encode(segments, normalize_embeddings=True)
    seg_devs = [spread_normalized_deviation(sv, regen_vecs) for sv in seg_vecs]
    return {"deviation": _median(seg_devs), "scorer": "spread"}


def score_step(embedder, real_text: str, regens: list[str], prefix_text: str = "", method: str = "spread") -> dict:
    if method == "cosine":
        return _score_cosine(embedder, real_text, regens, prefix_text)
    return score_step_spread(embedder, real_text, regens, prefix_text)


def _prefix_z_pick(rows: list[dict], z_threshold: float = 0.75) -> dict:
    ordered = sorted(rows, key=lambda r: r["step"])
    for i in range(2, len(ordered)):
        prior = ordered[:i]
        target = ordered[i]
        devs = [r["deviation"] for r in prior]
        std = statistics.pstdev(devs)
        if std == 0:
            continue
        z = (target["deviation"] - statistics.mean(devs)) / std
        if z >= z_threshold:
            return target
    return max(rows, key=lambda r: (r["deviation"], -r["step"]))


def pick_failure_step(rows: list[dict]) -> tuple[dict, str]:
    """Locked picker: spread ranking + cosine tie-break when top-2 are within 5%."""
    ranked = sorted(rows, key=lambda r: (-r["deviation"], r["step"]))
    if len(ranked) < 2:
        return ranked[0], "only step"
    d1, d2 = ranked[0]["deviation"], ranked[1]["deviation"]
    margin = (d1 - d2) / d1 if d1 > 0 else 1.0
    if margin >= TIEBREAK_MARGIN:
        return _prefix_z_pick(rows), "prefix z-score"
    close = [r for r in ranked if r["deviation"] >= d1 * (1.0 - TIEBREAK_MARGIN) - 1e-9]
    pred = max(close, key=lambda r: (r.get("cosine_dev", r["deviation"]), r["deviation"], -r["step"]))
    return pred, "cosine tie-break"
