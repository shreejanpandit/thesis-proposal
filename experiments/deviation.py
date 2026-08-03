"""Embedding deviation scoring — thesis method only.

For step i with prefix P:
  1. Regenerate k counterfactual messages from P (external to this module).
  2. deviation(i) = 1 - mean_j cos( embed(real_i), embed(regen_ij) )

Length mismatch extension (still embedding-only):
  Split real_i into segments; measure how well each segment is explained by
  the regen set. Use mean segment deviation so long steps are not diluted.
"""

from __future__ import annotations

import math
import re
import statistics
from typing import Iterable

CODE_BLOCK_RE = re.compile(r"```[\w]*\n(.*?)```", re.DOTALL)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")

# Segments with max similarity to prefix above this are context relay, not scored.
PREFIX_OVERLAP_THRESHOLD = 0.92
# Floor regen disagreement before spread normalization (avoids blow-ups when k regens
# are nearly identical, e.g. TERMINATE vs TERMINATE.).
MIN_REGEN_SPREAD = 0.08
# When all regens agree above this cosine threshold, spread is undefined — fall back
# to segment cosine deviation (same family as proposal cosine scorer).
REGEN_AGREEMENT_FALLBACK = 0.99


def extract_code_blocks(text: str) -> list[str]:
    return [m.group(1).strip() for m in CODE_BLOCK_RE.finditer(text) if m.group(1).strip()]


def is_tool_step(name: str) -> bool:
    lowered = name.lower()
    return "terminal" in lowered or lowered == "computer_terminal"


def is_skippable_step(content: str) -> bool:
    """Skip only empty steps. Short agent messages are scored."""
    return not content.strip()


def split_segments(text: str, min_chars: int = 40) -> list[str]:
    """Split a message into prose chunks and code blocks."""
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


def segments_not_in_prefix(
    embedder, segments: list[str], prefix_text: str, threshold: float = PREFIX_OVERLAP_THRESHOLD
) -> list[str]:
    """Drop segments already explained by the conversation prefix (general dedup)."""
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
        if max_prefix_sim < threshold:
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


def spread_normalized_deviation(
    real_vec, regen_vecs, min_spread: float = MIN_REGEN_SPREAD
) -> float:
    """Distance from regen centroid, normalized by regen spread (SAC3-style).

    High when the real step is far from the regen cloud AND regenerations agree
    with each other (low spread). Uses embeddings already computed for cosine.
    """
    import numpy as np

    regen = np.stack(regen_vecs)
    centroid = regen.mean(axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm > 0:
        centroid = centroid / norm
    raw = float(np.linalg.norm(real_vec - centroid))
    spread = float(np.mean([np.linalg.norm(r - centroid) for r in regen]))
    spread = max(spread, min_spread)
    return raw / spread


def _score_step_cosine_internal(
    embedder, real_text: str, regens: list[str], prefix_text: str = ""
) -> dict:
    """Cosine segment scorer without re-entering score_step dispatch."""
    regen_vecs = embedder.encode(regens, normalize_embeddings=True)
    real_vec = embedder.encode(real_text, normalize_embeddings=True)

    whole_sims = [float(cosine_sim(real_vec, rv)) for rv in regen_vecs]
    whole_dev = 1.0 - _median(whole_sims)

    segments = segments_not_in_prefix(embedder, split_segments(real_text), prefix_text)
    seg_vecs = embedder.encode(segments, normalize_embeddings=True) if segments else []

    seg_max_sims: list[float] = []
    seg_devs: list[float] = []
    for sv in seg_vecs:
        best = max(float(cosine_sim(sv, rv)) for rv in regen_vecs)
        seg_max_sims.append(best)
        seg_devs.append(1.0 - best)

    segment_dev = _median(seg_devs) if seg_devs else whole_dev
    return {
        "deviation": segment_dev,
        "whole_dev": whole_dev,
        "segment_dev": segment_dev,
        "whole_sims": whole_sims,
        "segment_count": len(segments),
        "segments_scored": len(seg_devs),
        "worst_segments": _worst_segments(segments, seg_max_sims, n=3),
        "scorer": "cosine",
    }


def score_step_spread(embedder, real_text: str, regens: list[str], prefix_text: str = "") -> dict:
    """Segment-level spread-normalized deviation (proposal-aligned).

    Mirrors cosine segment scoring + prefix dedup. When k regens collapse to the
    same message, spread normalization is ill-conditioned and we use segment
    cosine instead.
    """
    regen_vecs = embedder.encode(regens, normalize_embeddings=True)
    if _regen_agreement(regen_vecs) >= REGEN_AGREEMENT_FALLBACK:
        out = _score_step_cosine_internal(embedder, real_text, regens, prefix_text)
        out["scorer"] = "spread_fallback_cosine"
        return out

    segments = segments_not_in_prefix(embedder, split_segments(real_text), prefix_text)
    if not segments:
        segments = [real_text.strip()] if real_text.strip() else [""]
    seg_vecs = embedder.encode(segments, normalize_embeddings=True)
    seg_devs = [spread_normalized_deviation(sv, regen_vecs) for sv in seg_vecs]
    deviation = _median(seg_devs)

    return {
        "deviation": deviation,
        "whole_dev": deviation,
        "segment_dev": deviation,
        "whole_sims": [],
        "segment_count": len(segments),
        "segments_scored": len(seg_devs),
        "worst_segments": [],
        "scorer": "spread",
    }


def score_step_max_regen(
    embedder, real_text: str, regens: list[str], prefix_text: str = ""
) -> dict:
    """Segment deviation using max similarity to any regen (one divergent sample flags step).

    If any regen is very different from real ('balloon'), deviation is high even when
    other regens repeat the mistake.
    """
    regen_vecs = embedder.encode(regens, normalize_embeddings=True)
    real_vec = embedder.encode(real_text, normalize_embeddings=True)
    whole_sims = [float(cosine_sim(real_vec, rv)) for rv in regen_vecs]
    whole_dev = 1.0 - max(whole_sims) if whole_sims else 0.0

    segments = segments_not_in_prefix(embedder, split_segments(real_text), prefix_text)
    if not segments:
        segments = [real_text.strip()] if real_text.strip() else [""]
    seg_vecs = embedder.encode(segments, normalize_embeddings=True)
    seg_devs = []
    for sv in seg_vecs:
        best = max(float(cosine_sim(sv, rv)) for rv in regen_vecs)
        seg_devs.append(1.0 - best)
    deviation = _median(seg_devs) if seg_devs else whole_dev

    return {
        "deviation": deviation,
        "whole_dev": whole_dev,
        "segment_dev": deviation,
        "whole_sims": whole_sims,
        "segment_count": len(segments),
        "segments_scored": len(seg_devs),
        "worst_segments": [],
        "scorer": "max_regen",
    }


def score_step(
    embedder,
    real_text: str,
    regens: list[str],
    prefix_text: str = "",
    method: str = "cosine",
) -> dict:
    """Deviation from k regenerations. method: spread | cosine | max_regen."""
    if method == "spread":
        return score_step_spread(embedder, real_text, regens, prefix_text)
    if method == "max_regen":
        return score_step_max_regen(embedder, real_text, regens, prefix_text)
    return _score_step_cosine_internal(embedder, real_text, regens, prefix_text)


def _worst_segments(segments: list[str], sims: list[float], n: int = 3) -> list[dict]:
    if not segments or not sims:
        return []
    ranked = sorted(
        [{"text": s[:160], "sim": sim, "dev": 1.0 - sim} for s, sim in zip(segments, sims)],
        key=lambda x: x["dev"],
        reverse=True,
    )
    return ranked[:n]


def pick_predicted_step(
    rows: list[dict], z_threshold: float = 1.0, min_steps_for_z: int = 4
) -> tuple[dict, str]:
    """Flag earliest step with z-score >= threshold; else highest deviation."""
    deviations = [r["deviation"] for r in rows]
    mean_d = sum(deviations) / len(deviations)
    var = sum((d - mean_d) ** 2 for d in deviations) / len(deviations)
    std_d = math.sqrt(var) if var > 0 else 0.0

    for r in rows:
        r["z"] = (r["deviation"] - mean_d) / std_d if std_d > 0 else 0.0

    if len(rows) >= min_steps_for_z and std_d > 0:
        flagged = [r for r in rows if r["z"] >= z_threshold]
        if flagged:
            pred = min(flagged, key=lambda x: x["step"])
            return pred, f"earliest z>={z_threshold} ({len(rows)} scored steps)"

    pred = max(rows, key=lambda x: (x["deviation"], -x["step"]))
    return pred, "highest deviation"


def pick_predicted_step_prefix(
    rows: list[dict],
    z_threshold: float = 0.75,
    min_prior: int = 2,
) -> tuple[dict, str]:
    """Proposal-style: first step that spikes vs earlier steps only (prefix z-score)."""
    ordered = sorted(rows, key=lambda r: r["step"])
    for i in range(min_prior, len(ordered)):
        prior = ordered[:i]
        target = ordered[i]
        deviations = [r["deviation"] for r in prior]
        mean_d = statistics.mean(deviations)
        std_d = statistics.pstdev(deviations)
        if std_d == 0:
            continue
        z_i = (target["deviation"] - mean_d) / std_d
        if z_i >= z_threshold:
            return target, f"prefix z>={z_threshold} (vs {len(prior)} prior steps)"
    return pick_predicted_step(rows, z_threshold=z_threshold)


def pick_cosine_tiebreak(rows: list[dict], margin: float = 0.05) -> tuple[dict, str]:
    """Tight spread margin → max cosine deviation among close steps; else prefix_z_lo."""
    ranked = sorted(rows, key=lambda r: (-r["deviation"], r["step"]))
    if len(ranked) < 2:
        return ranked[0], "only step"
    d1, d2 = ranked[0]["deviation"], ranked[1]["deviation"]
    m = (d1 - d2) / d1 if d1 > 0 else 1.0
    if m >= margin:
        return pick_predicted_step_prefix(rows, z_threshold=0.75)
    close = [r for r in ranked if r["deviation"] >= d1 * (1.0 - margin) - 1e-9]
    pred = max(close, key=lambda r: (r.get("cosine_dev", r["deviation"]), r["deviation"], -r["step"]))
    return pred, f"cosine tiebreak margin<{margin}"


PICKERS: dict[str, object] = {
    "max_dev": pick_predicted_step,
    "prefix_z": lambda rows: pick_predicted_step_prefix(rows, z_threshold=1.0),
    "prefix_z_lo": lambda rows: pick_predicted_step_prefix(rows, z_threshold=0.75),
    "cosine_tiebreak_5": pick_cosine_tiebreak,
}

MAIN_PICKER = "cosine_tiebreak_5"


def resolve_picker(name: str):
    if name not in PICKERS:
        raise ValueError(f"unknown picker {name!r}; choose from {sorted(PICKERS)}")
    return PICKERS[name]
