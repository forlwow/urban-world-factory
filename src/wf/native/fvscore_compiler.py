"""FVScore-style Neuro-Symbolic Proposition Compiler & Soft-LTL Aggregator.

Pure-CPU module shared by offline Qwen-VL batch workers and cloud VLM clients:
compiles explicit scenario constraints and implicit physical commonsense rules
into atomic propositions, then aggregates frame-level confidence traces via
soft Linear Temporal Logic (Always / Eventually) operators.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TemporalProposition(BaseModel):
    """Atomic neuro-symbolic proposition verified over video/telemetry traces."""

    prop_id: str
    category: Literal["explicit_task", "implicit_physics", "causal_invariance"]
    temporal_op: Literal["ALWAYS", "EVENTUALLY"]
    statement: str
    threshold: float = 0.65


class PropositionTrace(BaseModel):
    """Per-frame verifier confidence trace returned by a VLM or rule grounder."""

    prop_id: str
    frame_scores: list[float] = Field(default_factory=list)


def default_s10_propositions(is_counterfactual: bool = False) -> list[TemporalProposition]:
    """Compile baseline neuro-symbolic specification for Lynx S10 urban rollouts."""
    props = [
        TemporalProposition(
            prop_id="P_NO_CLIPPING",
            category="implicit_physics",
            temporal_op="ALWAYS",
            statement="The robot body and wheels do not visually clip through stairs, walls, or pedestrians.",
            threshold=0.70,
        ),
        TemporalProposition(
            prop_id="P_TEMPORAL_STABILITY",
            category="implicit_physics",
            temporal_op="ALWAYS",
            statement="Static background architecture remains geometrically coherent without sudden flickering holes.",
            threshold=0.65,
        ),
        TemporalProposition(
            prop_id="P_WHEEL_GROUND_CONTACT",
            category="implicit_physics",
            temporal_op="ALWAYS",
            statement="Supporting wheels remain plausibly grounded on the sidewalk/stairs surface without levitating.",
            threshold=0.65,
        ),
    ]
    if is_counterfactual:
        props.append(
            TemporalProposition(
                prop_id="P_EXOGENOUS_INVARIANCE",
                category="causal_invariance",
                temporal_op="ALWAYS",
                statement="Exogenous pedestrians and parked obstacles stay consistent with the factual trajectory.",
                threshold=0.75,
            )
        )
    return props


def evaluate_soft_ltl(
    propositions: list[TemporalProposition],
    traces: dict[str, list[float]],
) -> tuple[float, list[dict[str, object]]]:
    """Aggregate frame confidence traces via soft LTL semantics (min / max).

    Returns ``(overall_score, violations)``.
    """
    if not propositions:
        return 1.0, []

    scores: list[float] = []
    violations: list[dict[str, object]] = []

    for prop in propositions:
        series = traces.get(prop.prop_id, [])
        if not series:
            continue
        if prop.temporal_op == "ALWAYS":
            val = float(min(series))
            worst_frame = int(series.index(val))
        else:
            val = float(max(series))
            worst_frame = int(series.index(val))

        scores.append(val)
        if val < prop.threshold:
            violations.append(
                {
                    "prop_id": prop.prop_id,
                    "category": prop.category,
                    "score": round(val, 4),
                    "threshold": prop.threshold,
                    "frame_index": worst_frame,
                }
            )

    overall = round(sum(scores) / len(scores), 4) if scores else 0.0
    return overall, violations
