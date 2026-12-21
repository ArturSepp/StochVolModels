"""Point-in-time Nikkei provenance rules for the candidate 180-day pricing input."""

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import ndtr

POLICY = "nky-180d-provenance-v1"
STRIKES = (80, 90, 100, 110, 120)
SOURCES = ("archive_180d", "explicit_6m", "independent_180d")
MAX_AGE = 5
ATM_FLOOR_PCT = 5.0


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def identity(*parts):
    return sha256(json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def positive(value):
    return value is not None and math.isfinite(value) and value > 0


def equals_at_precision(values, other, digits):
    if not all(positive(v) for v in (*values, *other)):
        return None
    unit = Decimal(1).scaleb(-digits)

    def rounded(v):
        return Decimal(str(v)).quantize(unit, rounding=ROUND_HALF_UP)

    return all(rounded(v) == rounded(w) for v, w in zip(values, other, strict=True))


def shape_warning(spot, forward, values):
    """Flag a vertical-spread or convexity violation at the observed strikes."""
    if not all(positive(v) for v in (spot, forward, *values)):
        return None
    strikes = spot * np.asarray(STRIKES) / 100
    std = np.array(values) * math.sqrt(180 / 365) / 100
    d1 = np.log(forward / strikes) / std + std / 2
    calls = forward * ndtr(d1) - strikes * ndtr(d1 - std)
    slopes = np.diff(calls) / np.diff(strikes)
    return bool((slopes > 1e-10).any() or (slopes < -1 - 1e-10).any() or (np.diff(slopes) < -1e-10).any())


@dataclass(frozen=True)
class Slice:
    day: date
    source: str
    fields: tuple
    values: tuple
    forward: float | None
    equal_90: bool | None
    equal_360: bool | None
    low_atm: bool
    shape: bool | None
    stage1: tuple


@dataclass(frozen=True)
class Review:
    day: date
    available_on: date
    source: str
    forward: float
    vols: dict
    corroborated: frozenset
    reference: str


def read_reviews(path):
    """Load separately reviewed, hash-linked Stage 1 observations and confirmations."""
    if path is None:
        return {}
    reviews = {}
    for r in json.loads(path.read_text(encoding="utf-8"))["observations"]:
        day = date.fromisoformat(r["observation_date"])
        available = date.fromisoformat(r["available_on"])
        if (
            r["tenor_days"] != 180
            or r["moneyness"] != "strike/spot"
            or r["units"] != "iv_percent"
            or r["source"] not in SOURCES
            or r["independent_forward_date"] != day.isoformat()
            or not positive(r["forward"])
            or available < day
            or not all(
                r.get(k) for k in ("expiry_convention", "native_close", "independent_forward_source")
            )
        ):
            raise ValueError(f"Incomplete dated convention or forward for {day}")
        for item in (r["quote_evidence"], r["independent_evidence"]):
            if digest(path.parent / item["file"]) != item["sha256"]:
                raise ValueError(f"Evidence digest mismatch on {day}")
        if r["quote_evidence"]["sha256"] == r["independent_evidence"]["sha256"]:
            raise ValueError("The independent evidence must be separately identified")
        nodes = {int(k): v for k, v in r["confirmed_nodes"].items()}
        if (
            not nodes
            or not nodes.keys() <= set(STRIKES)
            or not all(positive(v["iv_pct"]) and v["field"] for v in nodes.values())
        ):
            raise ValueError(f"Invalid confirmed nodes for {day}")
        key = day, r["source"]
        if key in reviews:
            raise ValueError(f"Duplicate source review {key}")
        reviews[key] = Review(
            day,
            available,
            r["source"],
            r["forward"],
            nodes,
            frozenset(k for k, v in nodes.items() if v["anomaly_corroborated"] is True),
            identity(r),
        )
    return reviews


def approved_nodes(observation, review):
    if review is None:
        return ()
    if (review.day, review.source) != (observation.day, observation.source):
        raise ValueError("Review belongs to a different observation")
    if observation.source == "archive_180d" and observation.forward != review.forward:
        raise ValueError("Forward differs from reviewed archive observation")
    flagged = (
        observation.low_atm or observation.shape is True or observation.equal_90 or observation.equal_360
    )
    nodes = []
    for i, k in enumerate(STRIKES):
        if k not in review.vols:
            continue
        node = review.vols[k]
        if node["field"] != observation.fields[i] or node["iv_pct"] != observation.values[i]:
            raise ValueError(f"Review does not identify {observation.day} {k}% field and value")
        if observation.stage1[i] == "conflicting":
            continue
        if not flagged or k in review.corroborated:
            nodes.append(k)
    return tuple(nodes)


@dataclass(frozen=True)
class Approved:
    observation: Slice
    review: Review
    nodes: tuple


def select_inputs(asof, approved):
    """Rank complete slices by freshness then source. Never combine dates or sources."""
    current = []
    for age in range(MAX_AGE + 1):
        day = asof - timedelta(days=age)
        for source in SOURCES:
            item = approved.get((day, source))
            if item and item.review.available_on <= asof and item.nodes:
                current.append(item)
    return current


def fit_inputs(spot, asof, choices, fitter=None):
    """Issue requires all nodes and a certified fit. Existing positions may use reviewed anchors."""
    strict = {
        "status": "unavailable",
        "item": None,
        "method": None,
        "fit": None,
        "anchors": (),
        "target": None,
    }
    if not positive(spot):
        return strict, strict

    def attempt(item, anchors, method):
        if (
            item.observation.day > asof
            or (asof - item.observation.day).days > MAX_AGE
            or item.review.available_on > asof
            or not set(anchors).issubset(item.nodes)
        ):
            raise ValueError("Ineligible calibration anchor")
        values = [item.observation.values[STRIKES.index(k)] / 100 for k in anchors]
        target = (
            np.full(5, np.mean(values))
            if method == "flat_wing_mean"
            else np.interp(STRIKES, anchors, values)
        )
        if fitter is None:
            from svm_brc_fits import fit_one

            fn = fit_one
        else:
            fn = fitter
        try:
            fit = fn(spot, item.review.forward, target)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            return None
        if fit["status"] != "ok":
            return None
        return dict(
            status="direct_fit" if method == "observed" else "reconstructed_surface",
            item=item,
            method=method,
            fit=fit,
            anchors=anchors,
            target=target.tolist(),
        )

    for item in choices:
        if item.nodes == STRIKES:
            fit = attempt(item, STRIKES, "observed")
            if fit is not None:
                return fit, fit
    for item in choices:
        for method, anchors in (
            ("three_anchors", (80, 100, 120)),
            ("flat_atm", (100,)),
            ("two_wings", (80, 120)),
            ("flat_wing_mean", (80, 120)),
        ):
            if set(anchors).issubset(item.nodes):
                fit = attempt(item, anchors, method)
                if fit is not None:
                    return strict, fit
    return strict, strict


def mark_decision(issue_day, day, needs_model, history_complete, mark_fit):
    if day < issue_day:
        raise ValueError("Mark before issuance")
    if day == issue_day:
        return "original_issue_terms"
    if not history_complete:
        return "unavailable_history"
    if not needs_model:
        return "contractual_cashflows"
    return {
        "unavailable": "unavailable_valuation",
        "direct_fit": "qualified_pricing_input",
        "reconstructed_surface": "reconstructed_pricing_input",
    }[mark_fit]
