"""Supply Stage 2 candidates to the existing BRC and accumulator pricing interfaces."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nky_provenance import POLICY, STRIKES, digest, identity


class CandidateMarket:
    """Read a completed candidate and bind its issue and mark surfaces separately."""

    def __init__(self, path, frozen):
        self.path = Path(path)
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        m = self.manifest
        if m["policy"] != POLICY or frozen.cache_hash != m["input_sha256"][".market_cache/market.csv"]:
            raise ValueError("Candidate policy or underlying market differs")
        if m["adapter_sha256"] != digest(__file__) or m["policy_sha256"] != digest(
            Path(__file__).with_name("nky_provenance.py")
        ):
            raise ValueError("Candidate implementation differs from the recorded policy")
        for name in ("selected_nodes.parquet", "calibrated_surfaces.jsonl", "daily_gate.csv"):
            if digest(self.path / name) != m["outputs"][name]:
                raise ValueError(f"Candidate artifact changed: {name}")
        self.frozen = frozen
        self.nodes = pd.read_parquet(self.path / "selected_nodes.parquet")
        self.days = pd.read_csv(self.path / "daily_gate.csv", index_col="date", parse_dates=["date"])
        self.fits = {}
        with (self.path / "calibrated_surfaces.jsonl").open() as stream:
            for line in stream:
                item = json.loads(line)
                if item["fit"]["status"] != "ok" or item["key"] in self.fits:
                    raise ValueError("Uncertified or duplicate checkpoint")
                self.fits[item["key"]] = item["fit"]

    def market(self, use):
        if use not in ("issue", "mark"):
            raise ValueError(use)
        nodes = self.nodes[self.nodes.use.eq(use)].copy()
        nodes["date"] = pd.to_datetime(nodes.date)
        vols = nodes.pivot(index="date", columns="strike", values="model_iv_decimal").astype(float) * 100
        cols = [f"NKY_180_{k}" for k in STRIKES]
        vols.columns = cols
        forward = nodes[nodes.strike.eq(100)].set_index("date").forward.astype(float)
        panel = self.frozen.panel.copy()
        sources = self.frozen.sources.copy()
        raw = self.frozen.raw.copy()
        for col in [*cols, "NKY_180_F"]:
            # Only the gated panel supplies model inputs. Raw still supplies native spots and risk history.
            raw[col] = np.nan
            panel[col] = forward if col == "NKY_180_F" else vols[col]
            sources[col] = pd.to_datetime(self.days[use + "_original_date"])
        return replace(
            self.frozen,
            raw=raw,
            panel=panel,
            sources=sources,
            cache_hash=identity(self.manifest["calibration_key"], self.manifest["replay_key"], use),
        )

    def fit(self, when, use):
        if use not in ("issue", "mark"):
            raise ValueError(use)
        key = self.days.at[pd.Timestamp(when), use + "_surface_key"]
        if pd.isna(key):
            return {"status": "unavailable_provenance"}
        return self.fits[key]

    def replay_identity(self, frozen_identity, use):
        if use not in ("issue", "mark"):
            raise ValueError(use)
        return dict(
            frozen_identity,
            provenance_policy=POLICY,
            candidate_replay=self.manifest["replay_key"],
            purpose=use,
        )

    def value_live_position(self, issue_day, asof, original_terms, pricer):
        """Price the held vintage on its original terms and accept only a certified pricer result.

        The pricer takes the original terms and the qualified mark fit. It returns
        a status and a position value in the product's units. Native cashflows are
        handled by the existing settlement ledger.
        """
        issue_day, asof = pd.Timestamp(issue_day), pd.Timestamp(asof)
        if asof <= issue_day:
            raise ValueError("Live position valuation requires a later close")
        vintage = self.days.loc[issue_day]
        today = self.days.loc[asof]
        receipt = dict(
            issue_date=issue_day,
            issue_fit=vintage.issue_fit,
            issue_surface_key=vintage.issue_surface_key,
            mark_surface_key=today.mark_surface_key,
            position_reconstructed=False,
            value=None,
            status="unavailable_valuation",
        )
        fit = self.fit(asof, "mark")
        if fit["status"] == "ok":
            priced = pricer(original_terms, fit)
            if priced["status"] == "ok" and np.isfinite(priced["value"]):
                repaired = today.mark_fit == "reconstructed_surface"
                receipt.update(
                    position_reconstructed=repaired,
                    value=priced["value"],
                    status="reconstructed_position_mark" if repaired else "qualified_position_mark",
                )
        return receipt

    def accrual_model(self, market, coverage, day, maturity, use):
        """Build the NKY marginal from certified inputs and the existing native curve / quanto checks."""
        from accumulator_inputs import marginal_model

        if market.cache_hash != identity(
            self.manifest["calibration_key"], self.manifest["replay_key"], use
        ):
            raise ValueError("Market belongs to a different candidate or purpose")
        day = pd.Timestamp(day)
        fit = self.fit(day, use)
        if fit["status"] != "ok":
            raise ValueError(f"No qualified {use} surface on {day.date()}")
        row = coverage.loc[[(day, "NKY")]].copy()
        forwards = market.panel.loc[day, [f"NKY_{n}_F" for n in (7, 30, 90, 180, 360)]].astype(float)
        row["inputs_ok"] = (
            row.spot_ok
            & row.discount_ok
            & row.quanto_ok
            & bool((np.isfinite(forwards) & (forwards > 0)).all())
        )
        return marginal_model(market, {day: {"NKY": fit}}, row, day, "NKY", maturity)
