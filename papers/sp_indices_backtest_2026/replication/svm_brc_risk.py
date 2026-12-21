"""Persist the completed-week QIS estimates shared by every valuation seed."""

import argparse
from hashlib import sha256
from inspect import getsource
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from svm_brc_inputs import load_market, weekly_risk


def cached_risk(market, work):
    identity = (
        market.cache_hash,
        version("qis"),
        getsource(weekly_risk),
        str(market.panel.index[0]),
        str(market.panel.index[-1]),
        version("pandas-market-calendars"),
    )
    key = sha256(repr(identity).encode()).hexdigest()
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    path = work / f"weekly_risk_{key}.npz"
    if not path.exists():
        estimates = weekly_risk(market.raw, market.panel.index)
        days = sorted(estimates)
        with NamedTemporaryFile(dir=work, suffix=".npz", delete=False) as stream:
            np.savez_compressed(
                stream,
                days=pd.DatetimeIndex(days).to_numpy(dtype="datetime64[D]"),
                correlation=np.array([estimates[d][0] for d in days]),
                fx_vol=np.array([estimates[d][1] for d in days]),
                equity_fx=np.array([estimates[d][2] for d in days]),
            )
            temporary = Path(stream.name)
        temporary.replace(path)
    with np.load(path, allow_pickle=False) as saved:
        return dict(
            zip(
                pd.to_datetime(saved["days"]),
                zip(saved["correlation"], saved["fx_vol"], saved["equity_fx"]),
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path(".svm_work"))
    args = parser.parse_args()
    estimates = cached_risk(load_market(args.cache), args.work)
    print(f"Cached {len(estimates)} weekly QIS estimates", flush=True)
