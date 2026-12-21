"""Cash accounts and return conventions shared by the paper's funded indices."""

import numpy as np
import pandas as pd


def initial_accounts() -> np.ndarray:
    """Give each calendar month one twelfth of the initial USD 100."""
    return np.full(12, 100.0 / 12)


def annual_slot(day) -> int:
    """Account available to roll after payments on the joint month-end session."""
    return pd.Timestamp(day).month - 1


def consecutive_returns(nav: pd.Series) -> pd.Series:
    """Gross simple returns on an ordered, complete joint calendar including unvalued rows."""
    opening = nav.shift()
    return nav.div(opening.where(opening > 0)).sub(1)
