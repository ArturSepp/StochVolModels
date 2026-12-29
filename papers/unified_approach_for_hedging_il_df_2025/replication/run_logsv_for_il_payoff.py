"""Price a synthetic ten-day IL claim with the LogSV transform."""

import matplotlib.pyplot as plt
from enum import Enum

from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.pricers.impermanent_loss import logsv_il_pricer


class Locals(Enum):
    COMPUTE_MODEL_PRICES = 1


def run_local(local: Locals) -> None:

    # define model params
    params = LogSvParams(sigma0=0.4861785891939535, theta=0.6176006871606874, kappa1=1.955809653686808, kappa2=1.978367101612294, beta=-0.26916969112829325, volvol=3.265815229306317)

    if local == Locals.COMPUTE_MODEL_PRICES:
        payoff = logsv_il_pricer(params=params,
                                 ttm=10.0/365.0,
                                 p1=2200.0,
                                 p0=2200.0,
                                 pa=2000.0,
                                 pb=2400.0)
        print(payoff)

    plt.show()


if __name__ == '__main__':
    run_local(local=Locals.COMPUTE_MODEL_PRICES)
