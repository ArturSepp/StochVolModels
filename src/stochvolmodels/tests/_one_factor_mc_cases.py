"""Frozen legacy paths and model-derived one-factor pricing examples.

Source 11774de1fbf9b33cc8c79523ffd07d5a66fe637a, NumPy 2.5.2. Paths use the
Q_MMA adapters with unit backbone and the two nonuniform intervals below.
The zero-noise cases keep mean reversion and stochastic asset returns.

For each market take the longest expiry, then the listed call (GLD) or put
(SPXW) closest to 25 absolute Black forward delta using midpoint IV, after the
strict five-delta screen. Retained zero-based indices are 50 and 68. Use
parameters and reference_iv from calibration_panel_20261217, in native units.
The one_factor_sv/validation.py benchmark in the 2026 robust volatility study
uses analytic transforms for Heston, Gaussian and 3/2 and extrapolated finite
differences on (900, 144) and (1800, 288) grids for the other four models.

SHA-256 of the local inputs and the reference implementation
fits.json      8e20c946bc00217ecb97a9b5156e4e2f5dfb3ae04214ffd8b599d2237d9a8670
quotes.csv     1d136f58a0f13327aae9c4577175342d8785a813bc4f88662ac6fc0bd5fbb0bd
validation.py  737089113af53d2ed7ac1bc874f04b90cd7310ac02c58514a39714bfda37cba9
"""

from typing import NamedTuple

from stochvolmodels.models.exp_ou import ExpOUParams
from stochvolmodels.models.garch_diffusion import GarchDiffusionParams
from stochvolmodels.models.gaussian_vol import GaussianVolParams
from stochvolmodels.models.heston.params import HestonParams
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.models.one_factor import OneFactorParams
from stochvolmodels.models.three_halves import ThreeHalvesParams

SEED = 20261218
SPOT = 102.0
N_PATHS = 3
TIMES = (0.0, 0.125, 0.4375)
STEPS_PER_YEAR = 8
COUNTS = (2, 3)
DTS = (0.0625, 0.10416666666666667)

# Rows of three consecutive MT19937 standard normals. Within each interval
# Euler and LogSV split the rows in halves, QE-M takes alternating rows.
NORMALS = (
    (0.32035484011839255, -0.9859524730913346, 1.1951174628035568),
    (-1.704138728831909, -0.6541261904982536, 0.8456209890725608),
    (0.43004038933174515, -0.29698088516309684, 1.4063643870672542),
    (0.4784767983437488, -0.8759426560358928, -1.3370571406307803),
    (0.18438683252118157, -0.8390132831488604, -0.10706705147812194),
    (0.0638096246852787, -1.4202056945205221, 0.515667680753016),
    (-1.342441122905753, 1.477561797129888, 2.111252535631167),
    (0.0722928923022629, 0.09510328620781414, -0.44582329009183336),
    (1.0116355810907427, -2.3450649775981893, 0.6690888319061696),
    (-0.17902668772492275, -0.015119236473173581, 0.3045668715832598),
)

# (scheme, zero factor noise) -> two observation blocks. Each block contains
# log return, native state (Heston variance or LogSV sigma), integrated variance.
# The initial state and parameters are specified in the baseline tests.
PATHS = {
    ("euler", False): (
        (
            (-0.0770618069398008, -0.09009759211337307, 0.10675632641160478),
            (0.10654577839972786, 0.035781488487596894, 0.0001),
            (0.00531537967589127, 0.005852386748017734, 0.005995915241174747),
        ),
        (
            (-0.23246519571961424, -0.25787441079643975, 0.18357591999119893),
            (0.1923903000223911, 0.001525349755252363, 0.0001),
            (0.040504544159891076, 0.0162742756510441, 0.0073900589299700165),
        ),
    ),
    ("euler", True): (
        (
            (-0.0701340702649259, -0.08387992847804335, 0.09883099670206727),
            (0.0373193359375, 0.0373193359375, 0.0373193359375),
            (0.004912109375, 0.004912109375, 0.004912109375),
        ),
        (
            (-0.1399301226465078, -0.14033776181526333, 0.24314028401597193),
            (0.03239994779229164, 0.03239994779229164, 0.03239994779229164),
            (0.016004201471805573, 0.016004201471805573, 0.016004201471805573),
        ),
    ),
    ("qe_m", False): (
        (
            (-0.054940508765148915, 0.0038272173703033287, -0.16275543052184355),
            (0.04286718441524337, 0.0, 0.17248546826430738),
            (0.005029622739760407, 0.001416828428292692, 0.012090376870072653),
        ),
        (
            (-0.024175322701568885, 0.01100193944672978, -0.38261122224698363),
            (0.003614202081183974, 0.0, 0.38489103743597164),
            (0.01061724555745994, 0.0034032423683470793, 0.08995135757942019),
        ),
    ),
    ("qe_m", True): (
        (
            (-0.06356572251472914, -0.07755272638883709, -0.025689937051426248),
            (0.03743543677270601, 0.03743543677270601, 0.03743543677270601),
            (0.004834708818195997, 0.004834708818195997, 0.004834708818195997),
        ),
        (
            (-0.07129573942130527, -0.1657588685664155, -0.00823476470983529),
            (0.032781897484808344, 0.032781897484808344, 0.032781897484808344),
            (0.01574956834346111, 0.01574956834346111, 0.01574956834346111),
        ),
    ),
    ("logsv", False): (
        (
            (-0.0928752173201539, -0.11105052495617475, 0.13307587128844006),
            (0.33985320592213053, 0.22001239732593805, 0.17382204406116153),
            (0.009852184888914893, 0.007890100818315045, 0.008095334679228041),
        ),
        (
            (-0.22882410449378798, -0.2201060868038152, 0.2619840224876391),
            (0.34789182679664055, 0.11148161487864387, 0.12288155319090294),
            (0.04259410782887691, 0.019386470336078786, 0.015746663967347113),
        ),
    ),
    ("logsv", True): (
        (
            (-0.09085463125143695, -0.10948312612688735, 0.12695715913400596),
            (0.2459962144612146, 0.2459962144612146, 0.2459962144612146),
            (0.007988264970413085, 0.007988264970413085, 0.007988264970413085),
        ),
        (
            (-0.17949181311166174, -0.1840353249096506, 0.3052732969977844),
            (0.22345077176369604, 0.22345077176369604, 0.22345077176369604),
            (0.025050717573298235, 0.025050717573298235, 0.025050717573298235),
        ),
    ),
}

# One supplied-normal QE-M step from nonzero continuation states. In order,
# the atom, exponential tail and quadratic branch are all exercised.
QE_INITIAL = ((0.01, -0.03, 0.04), (0.001, 0.001, 0.16), (0.02, 0.03, 0.04))
QE_NORMALS = ((-2.0, 2.0, 0.5), (1.0, -1.0, -0.5))
QE_EXPECTED = (
    (0.020228462482892687, -0.11954353209881308, -0.05388278209182296),
    (0.0, 0.056583737647011995, 0.17070729514915808),
    (0.0200625, 0.03359898360293825, 0.06066920594682238),
)


class Contract(NamedTuple):
    """Expiry in years, strike divided by forward and European option type."""

    market: str
    ttm: float
    strike: float
    side: str


class ReferenceCase(NamedTuple):
    """One fitted parameter vector and its independent decimal Black IV."""

    contract: Contract
    model: str
    reference_iv: float
    params: OneFactorParams


GLD = Contract("GLD 2024-03-28", 0.2519120552384576, 1.058185542285882, "C")
SPXW = Contract("SPXW", 0.2546442168315576, 0.9426610967478845, "P")
REFERENCE_CASES = (
    ReferenceCase(
        GLD, "Heston", 0.1608463681833943,
        HestonParams(
            v0=0.023321589375182847, theta=0.017959985664382307,
            kappa=4.444907519105504, rho=0.7372617342871397,
            volvol=0.39955598425028677,
        ),
    ),
    ReferenceCase(
        GLD, "Gaussian", 0.15645354256415148,
        GaussianVolParams(
            sigma0=0.1572624248620265, theta=0.010000000000000002,
            kappa=4.444907519105504, volvol=0.3865716230780479,
            rho=0.5426066046031044,
        ),
    ),
    ReferenceCase(
        GLD, "ExpOU", 0.12836130182263028,
        ExpOUParams(
            sigma0=0.14924986751734035, m=-3.9684891905951734,
            kappa=4.444907519105504, volvol=3.2944411224729215,
            rho=-2.220446049250313e-16,
        ),
    ),
    ReferenceCase(
        GLD, "Linear", 0.12982591173124033,
        LogSvParams(
            sigma0=0.15622181721039433, theta=0.056867774939478886,
            kappa1=4.444907519105504, kappa2=0.0,
            beta=-1.6855272268033732e-13, volvol=1.7213295304023533,
            H=0.5,
        ),
    ),
    ReferenceCase(
        GLD, "Quadratic", 0.15231854327553723,
        LogSvParams(
            sigma0=0.15135707503523674, theta=0.07902491116398662,
            kappa1=1.1541152024551362, kappa2=20.287695132618424,
            beta=1.3118450242212916, volvol=2.355659210071426,
            H=0.5,
        ),
    ),
    ReferenceCase(
        GLD, "GARCH", 0.12971451259150782,
        GarchDiffusionParams(
            v0=0.024828148357866786, theta=0.006477965474152056,
            kappa=4.444907519105504, volvol=2.9814302032258246,
            rho=-2.220446049250313e-16,
        ),
    ),
    ReferenceCase(
        GLD, "ThreeHalves", 0.14933541716358273,
        ThreeHalvesParams(
            v0=0.02338030982993252, a=4.444907519105504,
            c=0.17779639384830992, volvol=29.365458145290333,
            rho=0.5980941193389918,
        ),
    ),
    ReferenceCase(
        SPXW, "Heston", 0.1834043875277971,
        HestonParams(
            v0=0.008771628438177035, theta=0.043140971171406216,
            kappa=7.612074764907458, rho=-0.9189327258385165,
            volvol=0.8103819577543612,
        ),
    ),
    ReferenceCase(
        SPXW, "Gaussian", 0.18077171214378454,
        GaussianVolParams(
            sigma0=0.08348228298285751, theta=0.08192045840460666,
            kappa=7.612074764907458, volvol=0.6599143415623425,
            rho=-0.7543957720856244,
        ),
    ),
    ReferenceCase(
        SPXW, "ExpOU", 0.18285934273286064,
        ExpOUParams(
            sigma0=0.0960177206864095, m=-2.3651556928955464,
            kappa=7.612074764907458, volvol=3.6372292352868696,
            rho=-0.6328157095059708,
        ),
    ),
    ReferenceCase(
        SPXW, "Linear", 0.18382182801908992,
        LogSvParams(
            sigma0=0.09945881870427131, theta=0.19555094139063026,
            kappa1=7.612074764907458, kappa2=0.0,
            beta=-2.243704311687997, volvol=0.20000000000000562,
            H=0.5,
        ),
    ),
    ReferenceCase(
        SPXW, "Quadratic", 0.1823119036029316,
        LogSvParams(
            sigma0=0.09477826243625095, theta=0.18898823613248275,
            kappa1=5.615454659757832, kappa2=11.133289442017116,
            beta=-2.562047355559165, volvol=3.057281424448717,
            H=0.5,
        ),
    ),
    ReferenceCase(
        SPXW, "GARCH", 0.17656614029386059,
        GarchDiffusionParams(
            v0=0.009095807066782435, theta=0.04315126167911533,
            kappa=7.612074764907458, volvol=3.901618525030597,
            rho=-0.9799999999999998,
        ),
    ),
    ReferenceCase(
        SPXW, "ThreeHalves", 0.17542580334206956,
        ThreeHalvesParams(
            v0=0.01321634445030842, a=7.612074764907458,
            c=0.30448342687207036, volvol=19.602754568330372,
            rho=-0.9799999999999999,
        ),
    ),
)
