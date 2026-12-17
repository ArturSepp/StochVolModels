"""Bounded coordinates for one-factor smile fitting with fixed reversion rates."""

from copy import deepcopy
from dataclasses import fields, replace

import numpy as np

from stochvolmodels.models.exp_ou import ExpOUParams
from stochvolmodels.models.garch_diffusion import GarchDiffusionParams
from stochvolmodels.models.gaussian_vol import GaussianVolParams
from stochvolmodels.models.heston.params import HestonParams
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.models.one_factor import OneFactorParams, factor_spec, stationary_moments
from stochvolmodels.models.three_halves import ThreeHalvesParams
from stochvolmodels.pricers.one_factor_sv import SVFitSpec, SVMomentPolicy


class Inadmissible(ValueError):
    """A numerical trial outside the joint parameter domain."""


def _aliases(p):
    """Map study levels to their native fields. Heston levels are already variances."""
    if isinstance(p, (HestonParams, LogSvParams)):
        return {}
    return {
        "initial_vol": "sigma0" if isinstance(p, (GaussianVolParams, ExpOUParams)) else "v0",
        "target_vol": "m" if isinstance(p, ExpOUParams) else (
            "c" if isinstance(p, ThreeHalvesParams) else "theta"
        ),
    }


def _level(p, key, name):
    """Read a native value or invert its study parametrisation."""
    value = getattr(p, name)
    if key == name or isinstance(p, GaussianVolParams):
        return value
    if isinstance(p, ExpOUParams):
        return np.exp(value) if name == "m" else value
    return np.sqrt(p.a / value if name == "c" else value)


def _native(p, key, name, x):
    """Decode a level without changing a historical speed."""
    if key == name or isinstance(p, GaussianVolParams):
        return x
    if isinstance(p, ExpOUParams):
        return np.log(x) if name == "m" else x
    return p.a / x**2 if name == "c" else x**2


def _interval(key, bounds):
    """Require finite boxes, with no implicit freezing via equal endpoints."""
    box = np.asarray(bounds, dtype=float)
    if box.shape != (2,) or not np.isfinite(box).all() or box[0] >= box[1]:
        raise ValueError(f"expected finite increasing bounds for {key}, got {bounds!r}")
    return tuple(map(float, box))


def _leg(radius, other):
    """Return the nonnegative complementary loading close to either axis."""
    return np.sqrt(max(0., (radius - other) * (radius + other)))


class ParameterMap:
    """Encode only requested coordinates and preserve every other native field."""

    def __init__(self, p: OneFactorParams, spec: SVFitSpec):
        factor_spec(p).validate(p)
        self.template = deepcopy(p)
        self.required = spec.moment_policy is SVMomentPolicy.FINITE_VARIANCE_SECOND_MOMENT
        self.limit = 1 - spec.moment_margin
        aliases = _aliases(p)
        if isinstance(p, LogSvParams):
            allowed = {"sigma0", "theta", "beta", "volvol"}
        elif isinstance(p, HestonParams):
            allowed = {"v0", "theta", "rho", "volvol"}
        else:
            allowed = set(aliases) | set(aliases.values()) | {"rho", "volvol"}
        unknown = set(spec.bounds) - allowed
        if unknown:
            raise ValueError(f"unsupported coordinates {unknown}, choose from {sorted(allowed)}")
        self.names = {key: aliases.get(key, key) for key in spec.bounds}
        if len(set(self.names.values())) != len(self.names):
            raise ValueError(f"duplicate native fields in {self.names}")
        self.fixed = {f.name: getattr(self.template, f.name) for f in fields(p)
                      if f.name not in self.names.values()}
        self.box = {k: _interval(k, b) for k, b in spec.bounds.items()}
        self.linear = isinstance(p, LogSvParams) and p.kappa2 == 0
        self.coupled = self.required and self.linear and {"beta", "volvol"} <= self.box.keys()
        for key, (lo, hi) in self.box.items():
            name = self.names[key]
            if name == "rho":
                lo, hi = max(lo, -1.), min(hi, 1.)
                if isinstance(p, (ExpOUParams, GarchDiffusionParams)) and (
                    p.volvol > 0 or "volvol" in self.box
                ):
                    hi = min(hi, 0.)
            elif name == "beta":
                hi = min(hi, p.kappa2)
            elif name == "volvol" or (name == "v0" and isinstance(p, HestonParams)):
                lo = max(lo, 0.)
            elif name != "m" or key == "target_vol":
                if not isinstance(p, GaussianVolParams) and lo <= 0:
                    raise ValueError(f"positive lower bound required for {key}, got {lo}")
            self.box[key] = lo, hi
        if isinstance(p, (ExpOUParams, GarchDiffusionParams)) and (
            "volvol" in self.box and "rho" not in self.box and p.rho > 0
        ):
            raise ValueError(f"no positive noise feasible at fixed rho={p.rho}")
        if self.required and isinstance(p, GarchDiffusionParams) and "volvol" in self.box:
            lo, hi = self.box["volvol"]
            self.box["volvol"] = lo, min(hi, np.sqrt(2 * p.kappa * self.limit))
        if self.required and self.linear:
            self.radius = np.sqrt(2 * p.kappa1 * self.limit / 3)
            if not self.coupled and "volvol" in self.box:
                lo, hi = self.box["volvol"]
                self.box["volvol"] = lo, min(hi, _leg(self.radius, abs(p.beta)))
            if not self.coupled and "beta" in self.box:
                lo, hi = self.box["beta"]
                self.box["beta"] = max(lo, -_leg(self.radius, p.volvol)), hi
        self.encoded = self.box.copy()
        start = self.coordinates(p)
        if self.coupled:
            # Intersect each arc of constant total noise with the loading box.
            # In the study b_min=0, reducing this to beta=-q*sqrt(eta²-e_min²).
            b_lo, b_hi = self.box["beta"]
            e_lo, e_hi = self.box["volvol"]
            self.encoded["beta"] = (0., 1.)
            self.encoded["volvol"] = (np.hypot(b_hi, e_lo),
                                       min(self.radius, np.hypot(b_lo, e_hi)))
            eta = np.hypot(p.beta, p.volvol)
            left, right = self._arc(eta)
            start["beta"] = 0. if left >= right else np.clip((-p.beta-left)/(right-left), 0, 1)
            start["volvol"] = eta
        for key, (lo, hi) in self.encoded.items():
            if lo >= hi or self.box[key][0] >= self.box[key][1]:
                raise ValueError(f"empty feasible interval for {key}: {self.box[key]}, {(lo, hi)}")
        self.check(p)
        self.bounds = np.array(list(self.encoded.values())).T
        self.x0 = np.clip(list(start.values()), *self.bounds)

    def _arc(self, eta):
        """Range of absolute beta on the feasible arc at total loading eta."""
        b_lo, b_hi = self.box["beta"]
        e_lo, e_hi = self.box["volvol"]
        return max(-b_hi, _leg(eta, e_hi)), min(-b_lo, _leg(eta, e_lo))

    def coordinates(self, p):
        """Return fitted levels in the caller's units and order."""
        return {k: float(_level(p, k, name)) for k, name in self.names.items()}

    def decode(self, x: np.ndarray) -> OneFactorParams:
        """Build a detached native vector, directly testing the 3/2 inequality."""
        if x.shape != self.x0.shape or not np.isfinite(x).all() or (
            np.any(x < self.bounds[0]) or np.any(x > self.bounds[1])
        ):
            raise Inadmissible(f"invalid encoded vector {x!r} for {self.bounds}")
        values = dict(zip(self.names, x, strict=True))
        if self.coupled:
            q, eta = values["beta"], values["volvol"]
            left, right = self._arc(eta)
            b = left + q * (right-left)
            values["beta"] = -b
            # Avoid cancellation at q=1 and preserve the independent noise floor.
            floor = self.box["volvol"][0]
            h = _leg(eta, floor)
            values["volvol"] = min(self.box["volvol"][1], np.hypot(floor, _leg(h, b)))
        changes = {name: float(_native(self.template, k, name, values[k]))
                   for k, name in self.names.items()}
        p = replace(self.template, **changes)
        try:
            factor_spec(p).validate(p)
        except ValueError as exc:
            raise Inadmissible(str(exc)) from exc
        return p

    def usage(self, p):
        """Moment threshold ratio for the two families with a finite cap."""
        if isinstance(p, GarchDiffusionParams):
            return p.volvol**2 / (2 * p.kappa)
        if self.linear and p.kappa1 > 0:
            return 1.5 * (p.beta**2 + p.volvol**2) / p.kappa1
        return None

    def check(self, p) -> dict[str, float]:
        """Recheck native admissibility, caller boxes and stationary requirements."""
        factor_spec(p).validate(p)
        for key, value in self.coordinates(p).items():
            lo, hi = self.box[key]
            if not lo - 1e-13 <= value <= hi + 1e-13:
                raise ValueError(f"{key}={value} outside [{lo}, {hi}]")
        checks = {}
        if isinstance(p, HestonParams):
            checks["feller_slack"] = 2 * p.kappa * p.theta - p.volvol**2
        usage = self.usage(p)
        if usage is not None:
            checks["moment_usage"] = usage
            if self.required and usage > self.limit + 1e-14:
                raise ValueError(f"moment usage {usage} exceeds {self.limit}")
        if self.required:
            mean, second = stationary_moments(p)
            if not np.isfinite([mean, second]).all():
                raise ValueError(f"invalid stationary moments {mean}, {second}")
            checks.update(variance_mean=mean, variance_second=second)
        return checks

    def active(self, p) -> dict[str, str]:
        """Report binding native-coordinate limits and the separate moment cap."""
        result = {}
        for key, value in self.coordinates(p).items():
            for side, edge in zip(("lower", "upper"), self.box[key], strict=True):
                if abs(value - edge) <= 1e-7 * max(1., abs(edge)):
                    result[key] = side
        usage = self.usage(p)
        if self.required and usage is not None and self.limit - usage <= 1e-7:
            result["moment"] = "upper"
        return result
