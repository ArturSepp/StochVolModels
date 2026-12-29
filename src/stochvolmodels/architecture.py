"""Import policy for the installed pricing library.

Layers are top-level package names. Each layer may import its own modules and
the standard library. The package root has a separate lazy export contract.
The policy is data only, read by tests and documented in docs/architecture.md.
"""

ALLOWED_EDGES = {
    "__init__": (),
    "architecture": (),
    "local_path": (),
    "utils": (),
    "data": ("utils",),
    "estimation": (),
    "fitters": ("data", "utils"),
    "pde_solvers": ("utils",),
    "models": ("data", "utils", "pde_solvers"),
    "pricers": ("models", "pde_solvers", "data", "utils"),
    "products": ("data",),
    "valuation": ("products", "data", "utils"),
    # Model calibration composes fitters and pricing engines.
    "calibration": (
        "architecture", "local_path", "utils", "data", "estimation", "fitters",
        "pde_solvers", "models", "pricers", "products", "valuation",
    ),
}
LAYERS = frozenset(ALLOWED_EDGES)

EXTERNAL_ALLOWANCES = {
    "__init__": (),
    "architecture": (),
    "local_path": (),
    "utils": ("numpy", "scipy", "numba"),
    "data": ("numpy", "pandas", "numba", "vanilla_option_pricers"),
    "estimation": ("numpy", "pandas", "scipy"),
    "fitters": ("numpy", "pandas", "scipy", "numba", "vanilla_option_pricers"),
    "pde_solvers": ("numpy", "scipy", "numba"),
    "models": ("numpy", "scipy", "numba"),
    "pricers": ("numpy", "scipy", "numba", "vanilla_option_pricers"),
    "products": ("numpy",),
    "valuation": ("numpy", "numba"),
    "calibration": ("numpy", "scipy", "vanilla_option_pricers"),
}

# File-specific permissions do not extend to other modules in the same layer.
MODULE_IMPORTS = {"utils.plots": ("matplotlib", "seaborn")}
LAZY_IMPORTS = {
    "local_path": ("yaml",),
    "fitters.adapters.oca": ("option_chain_analytics",),
    "fitters.adapters.oca_diagnostics": ("option_chain_analytics",),
}
FACADE_EXCEPTIONS = {
    "pricers.logsv_pricer.LogSVPricer.calibrate_model_params_to_chain": "calibration",
    "pricers.logsv_pricer._LogSvCalibrationObjective": "calibration",
    "pricers.model_pricer.ModelPricer.calibrate_model_params_to_chain": "calibration",
    "pricers.model_pricer.ModelPricer.model_mc_price_chain": "valuation",
}

# Baseline 2026-12-28. Keys are individual source modules. Internal targets name
# the imported module, external targets name the dependency. Remove a permission
# with the import. Keep deferred imports deferred, even in a compatibility module.
STAGING_EXCEPTIONS = {
    # Stage 6, separate density, fitting and calibration workflows.
    "data.density": ("pde_solvers.grids",),
    "fitters.dupire": (
        "models.lsv", "models.lsv.local_vol", "pde_solvers", "pde_solvers.operators_1d",
        "pde_solvers.poisson",
    ),
    "fitters.logsv_backbone": ("models.logsv.moments", "models.logsv.params"),
    "fitters.lsv_fixed_point": (
        "models.logsv.params", "models.lsv", "models.lsv.local_vol", "pde_solvers",
    ),
    "fitters.lsv_market": ("models.lsv",),
    "fitters.lsv_market_pipeline": (
        "models.logsv.params", "models.lsv.local_vol", "pde_solvers",
        "pricers.logsv_pde_pricer", "pricers.lsv_mc_pricer",
    ),
    "fitters.lsv_parametric": (
        "models.logsv.params", "models.lsv", "models.lsv.local_vol", "pde_solvers",
        "products.payoffs",
    ),
    "fitters.lsv_projection": (
        "models.logsv.params", "models.lsv", "models.lsv.local_vol", "models.lsv.propagation",
        "pde_solvers",
    ),
    "fitters.sparse_local_vol": (
        "models.lsv.local_vol", "pde_solvers", "pricers.local_vol_pde_pricer",
    ),
    "fitters.sparse_surface": (
        "models.lsv.local_vol", "pde_solvers", "pricers.local_vol_pde_pricer",
    ),
    "pricers._one_factor_mc": ("valuation",),
    "pricers.accumulator": ("products.accumulator",),
    "pricers.autocall": ("products.autocall", "products.payoffs"),
    "pricers.barrier_reverse_convertible": ("products.barrier_reverse_convertible", "valuation"),
    "pricers.density_pricer": ("valuation",),
    "pricers.local_vol_pde_pricer": ("products.payoffs",),
    "pricers.logsv_pde_pricer": ("products.payoffs",),
    "pricers.lsv_mc_pricer": ("products.payoffs", "valuation.mc_estimators"),
    "products.accumulator": ("utils._arrays",),
    "products.autocall": ("utils._arrays",),
    "products.barrier_reverse_convertible": ("utils._arrays",),
    "products.payoffs": ("utils.config",),
    # Stage 8, retire the historical loader and compatibility dependencies.
    "data.fetch_option_chain": ("local_path", "fitters.adapters.oca", "option_chain_analytics"),
    "models.inverse_gamma.terminal": ("vanilla_option_pricers",),
    "models.logsv.calibration_spec": ("pandas",),
    "models.logsv.params": ("pandas",),
    "pricers.factor_hjm.factor_hjm_pricer": ("pandas", "seaborn"),
    "pricers.factor_hjm.rate_logsv_ivols": ("pandas",),
    "pricers.logsv.vol_moments_ode": ("fitters.logsv_backbone", "pandas"),
    "pricers.logsv_pricer": ("fitters.logsv_backbone",),
    "pricers.model_pricer": ("matplotlib", "pandas", "seaborn"),
    "utils.funcs": ("pandas",),
    "utils.plots": ("local_path", "pandas"),
    "utils.var_swap_pricer": ("pandas",),
}
# Stage 6, these helpers must stay local to the functions that need them.
LAZY_STAGING_EXCEPTIONS = {
    "fitters.lsv_projection": ("pricers.local_vol_pde_pricer", "pricers.logsv_pde_pricer"),
    "valuation.density_valuation": ("vanilla_option_pricers",),
}
