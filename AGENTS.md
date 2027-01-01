## Python environment (mandatory)

- On this Windows workspace, always use **uv-managed Python 3.12** to create or repair
  environments, including build and test environments. Never use a Codex runtime, system
  Python, the `py` launcher or a bare `python` command as the base interpreter.
- In PowerShell set
  `$base = Join-Path $env:APPDATA 'uv\python\cpython-3.12-windows-x86_64-none\python.exe'`.
  If missing, run `uv python install 3.12` and recheck. If uv is off PATH, use
  `C:\Python\ArturSepp312\Scripts\uv.exe`. Stop if the managed runtime is unavailable.
- Keep environments under `C:\Python`. Never create, use or install into an environment in
  OneDrive. Report any existing OneDrive environment for removal.
- If the environment is missing, run `& $base -m venv C:\Python\StochVolModels312` before
  invoking any setup helper that requires the environment to exist.
- For repairs, back up `pyvenv.cfg` and the launchers. Preserve installed packages. For a
  standard Python 3.12 venv run `& $base -m venv --upgrade --without-pip C:\Python\StochVolModels312`.
  For a uv-created 3.12 environment (`uv =` in `pyvenv.cfg`), update only `home` to the
  directory returned by `Split-Path -Parent $base`. Preserve uv's launchers and settings.
- After creation or repair, run the environment's `Scripts\python.exe` with
  `-I -B -c "import encodings, sys; print(sys.version, sys.prefix, sys.base_prefix)"`.
  Verify Python 3.12, the intended environment and the managed base directory before proceeding.
- Use `C:\Python\StochVolModels312\Scripts\python.exe` for Python, tests, lint and package installation.
  Before any uv project command, set `$env:UV_PROJECT_ENVIRONMENT = 'C:\Python\StochVolModels312'`
  in the same shell. Never let uv create a checkout-local `.venv`. For `uv pip`, pass
  `--python C:\Python\StochVolModels312\Scripts\python.exe`.
- Run standard portfolio tasks through
  `& "$env:USERPROFILE\OneDrive\analytics\my_github\ArturSepp\scripts\repo_governance\Invoke-Repo.ps1" -Task verify`.
  Use `-Task check` or `-Task test` for a narrower run. The launcher selects this repository's
  external interpreter and routes generated state to C:.

<!-- BEGIN PRIVATE CI -->
## Local verification and private CI

- Run focused checks locally while editing. Before an authorised push, run the repository's
  local verification (use `Invoke-Repo.ps1 -Task verify` where registered). Batch related,
  verified commits into one push per milestone. Keep unrelated changes separate.
- The $12 monthly GitHub Free compute allowance is shared across each billing owner's
  private repositories. Keep paid usage at $0 with the spending limit enabled.
  Keep standard public CI intact. It does not consume this allowance.
- Before triggering private CI, check the owner's remaining allowance against the estimated
  cost of all jobs, using recent runtimes and accounting for runs in flight.
  Reserve room for required checks. Defer optional runs if usage is unknown. When the
  remaining allowance cannot cover a run, continue locally and report CI as pending
  until the allowance resets.
- Check the exact commit for queued, running or successful checks before dispatching.
  Avoid duplicate runs and empty trigger commits. Diagnose failures locally and retry
  only affected jobs when possible. Retry a billing failure only after the block clears.
- Preserve required PR, packaging and release checks. Report local results separately
  from hosted CI. Never bypass checks, enable paid usage or change repository visibility
  to work around a limit.
<!-- END PRIVATE CI -->

<!-- BEGIN ENVIRONMENT REUSE -->
## Environment reuse and cleanup on Windows

- Reuse `C:\Python\StochVolModels312` across branches, worktrees, tests, examples,
  documentation and retries. Check `sys.prefix` and the imported source path. Never
  repoint a shared editable install to another checkout. Use a fresh process or output
  directory for repeat runs. Do not create persistent environments per stage or task.
- Preserve explicitly required paper, production, candidate and rollback environments.
  Historical run instructions do not authorise recreating them. Never replace a missing
  production environment with a different version. Follow its qualification procedure.
- For a required clean install, use approved inputs locally or in an existing CI job.
  Locally use at most one temporary `C:\Python\StochVolModelsCheck312`. Run independent profiles
  sequentially from empty installs. Keep all existing test and isolation requirements.
  Never nest environments or accumulate package copies inside an existing environment.
- If the temporary path is occupied, report it and stop that check. Never choose another
  name or clear a pre-existing path. Set `UV_PROJECT_ENVIRONMENT` to the exact target
  and use its explicit interpreter. Save versions, artifact hashes and results before cleanup.
- In `finally` restore prior settings and remove only the temporary installation created by
  this run, including on failure. First verify ownership, the resolved absolute path, absence
  of links or junctions that could redirect deletion, and that no process is using it.
  Preserve shared caches. Removing any pre-existing environment needs explicit approval.
- Compare `C:\Python` before and after installation or release work. Report any residue.
  A completed check leaves no new temporary environment, package tree or build directory.
<!-- END ENVIRONMENT REUSE -->

<!-- BEGIN LOCAL RUNNERS -->
## Local Python runners (mandatory)

- Every local runner, including research scripts, backtests, diagnostics, examples and
  paper replication scripts, must define `class Locals(Enum)` and `run_local(local: Locals)`.
  This applies in every directory, even for a single case. Keep any additional parameters.
- The `if __name__ == '__main__':` guard must contain only a direct call to
  `run_local(local=Locals.<CASE>)` with an explicit enum member. Preserve the user's selected
  case and settings when editing. Put any run-all logic inside the dispatcher.
- Never replace `Locals` or `run_local` with `main()`, wrap the local entry point in `main()`,
  or route it through a command-line parser. If a CLI is needed, keep it separate and
  have it call `run_local(local=...)`.
<!-- END LOCAL RUNNERS -->

# AGENTS.md

Guidance for AI coding agents working in the **StochVolModels** repository.

## OSS documentation standard

- Before creating or substantively revising reader-facing documentation, read the
  [shared OSS documentation standard](https://github.com/ArturSepp/ArturSepp/blob/main/docs/documentation_standard.md).
  It owns the common layout, author/date attribution, portable Markdown mathematics,
  references, reproducible figures, and review requirements.
- Apply this repository's API, docstring, data, build, and validation conventions alongside
  that guide. Keep package-specific procedures here or in the local documentation supplement;
  update common rules in the shared guide instead of maintaining another copy.
- Linking the standard does not mark legacy pages migrated or reviewed. Preserve explicit
  pending work and record checks actually performed.

## Project overview

`stochvolmodels` implements pricing analytics and Monte Carlo simulation for stochastic
volatility models — the Karasinski-Sepp log-normal stochastic volatility model (with
quadratic drift) and the Heston model as benchmark — for European calls and puts and
their implied volatilities. The design is a single generic model interface: a
closed-form moment generating function for Fourier-transform pricing on one side, and
Monte Carlo dynamics on the other, so analytic and simulated prices are directly
comparable.

This is the reference implementation maintained by one of the model's originators.
`papers/` reproduces the computations and figures of the published papers.
The provisional PDE stack separates generic numerical solvers (`pde_solvers/`), model
coefficients and leverage (`models/`), payoffs (`products/`), vanilla valuation (`pricers/`),
and Dupire/leverage/market calibration (`fitters/`). It supports deterministic local volatility
and LogSV-based local stochastic volatility (LSV), with independent Monte Carlo comparisons.

Distribution and import name `stochvolmodels`. Licensed MIT (`LICENSE.txt`).

## Ecosystem position

This package is one of ten public Python libraries maintained at
[github.com/ArturSepp](https://github.com/ArturSepp). Check the owning package before
adding a capability or copying code between repositories.

| Package | Repository | Purpose |
|---|---|---|
| `qis` | QuantInvestStrats | performance analytics, backtesting, and factsheet reporting |
| `optimalportfolios` | OptimalPortfolios | portfolio construction and rolling backtesting |
| `factorlasso` | FactorLasso | sparse factor-model estimation |
| `bbg-fetch` | BloombergFetch | Bloomberg data in pandas DataFrames |
| `stochvolmodels` | StochVolModels | stochastic-volatility pricing and calibration |
| `trendfollowing` | TrendFollowingSystems | closed-form trend-following analytics |
| `privateassets` | PrivateAssets | multi-factor PME for private assets |
| `goal-based-allocation` | GoalBasedAllocation | goal-based allocation under regime-switching jump-diffusions |
| `vanilla-option-pricers` | VanillaOptionPricers | Numba-vectorised BSM and Bachelier pricing |
| `option-chain-analytics` | OptionChainAnalytics | point-in-time option-chain data and queries |

Core dependency edges: `optimalportfolios` consumes `qis` and `factorlasso`;
`trendfollowing` and `privateassets` consume `qis`; `stochvolmodels` consumes
`vanilla-option-pricers`; `option-chain-analytics` consumes `qis` and
`vanilla-option-pricers`. The remaining packages have no core stack dependencies.

Optional edges: PrivateAssets' `factors` extra adds `factorlasso`; StochVolModels'
`research` extra adds `qis` and `option-chain-analytics`; OCA's `bloomberg` and `all`
extras add `bbg-fetch`. Core imports must work without optional dependencies.
OCA never imports StochVolModels or the private SigmaStrats consumer. Exact
maintainer-tool exceptions are recorded in `.github/stack-policy.json`; they do
not authorise adding those dependencies to core or importing them at package root.

## Repository layout

```
src/stochvolmodels/
  pricers/           concrete ModelPricer adapters and their calibration/plot methods;
                     compatibility modules retain former numerical import paths;
                     factor_hjm/ holds the rates implementation
  data/              option chains, paths and immutable density states
  fitters/           smile, Dupire, leverage and LSV market calibration; development diagnostics
  models/            parameters, transforms, simulation, moments, LSV propagation and
                     coefficient adapters; rough_logsv/ owns rough numerical code
  products/          payoff and monitoring conventions
  valuation/         path valuation, Monte Carlo estimators and terminal density integration
  pde_solvers/       public generic grids, theta/ADI solvers, jump operators and diagnostics
  utils/             numerical utilities (Fourier transforms, quadrature, plotting)
  tests/             package tests (test_*.py)
examples/            repository-only runnable examples and component development runners
  docs/              canonical scripts excerpted by the documentation pages
projects/            untracked working papers and research projects; never staged
papers/              maintained paper replication code and historical study adapters
  <paper>/paper/     article PDF and LaTeX source, where available
  <paper>/replication/tests/  tests for the paper's replication code
docs/                Sphinx/Furo user guide, API reference, and adoption documentation
  images/            reviewed documentation exhibits and their provenance manifest
validation/pde_reference/  public, repository-only historical LSV implementations
                     and fixtures; independent comparison namespace, excluded from PyPI
scripts/             repository checks; check_docs.py, docs_inventory.json and
                     docs_analytics/ own the documentation standard and exhibits
CHANGELOG.md         every public change is recorded here
```

The entire generic PDE engine is public under `src/stochvolmodels/pde_solvers/`.
Keep historical comparison implementations under `validation/pde_reference/`, outside the
installed namespace. They are tracked and required by the `pde_reference` source-test lane;
do not restore an ignored engine or a private-runner dependency. Preserve the independent
wheel/sdist inventory checks when adding public modules. Agent evidence stays under ignored
`agents/`; private provider data and machine-local settings do not enter distributions.

Package tests live in `src/stochvolmodels/tests/`. Each paper keeps its tests in
`papers/<paper_id>/replication/tests/`. Run the paper suite separately from the
repository root. Package tests must not import code from `papers/` or `projects/`.
Component development runners live in `examples/<owning_package>/run_<subject>.py`
and expose `Locals` and `run_local(local=...)`.

## Commands

```bash
uv sync --group test --locked
uv run pytest -m "not slow"                       # core-fast source suite
uv run pytest -m slow                             # numerical regression/simulation suite
uv run pytest --cov=stochvolmodels --cov-report=json
uv run python scripts/check_coverage_scopes.py coverage.json
uv run --only-group lint ruff check --select F,TID251,TID253,ICN src/stochvolmodels
uv run --only-group lint interrogate -v src/stochvolmodels
python -m pytest --pyargs stochvolmodels          # complete installed-wheel collection
python scripts/check_docs.py                      # documentation sources, ownership, api.md
python -m scripts.docs_analytics.run --list       # every displayed image is registered
```

Documentation work follows `docs/documentation_standard.md`, the local supplement to the shared
standard linked below.

Optional extras: `research` (pulls in `qis` and OCA), `visualization`, `numerical`, `jupyter`,
`docs`, `all`. The `test` dependency group includes `pytest-regressions`. Supported Python is
>= 3.11.5. CI runs Linux 3.11 - 3.14, Windows 3.12 numerical regressions, macOS 3.12 smoke tests, a core-only installed
wheel, cross-platform quickstarts, documentation/doctests/link checks, and scheduled audits.

## Conventions

- Use NumPy (`np`) for elementary numerical operations and constants, and `scipy.special`
  for special functions. `math`/`cmath` imports are rejected by Ruff except for narrowly
  justified, documented import-line exceptions: currently the compiled `math.erf` kernel
  and accurate `math.fsum` valuation sums. Preserve exact integer combinations with
  `scipy.special.comb(..., exact=True)`. See `CONTRIBUTING.md#numerical-imports`.
- Package tests are named `test_*.py` and live in `src/stochvolmodels/tests/`. Nothing named
  `test_*.py` sits anywhere else in the package.
- Keep component development dispatchers under `examples/calibration/`, `examples/data/`, `examples/estimation/`,
  `examples/fitters/`, `examples/models/` or `examples/pricers/`. Run them from the checkout with
  `python -m examples.<owning_package>.run_<subject>`. Every pytest-shaped file collects a test.
- Keep direct QIS imports in checkout-only examples and papers. Use `vop` for qualified calls
  to `vanilla_option_pricers` in the installed package and its tests.
- Line length 100 (`ruff`, configured rules `E`, `F`, `W`; CI gates correctness and import
  boundaries through `F`, `TID251`, `TID253`, and `ICN`).
- Many pricing and simulation kernels are `numba`-compiled: keep those kernels array-based,
  avoid pandas inside compiled code, and preserve the existing signature style. A
  mutable default such as `arr: np.ndarray = None` cannot be typed in nopython mode.
- Expose the path, transform or terminal-law capabilities that the model supports.
  Cross-validate numerical results against independent analytical, PDE or Monte Carlo
  references; do not invent a transform capability for models without one.
- Dataclasses carry model parameters; enums carry model and option type selection.
- Runnable examples sit behind an enum of cases plus a dispatcher called under
  `if __name__ == '__main__':`. Package development runners, repository examples and paper
  replication dispatchers use `Locals` and `run_local(local=...)`.
- Runnable examples live under root `examples/`, are repository-only, and are excluded from the
  wheel. Stable user examples use the public API; advanced examples may use internals when labelled.
- Regression tests use `pytest-regressions`; when output legitimately changes, update
  the stored regression files deliberately and say so.
- Docstrings are NumPy-style. Where a function implements a published result, the
  docstring cites the equation number — see "Papers and equation numbering".

## Paths

Nothing in `papers/` or `examples/` hardcodes a developer filesystem path. Output and input
directories resolve through the package-wide module:

```python
from stochvolmodels import local_path as lp

qis.save_fig(fig, file_name='fig_1', local_path=lp.get_output_path())
bbg_vols_path = f"{lp.get_resource_path()}bbg_vols\\"
```

`src/stochvolmodels/settings.yaml` is the ignored machine-local configuration; copy the committed
`settings.yaml.example` beside it. Missing keys default to the ignored `resources/` and `outputs/`
directories under the repository root. The getters return absolute strings with a trailing path
separator, matching the QIS ecosystem convention. Convert to `Path` only when a consumer needs
path operations. Do not reintroduce absolute paths outside the ignored YAML.

## Papers and equation numbering

Follow `$oss-quant-stack` A7 for the distinction between manuscripts with a venue
and work in `projects/`, and for the boundary between repository and workspace tests.

Two directories carry the article and its LaTeX source under `paper/`. Docstrings that
cite equations cite the **published PDF**, not the `.tex`, because the numbering
differs in both cases:

- Log-normal SV: the PDF numbers by section, the source sequentially. Source (1), (2),
  (3) are the PDF's (2.1), (2.2), (2.3).
- Factor HJM: both number sequentially, but the source predates the revision that added
  the auxiliary factor, so numbering diverges after equation (2).

Each `paper/README.md` records this. Do not "correct" an equation reference against the
LaTeX source.

## Constraints — do not do these

- Do not change model parameterisations or the moment generating function without
  re-running `papers/` — published papers depend on this code.
- Do not make `qis` a hard dependency: it is an optional `research` extra used by the
  paper code, not by the pricing library. `yfinance` is likewise test and example only.
- SVM supports European option chains, user-supplied pathwise payoffs and concrete
  cash-settled OTC products in `products/` with a payment schedule fixed at issue,
  a named model capability and an independent valuation reference.
  A product admitted after 2.21.0 is also valued under at least one stochastic or
  local-stochastic volatility model of the package.
  SVM also prices listed American calls and puts under deterministic local
  volatility and LogSV-LSV as a provisional capability, outside the OTC product catalogue.
- Do not silently regenerate `pytest-regressions` baselines to make a failing test pass.
- Do not commit calibration output or figures. The one exception is the documentation
  exhibits: reviewed PNG previews in `docs/images/` and `docs/images/analytics_manifest.json`,
  generated by a registered producer in `scripts/docs_analytics/` and published as described in
  `docs/documentation_standard.md`. Nothing else under `docs/`, and nothing in `docs/figures/`,
  is committed as an image.
- Do not add a dependency without asking. PyYAML is imported lazily in
  `stochvolmodels.local_path` precisely to avoid becoming one.

## Repository-specific agent artifacts

<!-- ===== SHARED AGENT CORE (standalone variant) — begin =====
     Generated from SHARED_AGENT_CORE.md in the maintainer's project knowledge. Do not hand-edit
     between these markers — propose the change to the maintainer instead. Variants: builder
     (qis) / consumer / standalone. Centred EW variance from agent core v1.9.
     Last synced 2026-12-29, agent core v1.8; scoped StochVolModels amendment -->

## Domain invariants

- **EW variances follow one convention.** Centre on the weighted mean at the estimation
  date, normalise the weights by their actual sum and divide the weighted sum of squares
  by `W - Q / W`. The rule covers a variance, a covariance and the residual variance that
  enters a covariance `B F B' + D` built with the same fitted loadings: the loadings
  already carry the noise that the fit absorbed, so a deduction for fitted slopes counts
  it twice. A divisor `W - h` with the weighted hat trace, or an effective-dof divisor,
  estimates the error variance for standard errors and GLS weights only. The centred
  estimate equals `pandas.ewm().var()` and `.cov()`. Subtracting `qis.compute_ewm(x)` from
  `x` and then taking a second moment understates a variance by `(N-1)^2 / (N (N+1))` and
  is not used. Betas and correlations do not depend on the level.
- **No look-ahead in any rolling or expanding estimation.** Estimation is point-in-time; a
  full-sample statistic inside a rolling path is forward-looking and wrong even when it runs
  clean.
- Conventions are stated, never implied: volatility quotation, rate and dividend conventions,
  annualisation. One convention per concept across the stack — if this package and a sibling
  disagree, that is a bug to report, not a difference to accommodate.

## Dependency surface

This package depends on the lower-level `vanilla-option-pricers` package for Black-Scholes-Merton
and Bachelier analytics. `qis` and `option-chain-analytics` enter only via the optional
`research` extra used by isolated research adapters and `papers/`. Ask before adding any
dependency.

**Never invent a symbol.** Set `$py` to the repository’s Python executable.
List all declared exports, including names loaded on demand, with
`& $py -c "import stochvolmodels; print(stochvolmodels.__all__)"`.
Check keyword arguments against the callable’s signature. Report missing symbols
before writing code that depends on them.

## Verification loop

- Plan → patch → verify. Name the verification command and its result when proposing a patch.
- A second pass is mandatory where a plausible patch can be numerically wrong and still run
  clean: calibration objectives, Fourier/characteristic-function integration, anything
  simulated. Verify against a reference computed a different way — here the analytic pricer and
  the Monte Carlo simulator cross-validate each other — and say which.
- Prove a new test fails before trusting that it passes: reintroduce the defect, watch it fail,
  restore.

## Escalation and scope

- Stop and propose before proceeding when a change would exceed roughly five files, alter a
  public signature, or touch a numerical path.
- Never change numerical results, random seeds, or computed values unless the change is the
  request.
- A public-signature change carries a `CHANGELOG.md` entry and a version bump in the same
  change. Removing a keyword argument from a function taking `**kwargs` is a silent break — the
  caller's keyword is swallowed and nothing raises. Treat it as breaking.
- Do not refactor beyond the requested scope. Propose the wider change; do not perform it.

## Concurrent sessions

More than one agent or session may work on this checkout at the same time, so a file can change
between your read of it and your write.

- Re-read a file from disk immediately before editing it. Never write a file from an earlier
  read: a whole-file write from a stale copy silently reverts another session's work.
- Prefer minimal anchored edits over whole-file replacement. If the on-disk content is not what
  you expected, stop and reconcile your change onto the current content rather than overwrite.

## Agent-generated artifacts

All agent-generated roadmaps, execution plans, audits, reports, handoffs, and other working
outputs live under the repository-root `agents/` directory, which is local and ignored by Git.
Never create `ROADMAP_*.md`, `Claude outputs/`, `Codex outputs/`, or similar agent-output
artifacts at the repository root. Name feature roadmaps `agents/ROADMAP_<feature>.md`. An
execution request names the file and stage. A stage is complete when its stated verification
command passes; its out-of-scope list is binding.

<!-- ===== SHARED AGENT CORE — end ===== -->

## Replication contract

`papers/` reproduces the results of the published papers, including the log-normal
stochastic volatility model with quadratic drift (IJTAF 2023, 26(8) 2450003), stochastic
volatility for the factor HJM framework (Review of Derivatives Research 2025, 28:12), and
cryptocurrency inverse options. Changes to pricers, transforms, or simulation must be
verified against these before being proposed.

## Release checklist

1. `version` in `pyproject.toml`
2. an entry in `CHANGELOG.md`: version, date, and the change classified as
   added / changed / fixed / removed, naming the public symbol that changed
3. the software BibTeX entry in `README.md` (if it pins a version)
4. `CITATION.cff` version, release date, and preferred-citation metadata

For an authorized publication: commit, tag that exact main-reachable commit as
`v<version>`, then build, verify and publish its artifacts. Frequent PyPI updates are
supported. A GitHub Release page is optional and created only when requested; it is not
required for a local build, pip installation or routine package publication. Development
versions on main may be ahead of PyPI. Do not publish or bump a version for unrelated work.

## Known issues

- `src/stochvolmodels/pricers/rough_logsv/` and `pricers/factor_hjm/` are experimental public
  module paths. Preserve compatibility, and do not refactor their numerical kernels unless asked.
- The legacy rough Gaussian quadrature compatibility function deliberately raises `ImportError`;
  `orthopy` and `quadpy` are not supported dependencies.
- Current Fourier pricers preserve their historical even-grid integration weights behind a private
  compatibility helper. Changing that numerical path requires separate baseline approval.
- The `rtol=1e-7` regression tolerance has roughly 7x headroom over the observed
  Linux-versus-Windows deviation.
