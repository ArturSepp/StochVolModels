# Structured-product index replication

This directory reproduces the USD structured-product study through **white paper revision 30**.
Use [the PowerShell launcher](replication/reproduce.ps1) from this directory on Windows x64.
The launcher checks the release, builds in a separate directory and stops on a failed comparison.
A Git checkout is sufficient for the source check. Numerical reproduction also needs the two private archives.

## Set up a second PC

1. Check out the matching commit and open `papers\sp_indices_backtest_2026` in PowerShell.
   Alternatively, expand `sp_indices_rev30_code.zip` to a short local path and open that directory.
   Both layouts have this file and `replication\reproduce.ps1` at the top level.
2. Obtain the following archives from the authorized study folder `replication\desktop_replay`.
   Keep them zipped, together, fully downloaded and access-controlled. Use **Always keep on this device**
   for OneDrive files. The inputs include provider histories, prior valuations, private model code,
   offline Windows wheels, prior exhibits and reference results. Keep them and all generated files out of Git.
3. Install `uv.exe` on PATH and run `uv python install 3.12` once. The tested base is uv-managed
   CPython 3.12.14 for Windows x64 under `%APPDATA%\uv\python\cpython-3.12-windows-x86_64-none`.
   The user must be able to create a directory in `C:\Python`. No repository environment is required.
   For a PC without internet access, prepare the interpreter and tools before disconnecting.
4. Set up the MOSEK license on this PC for MATF estimation. The locked environments
   include MOSEK 11.2.3 and Clarabel 0.11.1. For PDF checks, install the paper's TeX packages
   and put `pdflatex`, `pdftotext` and `pdftoppm` on PATH. The reference build used MiKTeX
   26.2 and Poppler 26.11.0 on Windows. Core runs without TeX or a live Bloomberg session.
5. Choose a private work directory outside the checkout, OneDrive, the input directory and
   `C:\Python`. Keep the absolute path including `\study` at 56 characters or fewer.
   Allow several GB of free space. Use a new work directory for each different release.

| Private file | Bytes | SHA-256 |
| --- | ---: | --- |
| `sp_indices_rev22.zip` | 1,000,836,962 | `3cbacd64108eaabbf3bd8ccabe09bf64693e90c7663d1f5cbbbd304911a2dbc5` |
| `sp_indices_rev30_extra.zip` | 31,430,116 | `fbd8170ca8f70b6e3c34c3017c737ba748d6579227e2125f1cccf01f2a3d4157` |

## Run the study

Start with the source check. Set `$inputs` to the directory containing **both** private ZIPs.
If script execution is restricted, use the organization's approved PowerShell policy.

```powershell
$inputs = 'D:\SP30-inputs'
$work = Join-Path $env:LOCALAPPDATA 'SP30'
$run = '.\replication\reproduce.ps1'
& $run -Mode Sources
& $run -Mode Verify -Private $inputs -Work $work
& $run -Mode Core -Private $inputs -Work $work
```

For the full numerical study and the paper, run the following command once.
It includes Core and runs the model fits and portfolio optimization.

```powershell
& $run -Mode All -Private $inputs -Work $work
```

| Mode | Scope |
| --- | --- |
| `Sources` | Hash and compile 265 release programs using the base interpreter. |
| `Verify` | Check the two archive digests and every materialized file. Populate `study` with 4,908 files, including the Git sources. |
| `Core` | Replay the ten funded accounts from archived marks, reconstruct the US autocall ladder, check benchmark tables and saved model results, rebuild stress and monthly portfolio results. |
| `Models` | Refit MATF, covered and rates diagnostics, bootstrap and fee analysis. Solve and validate the Classic USD Moderate frontiers. |
| `Paper` | Run the reporting checks with archived model results, regenerate selected figures, rebuild the monthly comparison and compile the paper. |
| `All` | Run the four clean profiles in sequence, including refitting, optimization and PDF verification. |
| `Reprice` | Optional, much longer regeneration of accrual marks, BRC issue coupons and position marks using archived calibrations and the qualified bridge wheel. Use `-Workers 4` to control parallelism. |

`All` starts the funded-account replay from saved instrument prices. Run `Reprice` separately
to test those prices and the associated ledgers. Its working files go under `$work\repricing`.
The monthly paper builder uses the preceding edition's TeX and unchanged exhibits, replaces
the full-history client comparison and checks the rendered revision against the reference.
Earlier studies and alternative specifications remain archived inputs. The procedure does
not refresh market quotes or rebuild historical calibration fits.

[The release manifest](replication/portable/release.json) pins the input archives and legacy source bytes.
[Preparation](replication/portable/prepare.py) verifies inputs before use. The
[profile driver](replication/portable/run.py) uses the local model snapshot and the four
wheel locks [bridge](replication/portable/bridge.txt), [fit](replication/portable/fit.txt),
[frontier](replication/portable/frontier.txt) and [report](replication/portable/report.txt).
Packages install offline with wheel hashes checked. A separate Rosaa checkout is unnecessary.
Only one replay can run at a time. Each profile creates and removes its own
`C:\Python\StochVolModelsCheck312` and refuses to reuse an existing environment there.

## Check the numbers

Look for `Verified <mode>. Results in ...` at the end of a computation.
Each execution creates a unique `run-*` directory under the work directory.
`prepared.json` records the release and each `*-environment.json` records packages, the lock
digest and the completed profile's verification status. Results below are relative to that run directory.

- [Funded accounts](replication/desktop_replay/rebuild.py) write `funded/daily.csv`,
  `funded/nav.csv` and `funded/verification.json`. Expect 37,490 main-case rows across
  the four BRCs and six accrual indices, and 119,968 rows across all conventions.
  The main case uses the estimated six-month Nikkei series, a 2% embedded issuance fee
  and Treasury-bill income on eligible cash. Estimate and reconstruction flags stay separate.
- [Autocall replay](editions/20261221_benchmarks/replay.py) uses a reconstructed futures-based
  underlying and 3% overhedge. Expect 5,773 closes from 9 January 2004 to 18 December 2026,
  1,198 issues, 1,131 redemptions and 468,058 position marks. `nav_all_11_common.csv`
  joins the ten funded accounts with the reconstructed autocall on 3,749 dates. Published benchmark series
  are comparators. See `benchmarks` for the SSPA and Solactive comparisons.
- [MATF](editions/20261221_long_only/fit.py) writes `annual_all_11.csv` with 242 rows
  for 11 indices, 11 annual estimates and two spans. Use 120 months as the main case
  and 60 months as sensitivity. The factor prior is global equity. Private equity exposure
  is zero and rates volatility exposure is nonpositive. The long-only BRC and autocall fits
  also constrain rates exposure to be nonnegative. [Classic](editions/20261221_long_only/frontier.py)
  uses the 11-factor Q3 assumptions, a shared 10% SP cap and 0%, 50% and 100% alpha
  admission. Check `models` for 945 grid solves and 21 native checks.
- [Section 3.2](editions/20261221_portfolio_monthly/history.py) writes daily NAVs,
  drawdowns, QIS statistics and trades in `monthly`. The common sample has 3,748
  closes from 29 October 2010 through 24 November 2026. Each alternative starts at
  80% in the 60/40 benchmark and 20% in the continuous 70% BRC or reconstructed
  autocall. Reset after the last common close of each completed month, with 192
  resets after inception and no additional trading charge. The two separate stress
  windows in `stress` keep their opening units.
- For `Paper` or `All`, open `monthly/paper/sp_indices_business_white_paper_20261221_rev30.pdf`.
  Compare the 64 rendered pages. PDF container timestamps can differ.

| Section 3.2 portfolio | Final NAV from 100 | Annual return | QIS excess Sharpe | Daily maximum drawdown |
| --- | ---: | ---: | ---: | ---: |
| 60/40 | 322.72 | 7.56% | 0.604 | −22.80% |
| 80% benchmark and 20% BRC | 324.02 | 7.59% | 0.610 | −23.89% |
| 80% benchmark and 20% autocall | 335.59 | 7.82% | 0.614 | −21.53% |

Use `monthly/daily_summary.csv` for daily drawdown and `monthly/qis_ra.csv` for
weekly risk-adjusted statistics. QIS uses 838 Wednesday observations for 837 weekly
returns. Sampling frequency changes maximum drawdown.

## Check the generic StochVolModels autocall pricer

The [comparison script](replication/portable/check_autocall.py) is an optional
source-checkout check added after revision 30. Run it with the current development
version of StochVolModels (2.21.0.dev18 or later), NumPy, SciPy, pandas and
`pandas_market_calendars`. Keep the frozen release wheels unchanged.

After running `Verify` above, use the following command from this directory in
the study's research environment. Set `$python` to the full interpreter path.
The command reads the verified inputs and rebuilds the historical reference
with the original paper engine. It compares each note with forward quadrature
in the library, then runs the same account using the new prices.

```powershell
& $python -B .\replication\portable\check_autocall.py --study "$work\study"
```

Expect 1,198 issue coupons, 468,058 dated positions and 5,773 account closes.
The model issue target is 98.50 per 100. The account books at par only after
the model check. The 18% volatility, 2% decrement and 3% overhedge follow
section 7 of the Solactive US Large Cap Laddered Autocall Series 1 guideline
dated 10 September 2026. The smoothing convention is our interpretation.
The 18 December composition is a separate comparison with published marks.

Use `--order 32` for a finer grid. If available, `--daily-notes` accepts the
original futures replay's private `daily_notes.csv.gz` and checks all marks by
date and note ID. This optional file is outside the two handoff archives.
Use `--output` with a new private JSON path to save aggregate errors.

## If verification stops

- On a hash mismatch, re-download both archives or restore the matching source files.
  Keep original line endings. Never replace a reference hash with the observed value.
- On a changed or unexpected study file, keep it for inspection and select a fresh `-Work` directory.
- If the temporary environment is occupied, finish the other run or inspect ownership before proceeding.
- If only PDF checks fail, compare the TeX package set, fonts and Poppler version with the reference PC.
  Check the per-profile receipts to distinguish a layout change from a numerical discrepancy.
- Keep third-party data and private dependencies within their permitted use. Store new results
  under a separate work directory and retain release inputs unchanged.
