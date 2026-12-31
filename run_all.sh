#!/usr/bin/env bash
#
# Reproduce every reported result.
#
#   ./run_all.sh                        run all stages
#   ./run_all.sh table2_treasury        run one stage (repeatable)
#   ./run_all.sh --list                 list stage names and exit
#   CASDATASETS=/path ./run_all.sh      point at the CASdatasets checkout
#
# Stages are named for what they produce in the paper, not for the file that
# produces them, so a failure names the table the reader would be missing.
# Every stage is independent: seeds live in the scripts, no stage consumes
# another's output, and any stage may be rerun alone.
#
# Exit status is 0 only if every requested stage succeeded.
#
# Outputs go to results/ (the runs of the revision).  The outputs behind the
# first submission are frozen in results_submitted/ and are never written.

set -uo pipefail

# ---------------------------------------------------------------- layout ----
# ROOT is the directory holding certproj/ (the experiment scripts import it as
# "..").  EXPDIR is the directory holding the exp*.py files.  Both are located
# rather than assumed, so this driver works whether it sits in ROOT or beside
# the scripts.  Override either by exporting ROOT= or EXPDIR=.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z "${ROOT:-}" ]]; then
  d="$HERE"
  while [[ "$d" != "/" ]]; do
    [[ -d "$d/certproj" ]] && { ROOT="$d"; break; }
    d="$(dirname "$d")"
  done
fi
[[ -n "${ROOT:-}" ]] || { echo "preflight: certproj/ not found in any parent of $HERE; set ROOT=" >&2; exit 2; }

PROBE="exp1_certified_fraction_table2.py"
if [[ -z "${EXPDIR:-}" ]]; then
  if [[ -f "$HERE/$PROBE" ]]; then
    EXPDIR="$HERE"
  else
    EXPDIR="$(dirname "$(find "$ROOT" -maxdepth 2 -name "$PROBE" -print -quit 2>/dev/null)")"
  fi
fi
[[ -n "${EXPDIR:-}" && -f "$EXPDIR/$PROBE" ]] || { echo "preflight: $PROBE not found under $ROOT; set EXPDIR=" >&2; exit 2; }

cd "$EXPDIR"
CASDATASETS="${CASDATASETS:-$ROOT/CASdatasets}"
RESULTS="$ROOT/results"
PY="${PYTHON:-python3}"
LOG="${LOG:-$RESULTS/run_all.log}"     # set LOG= to keep the log of a partial run apart
[[ "$LOG" = /* ]] || LOG="$ROOT/$LOG"   # a relative LOG is taken from ROOT, not from EXPDIR

# ---------------------------------------------------------------- stages ----
# name | script | extra arguments.  @CAS@ stands for "--casdatasets <path>" and
# is expanded as two properly quoted arguments, so paths with spaces work.
STAGES=(
  "table2_treasury|exp1_certified_fraction_table2.py|@CAS@"
  "table2_catastrophe|exp9_catastrophe_table2.py|@CAS@"
  "table3_selection_loop|exp10_selection_loop.py|@CAS@"
  "tableS6_sensitivity|exp4_sensitivity.py|@CAS@"
  "prop_tail_support|exp3_localisation_boundary.py|"
  "tableS3_threshold_sweep|exp7_threshold_sweep.py|"
  "tableS5_gamma_diagnostic|exp8_gamma_diagnostic.py|"
  "tableS4_wallclock|exp12_wallclock.py|"
  "rejected_refinements|exp11_rejected_refinements.py|"
  "second_moment|exp16_second_moment.py|@CAS@"
  "subspace_and_population|exp13_subspace_choice.py|"
  "w1_verification|exp14_w1_verification.py|"
  "wk_attainment|exp6_wk_attainment.py|"
  "sharpness_constants|check_sharpness_extremisers.py|"
  "wk_closed_forms|check_wk_closed_forms.py|"
  "figure_band|exp15_figure_band.py|"
  "kernel_checks|check_fast_kernels.py|@CAS@"
  "share_map|exp18_share_map.py|@CAS@"
  "factor_structure|exp19_factor_structure.py|@CAS@"
  "spectral_decay|exp20_spectral_decay.py|"
  "tableS6_sensitivity_1000|exp4_sensitivity.py|@CAS@ --reps 1000"
  "selection_tiered|exp21_selection_tiered.py|@CAS@"
  "regime_grid|exp22_regime_grid.py|"
  "stability_in_N|exp23_stability_in_N.py|@CAS@"
  "selection_tiered_large|exp21_selection_tiered.py|@CAS@ -N 1000000 -J 100000 --J1 10000 --ranks 1 2 3 --repeat 3 --batch 1 64 --perms 0 --datasets treasury4 catastrophe --out ../results/selection_tiered_large.json"
  "selection_near_ties|exp21_selection_tiered.py|@CAS@ -N 1000000 -J 20000 --J1 2000 --ranks 1 2 3 --repeat 3 --batch 64 --perms 0 --datasets treasury4 catastrophe --spread 1 0.1 0.03 0.01 0.001 --out ../results/selection_near_ties.json"
  "wasserstein_rules|exp25_wasserstein_rules.py|@CAS@"
  "endtoend_classification|exp24_endtoend_classification.py|@CAS@ -J 8192 --Jgrid 512 2048"
  "endtoend_classification_N1e7|exp24_endtoend_classification.py|@CAS@ -N 10000000 -J 512 --Jgrid 64 --repeat 2 --threads 32 --datasets treasury catastrophe --out ../results/endtoend_classification_N1e7.json"
  "portfolio_loop|exp26_portfolio_loop.py|@CAS@"
  "real_highdim_K5|exp27_real_highdim.py|--yields ../data_external/feds200628.csv --industries ../data_external/49_Industry_Portfolios_daily_CSV.zip -K 5 --threads 1 32 --out ../results/real_highdim_K5.json"
  "real_highdim_K125|exp27_real_highdim.py|--yields ../data_external/feds200628.csv --industries ../data_external/49_Industry_Portfolios_daily_CSV.zip -K 125 --threads 32 --out ../results/real_highdim_K125.json"
  "column_generation_check|exp28_column_generation.py|@CAS@ -N 2000 -J 200 --cells 64 --threads 1 --repeat 1 --alphas 0.99 0.95 0.9 --full-lp 1000000 --out ../results/column_generation_check.json"
  "column_generation|exp28_column_generation.py|@CAS@ --alphas 0.99 0.95"
  "column_generation_quotes|exp28_column_generation.py|@CAS@ --quotes --out ../results/column_generation_quotes.json"
  "bandwidth|exp30_bandwidth.py|@CAS@"
  "column_generation_d50|exp28_column_generation.py|@CAS@ -N 1000000 --synthetic 50 2 5 --alphas 0.99 0.95 --cells 128 512 --out ../results/column_generation_d50.json"
  "robust_oracle|exp31_robust_oracle.py|"
  "common_slope|exp32_common_slope.py|@CAS@"
  "column_generation_N1e6|exp28_column_generation.py|@CAS@ -N 1000000 --alphas 0.99 0.95 --out ../results/column_generation_N1e6.json"
  "projection_ablation|exp29_projection_ablation.py|@CAS@ --yields ../data_external/feds200628.csv --industries ../data_external/49_Industry_Portfolios_daily_CSV.zip"
)

# What each stage feeds, printed as a banner so the log maps onto the paper.
declare -A CAPTION=(
  [portfolio_loop]="revision: a book built in 20 steps, exact against screened selection (long)"
  [real_highdim_K5]="revision: 30 yields and 49 industry portfolios, five pieces (long)"
  [real_highdim_K125]="revision: the same with 125 pieces"
  [column_generation_check]="revision: column generation against the linear program with every column"
  [column_generation]="revision: column generation, exact against screened pricing, N = 10^5"
  [column_generation_quotes]="revision: time of forming the quotes of the column-generation problem"
  [bandwidth]="revision: Treasury catalogue at half, once and twice the bandwidth (long)"
  [column_generation_d50]="revision: column generation on a synthetic catalogue with 50 factors, cells with and without projection (long)"
  [robust_oracle]="revision: the second-order robust interval against a reference value from an independent convex solver"
  [common_slope]="revision: candidates of the main table whose pieces share one discarded slope"
  [column_generation_N1e6]="revision: the same at N = 10^6 (long)"
  [projection_ablation]="revision: cell bounds with and without projection (long)"
  [stability_in_N]="revision: certified share and band fraction measured at N = 4x10^4 to 10^7 (long)"
  [regime_grid]="revision: regime table over K, d and the factor spectrum, every time one end-to-end call (long)"
  [selection_tiered]="revision: selection of a minimiser, design of Table 2, every time one end-to-end call"
  [selection_tiered_large]="revision: the same with 100,000 candidates at N = 10^6 (10,000 on one thread) (long)"
  [selection_near_ties]="revision: selection when the risks are drawn together towards the minimum, N = 10^6 (long)"
  [wasserstein_rules]="revision: certified shares of the robust rules of orders one and two, width of the undecided strip"
  [endtoend_classification]="revision: threshold classification at N = 10^6, exact / pass / tiered, every time one end-to-end call (long)"
  [endtoend_classification_N1e7]="revision: the same at N = 10^7, 32 threads (long)"
  [table2_treasury]="main text, Table 2 (Treasury block)"
  [table2_catastrophe]="main text, Table 2 (catastrophe block)"
  [table3_selection_loop]="main text, Table 3"
  [tableS6_sensitivity]="supplement, Table S.6"
  [prop_tail_support]="main text, tail supports of Proposition 5.5"
  [tableS3_threshold_sweep]="supplement, Table S.3"
  [tableS5_gamma_diagnostic]="supplement, Table S.5"
  [tableS4_wallclock]="supplement, Table S.4 (wall-clock)"
  [rejected_refinements]="main text, section 8, refinements (1) and (3)"
  [second_moment]="main text, section 8, refinement (2)  [RECONSTRUCTED]"
  [subspace_and_population]="supplement, Table S.9; main text, Remarks 6.2 and 6.4"
  [w1_verification]="supplement S.5, W_1 closed form, invariance, lift lemma"
  [wk_attainment]="supplement S.5, attainment of the W_k constant"
  [sharpness_constants]="supplement, Table S.2 (sharpness constants)"
  [wk_closed_forms]="supplement S.2.15, W_k closed forms"
  [figure_band]="main text, Figure 1 (certified band)"
  [kernel_checks]="revision: compiled kernels and cell bounds against the NumPy reference"
  [share_map]="revision: certified share by measure, threshold and rank; corrected band column; gamma-diagnostic on real data"
  [factor_structure]="revision: factor structure of every catalogue"
  [spectral_decay]="revision: certified share against spectral decay and dimension"
  [tableS6_sensitivity_1000]="revision: supplement Table S.6 with 1,000 resamples (long)"
)

stage_names() { for s in "${STAGES[@]}"; do echo "${s%%|*}"; done; }

if [[ "${1:-}" == "--list" ]]; then
  for s in "${STAGES[@]}"; do
    n="${s%%|*}"; printf '  %-26s %s\n' "$n" "${CAPTION[$n]:-}"
  done
  exit 0
fi

# ------------------------------------------------------------- preflight ----
fail() { echo "preflight: $*" >&2; exit 2; }

command -v "$PY" >/dev/null || fail "$PY not found (set PYTHON=...)"
[[ -d "$ROOT/certproj" ]] || fail "certproj package not found at $ROOT/certproj"
mkdir -p "$RESULTS" || fail "cannot create $RESULTS"

# Version and commit are asserted by the library, not guessed here; a mismatch
# between the installed package and the pinned version must stop the run rather
# than silently produce numbers that do not correspond to any released code.
# certproj.assert_version() is the real gate: it fails when the installed
# library is not the pinned REQUIRED_VERSION.  The commit is a label from
# certproj.git_commit(), which returns "unknown" outside a checkout.
VERSION_LINE="$(ROOT="$ROOT" "$PY" -c '
import os, sys
sys.path.insert(0, os.environ["ROOT"])
import certproj
certproj.assert_version()
print(certproj.__version__)
print(certproj.git_commit())
print(certproj.git_dirty())
' 2>&1)" || fail "certproj import or version assertion failed:
$VERSION_LINE"

CERT_VERSION="$(sed -n 1p <<<"$VERSION_LINE")"
CERT_COMMIT="$(sed -n 2p <<<"$VERSION_LINE")"
[[ "$CERT_COMMIT" == "unknown" ]] && CERT_COMMIT=""
CERT_COMMIT="${CERT_COMMIT:0:7}"
# A run from uncommitted code is not a reproducible one; say so in the header.
# Only code counts (certproj/, experiments/, run_all.sh, untracked files
# included); the outputs under results/ are rewritten by every run.
[[ -n "$CERT_COMMIT" && "$(sed -n 3p <<<"$VERSION_LINE")" != "False" ]] && CERT_COMMIT="$CERT_COMMIT-dirty"
VERSION_LINE="certproj $CERT_VERSION${CERT_COMMIT:+ @ $CERT_COMMIT}"

# CASdatasets is needed only by the four real-data stages; check it if any of
# them are in the requested set.
NEEDS_CAS=0
REQUESTED=("$@")
[[ ${#REQUESTED[@]} -eq 0 ]] && mapfile -t REQUESTED < <(stage_names)
for name in "${REQUESTED[@]}"; do
  for s in "${STAGES[@]}"; do
    [[ "${s%%|*}" == "$name" ]] || continue
    [[ "${s##*|}" == *@CAS@* ]] && NEEDS_CAS=1
  done
done
if [[ $NEEDS_CAS -eq 1 ]]; then
  [[ -d "$CASDATASETS" ]] || fail "CASdatasets not found at $CASDATASETS
set CASDATASETS=/path/to/CASdatasets, or run only the synthetic stages"
  # data.py reads "$CASDATASETS/data/<name>.rda"; check exactly that path.
  for f in FedYieldCurve auscathist; do
    [[ -f "$CASDATASETS/data/$f.rda" ]] \
      || fail "$CASDATASETS/data/$f.rda not found
CASDATASETS must point at the CASdatasets checkout itself (the directory
containing data/), not at its data/ subdirectory"
  done
fi

# Reject unknown stage names before doing any work.
for name in "${REQUESTED[@]}"; do
  stage_names | grep -qx "$name" \
    || fail "unknown stage '$name' (see ./run_all.sh --list)"
done

# ------------------------------------------------------------------ run ----
{
  echo "$VERSION_LINE"
  echo "started  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "python   $("$PY" --version 2>&1)"
  [[ $NEEDS_CAS -eq 1 ]] && echo "CASdatasets: $CASDATASETS"
  echo "root     $ROOT"
  echo "scripts  $EXPDIR"
  echo "results  $RESULTS"
  echo
} | tee "$LOG"

PASSED=(); FAILED=()
START=$SECONDS
for name in "${REQUESTED[@]}"; do
  for s in "${STAGES[@]}"; do
    [[ "${s%%|*}" == "$name" ]] || continue
    rest="${s#*|}"; script="${rest%%|*}"; args="${rest#*|}"
    [[ -f "$script" ]] || { echo "=== $name: MISSING $script" | tee -a "$LOG"
                            FAILED+=("$name"); continue; }
    printf '=== %-26s %s\n' "$name" "${CAPTION[$name]:-}" | tee -a "$LOG"
    t0=$SECONDS
    argv=()
    for tok in $args; do
      if [[ "$tok" == "@CAS@" ]]; then argv+=(--casdatasets "$CASDATASETS"); else argv+=("$tok"); fi
    done
    if PYTHONUNBUFFERED=1 "$PY" "$script" "${argv[@]}" 2>&1 | tee "$RESULTS/$name.txt" | tee -a "$LOG"; then
      PASSED+=("$name")
    else
      FAILED+=("$name")                       # pipefail propagates the status
      echo "--- $name FAILED" | tee -a "$LOG"
    fi
    echo "    ($((SECONDS - t0))s)" | tee -a "$LOG"
  done
done

{
  echo
  echo "finished $(date -u +%Y-%m-%dT%H:%M:%SZ) in $((SECONDS - START))s"
  echo "passed   ${#PASSED[@]}/${#REQUESTED[@]}"
  if [[ ${#FAILED[@]} -gt 0 ]]; then
    printf 'FAILED   %s\n' "${FAILED[*]}"
  fi
} | tee -a "$LOG"

[[ ${#FAILED[@]} -eq 0 ]]
