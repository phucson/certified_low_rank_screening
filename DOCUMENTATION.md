# Code Documentation — Certified Dimension Reduction for Spectral Risk Measures

Reference implementation for *Certified Dimension Reduction for Spectral Risk
Measures of Max-Affine Exposures* (Nguyen, Vu & Dang).

---

## Table of Contents

1. [Overview](#overview)
2. [Repository layout](#repository-layout)
3. [Package `certproj`](#package-certproj)
   - [spectral.py](#certprojspectralpy)
   - [certificate.py](#certprojcertificatepy)
   - [data.py](#certprojdatapy)
   - [populations.py](#certprojpopulationspy)
4. [Experiments](#experiments)
5. [Running the experiments](#running-the-experiments)
6. [Data requirements](#data-requirements)
7. [Dependencies](#dependencies)

---

## Overview

The library projects a `d`-dimensional scenario factor onto a rank-`r` subspace
and returns a **deterministic two-sided certificate** on the resulting
approximation error in any spectral risk measure.

**Cost.** The half-width `γ_j C^e` of a candidate costs `O(K d)` and touches
no scenario data after the one-time projection. Its centre `ρ(P̃_j)` does:
the surrogate is evaluated on every scenario, `O(N K r)` against `O(N K d)`
for the exact value. So the pass-based screen saves at most a factor `d/r` in
operations for every candidate, certified or not, and against a compiled
exact pass it is slower in most measured configurations. The time gain comes
from the scenario-free cell bounds (`certproj.cells`), which certify a
candidate without touching the scenarios. `certproj.cost` holds the operation
count (`speedup_pass`); the measured ratios are in
`results/tiered_wallclock*.txt`.

**Correctness guarantee.** The certified bracket is never violated regardless of
how the catalogue was obtained (simulated, bootstrapped, resampled). Misspecification
degrades the certified fraction, never correctness.

### Mathematical objects

| Symbol | Meaning |
|--------|---------|
| `F` | N × d scenario catalogue |
| `U` | d × r orthonormal subspace matrix |
| `P_j(F) = max_t(a_jt + b_jt' F)` | Max-affine loss for candidate j |
| `Ptil_j` | Surrogate loss evaluated in the retained subspace |
| `gamma_j(U)` | Orthogonal slope radius: `max_t ‖Π_U⊥ b_jt‖` |
| `e` | Residual: component of `F - mu` orthogonal to `U` |
| `C^e_sigma` | Candidate-independent constant `rho_sigma(‖e‖)` |
| `h_j` | Certified half-width: `gamma_j * C^e_sigma` |

**Certified bracket:**
```
|rho(P_j) - rho(Ptil_j)| <= gamma_j(U) * rho_sigma(||e||)
```

**Wasserstein-robust bracket:**
```
|R^rho(P_j) - R^rho(Ptil_j)| <= gamma_j(U) * (rho_sigma(||e||) + radius * iota)
```

---

## Repository layout

```
certproj/
  spectral.py       Spectral risk measures: distortions, weights, rho, iota,
                    L^p norms, effective tail support
  certificate.py    Projection, bracket, robust_bracket, tight_envelope,
                    certified_band, screen
  cells.py          Scenario-free cell bounds (CellTier, box_partition)
  fast.py           Compiled (Numba) exact evaluators and batched bounds
  cost.py           Operation count of the pass-based screen (speedup_pass)
  provenance.py     assert_version, git_commit, git_dirty, dump
  data.py           Loaders for FedYieldCurve and auscathist catalogues
  populations.py    Bond-book and treaty candidate generators
experiments/        One script per table or check; `./run_all.sh --list`
                    prints every stage with the table it feeds
results/            Output files written by the experiments
run_all.sh          Runs the stages; the log header names the version and the
                    commit, with `-dirty` when the code differs from it
requirements.txt    Python dependencies
```

---

## Package `certproj`

### `certproj/spectral.py`

Spectral (distortion) risk measures on empirical laws. A spectral risk measure
is fully determined by its concave distortion `g : [0,1] → [0,1]` of the
survival function. On an equally-weighted empirical law with `N` atoms:

```
rho_sigma(X) = sum_i w_i X_(i),   X_(1) <= ... <= X_(N)
w_i = g((N-i+1)/N) - g((N-i)/N)
```

#### Distortion functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `tvar(alpha)` | `float → callable` | Tail Value-at-Risk. Spectrum vanishes on `[0, alpha)`. |
| `dual_power(nu)` | `float → callable` | `g(s) = 1 - (1-s)^nu`. Spectrum `nu u^(nu-1)`. |
| `proportional_hazard(gamma)` | `float → callable` | `g(s) = s^(1/gamma)`. `iota = ∞`. |
| `wang(lam)` | `float → callable` | `g(s) = Φ(Φ⁻¹(s) + λ)`. `iota = ∞`. |

#### Pre-built family catalogue

```python
FAMILIES = {
    "TVaR(0.95)": tvar(0.95),
    "TVaR(0.99)": tvar(0.99),
    "dual-power 2": dual_power(2.0),
    "dual-power 6": dual_power(6.0),
    "PH 1.5":       proportional_hazard(1.5),
    "PH 3":         proportional_hazard(3.0),
    "Wang 0.5":     wang(0.5),
}
```

#### Functions

**`weights(n, g) → np.ndarray`**
Returns order-statistic weights `w_1 … w_n` (ascending order, sums to 1).

**`rho(x, w) → float`**
Spectral risk measure of sample `x` given precomputed weights. Works for
signed `x`; the order-statistic form handles the negative part.

**`spectrum(g, n) → np.ndarray`**
Risk spectrum `phi_sigma` on an equal-mass grid of `n` cells.

**`iota(g, n=200_000) → float`**
Tail-weight functional `iota(sigma) = ‖phi‖_∞ = g'(0+)`. Returns a finite
grid estimate; diverges (grows with `n`) for PH (`gamma > 1`) and Wang.

**`lp_norm(g, p, n=200_000, exact=True, closed=True) → float`**
`‖phi_sigma‖_p`, the `W_k` inflation constant with `p = k/(k-1)`.
A distortion built by `tvar`, `dual_power`, `proportional_hazard` or `wang`
carries its closed form (`g.lp_closed(p)`), which is returned. For any other
concave distortion, or with `closed=False`, the integral is taken decade by
decade on `[1e-15, 1]` by adaptive quadrature and the remainder near zero is
extrapolated; against the closed forms the relative error is below `2e-7`.
The numerical value is an approximation, not a certified bound. Returns
`+inf` when the integral diverges (PH at `k ≤ gamma`).

Closed forms:
- TVaR(α): `(1-α)^(-1/k)`
- dual-power ν: `ν · ((k-1)/(kν-1))^((k-1)/k)`
- PH γ: `γ^-1 · (Γ(k-1)/(k-γ))^((k-1)/k)` for `k > γ`, else `+inf`
- Wang λ: `exp(λ²/(2(k-1)))`

**`effective_tail_support(g, n=200_000, eta=0.99) → float`**
`s_eta(sigma)`: smallest upper-tail fraction carrying weight ≥ `eta`.

**`tail_count(n, alpha) → int`**
Number of order statistics TVaR(α) touches on `n` equal atoms:
`ceil((1-α)n)` in exact rational arithmetic, with `α` read as the decimal
its float prints as (`(1-0.99)·40000` is `400.00000000000034` in floating
point, whose plain ceiling is 401; here it is 400). No tolerance is applied
(since 1.4.0): `tail_count(10, 0.899999999999)` is 2, with a boundary weight
of `1e-11`. `tail_split(n, alpha)` returns the count and the tail mass
`(1-α)n`; `tail_fraction(alpha)` returns `1-α`. Use the count for the `m`
argument of `certified_band`.
Small values indicate that the certified band / banded fallback will be
inexpensive. Degenerates (approaches 1) for full-support distortions.

---

### `certproj/certificate.py`

Core objects for the certified projection.

#### `Candidate`

```python
@dataclass(frozen=True)
class Candidate:
    a: np.ndarray   # intercepts, shape (K,)
    b: np.ndarray   # slopes,     shape (K, d)
```

A max-affine exposure `P_j(F) = max_t(a_jt + b_jt' F)`.

| Method | Cost | Description |
|--------|------|-------------|
| `evaluate(F)` | O(N K d) | True losses at every scenario — the baseline being avoided |
| `lipschitz()` | O(K d) | Global Lipschitz constant `max_t ‖b_jt‖` |
| `.K` | — | Number of affine pieces |

#### `Projection`

Rank-`r` projection data shared across the whole candidate population.
Computed once per catalogue and subspace.

```python
proj = Projection(F, r)          # default: PCA of the covariance of F (U_F rule)
proj = Projection(F, r, U=U)     # custom subspace matrix U (d × r, orthonormal)
```

**Attributes:**

| Attribute | Shape | Description |
|-----------|-------|-------------|
| `F` | (N, d) | Original scenario catalogue |
| `mu` | (d,) | Sample mean of F |
| `U` | (d, r) | Retained subspace (column-orthonormal) |
| `z` | (N, r) | Retained coordinates `(F - mu) @ U` |
| `E` | (N, d) | Residual `(F - mu) - z @ U.T` |
| `enorm` | (N,) | Per-scenario residual norm `‖e_i‖` |
| `N` | int | Number of scenarios |
| `r` | int | Subspace rank |

**Methods:**

| Method | Cost | Description |
|--------|------|-------------|
| `constant(g)` | O(N log N) | `C^e_sigma = rho_sigma(‖e‖)`. Candidate-independent; call once per measure. |
| `gamma(c)` | O(K d) | Orthogonal slope radius `gamma_j(U)`. No catalogue access. |
| `surrogate(c)` | O(N K r) | Surrogate losses `Ptil_j` at every scenario. |
| `surrogate_lipschitz(c)` | O(K r) | Lipschitz constant of the surrogate. |

#### Certificate functions

**`bracket(proj, c, g) → float`**
Nominal certified half-width `gamma_j(U) * C^e_sigma(U)`.

**`robust_bracket(proj, c, g, radius, iota_val) → float`**
Wasserstein-robust half-width `gamma_j * (C^e + radius * iota)`.
For a `W_k` ball with `k > 1`, pass `lp_norm(g, k/(k-1))` as `iota_val`.

**`tight_envelope(proj, c, g) → (float, np.ndarray)`**
Tight-envelope certificate. Uses `D_j(F_i) = max_t |(Π_U⊥ b_jt)' e_i|`
(the first bound of the pointwise sandwich, before Cauchy-Schwarz).
Returns `(rho_sigma(D_j), D_j)`. Cost `O(N K (d-r))`.

**`certified_band(surrogate, delta, m) → np.ndarray`**
Boolean mask of `B_j = {i : Ptil_ji + delta_ji >= tau_j}`, where `tau_j`
is the `m`-th largest of `Ptil_ji - delta_ji`. `B_j` provably contains
the true tail set. `m = ceil((1-alpha) N)` for TVaR(alpha).

```python
# delta is the per-scenario half-width: gamma_j * enorm
B = certified_band(proj.surrogate(c), proj.gamma(c) * proj.enorm, m)
```

**`screen(surrogate_value, half_width, threshold, rel=GUARD_REL) → str`**
Certified accept/reject screening rule. Returns one of:
- `"below"`: surrogate + half_width < threshold − margin
- `"above"`: surrogate − half_width > threshold + margin
- `"undecided"`: otherwise; resolve by exact evaluation on the certified band

`margin = guard(surrogate_value, half_width, threshold)`, that is
`1e-9 · (1 + largest magnitude)`. The label is exact in real arithmetic. In
double precision it is issued only with the margin to spare; the package does
not enclose rounding errors and makes no claim beyond that convention.

---

### `certproj/data.py`

Loaders for the two public catalogues from the `CASdatasets` R package.

**Constants:**

```python
MATURITIES = ["R_3M", "R_6M", "R_1Y", "R_2Y", "R_3Y", "R_5Y", "R_7Y", "R_10Y"]
KEY_RATE_DURATIONS = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0])
PERILS = ["Storm", "Cyclone", "Hailstorm", "Bushfire", "Flood"]
```

**`yield_changes(casdatasets_dir) → np.ndarray`**
371 monthly first-differences of US Treasury constant-maturity yields across
8 maturities. Shape `(370, 8)` after differencing and NaN removal.

**`block_bootstrap(x, n, seed, block=6) → np.ndarray`**
Centred moving-block bootstrap preserving short-range dependence. Returns
`n` rows, mean-centred. Used in `exp1` to construct the scenario catalogue.

**`smoothed_block_bootstrap(x, n, seed, block=6, h=None) → np.ndarray`**
Block bootstrap smoothed with a Gaussian kernel and variance-corrected: each
row is a resampled observation plus `N(0, h²S)` noise, divided by `√(1+h²)`,
where `S` is the sample covariance. Rows are distinct with probability one and
the covariance (hence every principal subspace) of the data is preserved.
`h=None` uses `silverman_bandwidth`. For a given seed the resampled
observations are the ones `block_bootstrap` returns. Added in the revision
because `block_bootstrap` yields only 371 distinct rows at every `n`.

**`treasury_catalogue(casdatasets_dir, n, seed, generator="smoothed", h=None) → np.ndarray`**
The Treasury catalogue used by `exp1`, `exp10` and `exp16`. `generator="block"`
reproduces the first submission. The smoothed generator asserts that at least
99.9% of the rows are distinct.

**`count_distinct_rows(F)`, `assert_distinct_rows(F, min_fraction=0.999)`**
Guard against resampled catalogues with few distinct rows.

**`annual_peril_aggregates(casdatasets_dir) → np.ndarray`**
48 × 5 array of annual aggregate normalised losses by peril (AUD 2014),
covering 1967–2014. Used in `exp4` for the dependence-fit bootstrap.

---

### `certproj/populations.py`

Generators for the two candidate populations used in the experiments.

**`bond_books(n_candidates, m, K, seed, d=8, live_prob=0.75) → list[Candidate]`**

Bond books holding `m` of `d` maturities, with `K` embedded-floor regimes.
Slopes are key-rate duration vectors supported on the held maturities.
Each candidate picks `m` maturities at random, assigns exponential weights,
and randomly drops positions across regimes with probability `1 - live_prob`.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_candidates` | — | Number of candidates |
| `m` | — | Number of maturities held |
| `K` | — | Number of affine pieces (regimes) |
| `seed` | — | RNG seed |
| `d` | 8 | Factor dimension (matches FedYieldCurve) |
| `live_prob` | 0.75 | Probability a position survives in each regime |

**`treaties(n_candidates, K, seed, d=5, live_prob=0.7) → list[Candidate]`**

Excess-of-loss treaties over peril subsets with quota shares. Each candidate
covers a random subset of `d=5` perils with uniform quota shares in `[0.3, 1]`
and randomly drops perils per regime.

---

## Experiments

Each script in `experiments/` corresponds to one result in the paper.
All random draws are seeded via `numpy.random.default_rng`; seeds are
command-line arguments with the paper's values as defaults.

### `exp1_rank_ladder.py` → `results/table1.txt`, `results/table1_treasury.json`

**Paper result:** Table 1 (main text) — rank ladder.

Builds a moving-block bootstrap catalogue from `FedYieldCurve` (N=40 000).
For each combination of books-held `m ∈ {4, 8}` and rank `r ∈ {1,2,3,4}`:

- computes the certified fraction `f` (fraction screened without exact eval),
- median band fraction `beta` (fraction of scenarios in the certified band),
- median tightness (ratio of actual error to certified half-width),
- variance captured by the rank-`r` subspace.

**Correctness assertions (run on every execution):**
- The certified bracket is never violated (`BRACKET VIOLATED` aborts the run).
- The certified band contains the true top-`m` tail set on every candidate.

```
python exp1_rank_ladder.py --casdatasets /path/to/CASdatasets [-N 40000] [-B 400] [--seed 1]
```

### `exp2_sharpness.py` → `results/table5.txt`

**Paper result:** Table S.2 (supplementary) — sharpness constant `R*_sigma`.

Verifies `R*_sigma = sup{rho(e)/rho(|e|) : E[e]=0}` for three families:
- TVaR: attains 1 exactly (symmetric two-point distribution).
- Dual-power: attains `max(1/2, 1-2^(1-nu))` (symmetric + diluted distributions).
- PH: approaches 1 as the tail-mass fraction vanishes.

No command-line arguments.

### `exp3_localisation_boundary.py` → `results/prop58.txt`

**Paper result:** Localisation-boundary proposition, §5.2.

Prints `s_0.99(sigma)` — the effective tail support — for each family in
`FAMILIES`. Small values confirm that localisation (the banded fallback) is
cheap; the result for PH and Wang near 1 confirms it is expensive there.

No command-line arguments.

### `exp4_sensitivity.py` → `results/table4.txt`

**Paper result:** Table S.6 (supplementary) — bootstrap sensitivity.

Fits a zero-inflated lognormal marginal / Gaussian copula model to the 48
annual catastrophe aggregates, then bootstraps the *fitting step* 60 times
(resample year-rows, refit, regenerate catalogue). Reports, across replicates
and ranks `r ∈ {1,2,3,4}`:
- certified fraction `f`: mean, s.d., 5th/95th percentiles, minimum.
- band fraction `beta`: 5th/95th percentile range.
- total bracket violations (expected: 0).

```
python exp4_sensitivity.py --casdatasets /path/to/CASdatasets [-N 20000] [-B 200] [--reps 60]
```

### `exp5_wk_constants.py` → `results/cor410.txt`

**Paper result:** Corollary on finite robust capital, §4.1.

Checks the four closed-form `W_k` inflation constants `‖phi‖_{k/(k-1)}`
against adaptive quadrature for `k ∈ {2, 3, 4}`:
- TVaR, dual-power 6, PH 3, Wang 0.5.
- PH 3 is reported as `inf` for `k ≤ 3` (integral diverges), matching
  the closed form.

No command-line arguments.

---

## Running the experiments

From the repository root:

```bash
# All experiments at once (writes to results/)
bash run_all.sh /path/to/CASdatasets

# Individual experiments (from experiments/)
cd experiments
python exp1_rank_ladder.py --casdatasets /path/to/CASdatasets
python exp2_sharpness.py
python exp3_localisation_boundary.py
python exp4_sensitivity.py --casdatasets /path/to/CASdatasets
python exp5_wk_constants.py
```

Pass an **absolute path** to `run_all.sh` because the script `cd`s into
`experiments/` before running each script, making relative paths invalid.

---

## Data requirements

The `CASdatasets` R package must be cloned separately (≈530 MB):

```bash
git clone --depth 1 https://github.com/dutangc/CASdatasets.git
```

Files used:

| File | Used by | Content |
|------|---------|---------|
| `data/FedYieldCurve.rda` | exp1, exp4 | Monthly US Treasury yields, 8 maturities |
| `data/auscathist.rda` | exp4 | Australian catastrophe losses, 1967–2014 |

---

## Dependencies

```
numpy
scipy
pyreadr      # reads .rda files from CASdatasets
pandas       # used internally by pyreadr / auscathist loader
```

Install with:

```bash
pip install -r requirements.txt
pip install pyreadr   # if not already included
```


---

## Added in the revision: `certproj.cells` and `certproj.fast`

### `certproj.cells` — scenario-free cell bounds

**`box_partition(z, M, a=0.5) → labels`**
Greedy box partition of the retained coordinates into at most `M` cells,
splitting the cell with the largest (box diameter) × (count)^a at the midpoint
of its longest side. Refines tail cells faster than an equal-mass partition.

**`CellTier(proj, M, max_gb=4.0)`**
Cell statistics for one projection: cell masses, cell means `Fbar` in R^d,
centroids `zbar` in R^r, box vertices `V` with scenario-averaged multilinear
weights `W`. Built once per catalogue; per candidate no scenario is touched.
Each cell has `2^r` vertices, so memory grows as `M · 2^r · (r+1)`; the
constructor raises `ValueError` when `vertex_memory_gb(M, r)` exceeds
`max_gb`, before allocating anything. For measures other than TVaR,
`bounds` sorts the atoms of several candidates at once; the number sorted
together is reduced so that these working arrays also stay inside `max_gb`.

- `lower(c, g)`: spectral risk of the exact loss at the cell means (lower
  bound, no residual term).
- `upper_quantised(c, g)`: surrogate at the centroids + γ C^e + L̃ C^q.
- `upper_vertex(c, g)`: surrogate on the box vertices + γ C^e.
- `bounds(cands, g, alpha=None, upper="vertex"|"quantised"|"best")`: both
  sides for a whole population; compiled when Numba is installed. Pass
  `alpha` for TVaR to use weighted selection instead of a sort.
- `constants(g)`: `(C^e, C^q)`, cached per distortion object (not cached if
  the object cannot be hashed).

**`rho_atoms(v, p, g)`**
Spectral risk of a discrete law with atoms `v` and masses `p`.

### `certproj.fast` — compiled evaluators (optional, needs Numba)

`exact_tvar_all(Ft, A, B, alpha)`, `exact_spectral_all(Ft, A, B, w)`: exact
risk of every candidate; the strong baseline for all timings.
`tvar_atoms_all`, `sorted_atoms_all`: the kernels behind `CellTier.bounds`
(masses nonnegative and summing to one; atoms of zero mass are allowed).
`stack(cands)` gives the `(A, B)` arrays; `set_threads(n)` sets the thread
count. `Ft` is `F.T`, C-contiguous.

### New scripts in `experiments/`

- `check_fast_kernels.py`: compiled kernels against the NumPy reference, bound
  validity on three catalogues and five measures, two controls that must fail.
  Prints only.
- `exp17_tiered_wallclock.py`: stage-wise time model of threshold labelling
  by four routes. Its stages are timed apart and added, and one-thread stages
  are scaled from a sample, so its figures are estimates, not measured
  end-to-end times. Superseded for TVaR by `exp24_endtoend_classification.py`
  (see "Added on 16 December 2026"); kept for the full-support measures.
  Writes `results/tiered_wallclock.json`.

### Added on 15 December 2026 (second batch)

- `certproj.fast.box_partition`, `cell_sums`, `cell_weights`: compiled preprocessing of the cell bounds. `cells.box_partition(z, M, a, compiled=None)` and `CellTier(..., compiled=None)` use them when Numba is present; `compiled=False` is the NumPy reference. Cells are numbered by first appearance in row order, so both paths give identical arrays (checked bit for bit by `check_fast_kernels.py`, K4).
- `experiments/exp17_tiered_wallclock.py`: options `--measures` (names in `FAMILIES`, underscore for space) and `--datasets`; the partition and cell statistics are timed as a median.
- `experiments/exp18_share_map.py`: certified share on the Table 2 populations by measure (six), threshold quantile (nine) and rank (four), for the bracket and for the cell bounds; band fraction as median, mean and mean over unresolved candidates; gamma-diagnostic with pilots of 10, 30, 100.
- `experiments/exp19_factor_structure.py`: dimension, variance shares, effective ranks, residual constant ratio and tail index per catalogue.
- `experiments/exp20_spectral_decay.py`: certified share against power-law spectral decay (exponent 4 to 0.5), dimension (20, 50, 200) and rank, for a sparse and a diversified population.
- `run_all.sh`: stages `share_map`, `factor_structure`, `spectral_decay`, `tableS6_sensitivity_1000`, `tiered_wallclock_N4e4`, `_N1e5`, `_N1e7`, `tiered_wallclock_measures`; `LOG=` keeps the log of a partial run apart from `results/run_all.log`.

### Added on 16 December 2026 (versions 1.4.0 to 1.4.2, after the independent audit)

Input validation and exact tail arithmetic.

- `Projection(F, r, U=None)` refuses a supplied `U` that is not `(d, r)`, finite and orthonormal to `1e-10` (the bracket is false for a basis that is not orthonormal), a rank outside `1..d`, a catalogue that is not a finite 2-D array, and a principal subspace from fewer than two scenarios. `Candidate` checks shapes and finiteness.
- `spectral.tail_split`, `tail_fraction`, `tail_count`: exact rational arithmetic on the decimal level, no tolerance. `weights(n, g)` uses them when `g` was built by `tvar`, which now records its level in `g.alpha`.
- `tvar` (0 ≤ α < 1), `dual_power` (ν ≥ 1), `proportional_hazard` (γ ≥ 1) and `wang` (λ ≥ 0) refuse parameters outside the coherent range; `wang` returns exactly 0 and 1 at the end points.
- `certificate.guard(*values, rel=1e-9)`: the one margin used by every decision of the package and by its checks.

Cell bounds.

- `CellMeanTier(proj, M)`: the lower (cell-mean) bound only, from masses and full-space cell means; no boxes, vertices or constants. `lower(cands, g)`, `lower_stacked(A, B, g, alpha)`.
- `CellTier.bounds_stacked(A, B, g, alpha, upper)`: the compiled bounds on stacked coefficients; with `upper=None` no slope is projected and no constant is evaluated.
- Cell labels may be any integers (renumbered to the occupied cells); a wrong length, non-integer labels or `M < 1` are refused. The compiled TVaR path checks `g.alpha` against the level passed.

End-to-end procedures: `certproj.screening`. None of them is given, or computes, the exact risk of a candidate it does not have to evaluate.

- `prepare(F, alpha, r=None, cells=None, upper=True) → Prepared`: everything done once per catalogue (transposed catalogue; with `r` the projection, retained coordinates and constant; with `cells` the partition and cell statistics, or only the cell means when `upper=False`).
- `classify_exact(P, A, B, tau)`, `classify_pass(P, A, B, tau)`, `classify_tiered(P, A, B, tau)` → `(labels, info)`: labels −1 / +1 against the threshold, 0 when the exact value is within the margin of it. `classify_pass`: coefficient projection, surrogate pass, bracket, then exact evaluation on the certified band of the candidates left. `classify_tiered`: cell bounds first.
- `classify_cells(P, A, B, tau)` (1.4.2): cell bounds first, then plain exact evaluation of what they leave open. Faster than `classify_tiered` when a surrogate pass costs about as much as an exact evaluation (small `d`).
- `select_exact(P, A, B)`, `select_bracket(P, A, B, batch=64)`, `select_cells(P, A, B, batch=64)` → `(index, value, evaluations)`: a minimiser of TVaR by best-first exact evaluation under a valid lower bound.
- `fast.band_tvar_all(F, Zt, enorm, A, B, At, Bt, gam, alpha)` → `(values, band sizes)`: exact TVaR from one surrogate pass and the loss on the certified band only. Since 1.4.1 the band is gathered into blocks and evaluated by the routine of the exact baseline, and a band of more than half the catalogue is evaluated by one plain pass over `Ft`; the first version evaluated one scenario at a time and was 3 to 10 times slower per scenario.

Experiments. Every time is one call of one of these procedures on the whole population of the row; preprocessing is one call of `prepare`; raw times of all repetitions are stored; nothing is scaled.

- `exp24_endtoend_classification.py`: threshold classification at N = 10⁶ (stage `endtoend_classification`; N = 10⁷ in `endtoend_classification_N1e7`). The threshold is the median exact risk of an independent pilot population.
- `exp21_selection_tiered.py` (rewritten): selection of a minimiser, by batch size.
- `exp22_regime_grid.py` (rewritten): the same classification over K, d, the spectral decay and long-only or signed slopes, with the same J in every cell and distinct slopes for every piece.
- `check_fast_kernels.py`, block K7: regression tests of every item above, with a control that must fail.

### Added on 17 December 2026 (version 1.5.0)

Timings of earlier versions are not comparable with those of 1.5.0: the exact baseline they used was up to 17 times slower than it can be (many pieces, d >= 50) and about 1.6 to 2.3 times slower on the Treasury and catastrophe candidates.

- `fast._eval_block`: the single evaluation routine is now a tiled matrix product (64 pieces by 256 scenarios, double precision) on the coordinates the candidate uses, in buffers aligned to 64 bytes. Exact evaluation, surrogate, band, cell bounds and band fractions all use it. It needs `threadpoolctl`, to keep BLAS on one thread inside the Numba threads; without it the former loop is used, with the same values.
- `fast.set_threads(n)` also sets the threads of the BLAS behind NumPy. Before, the NumPy steps of a "one-thread" run (projection, preprocessing) could use every core.
- `fast.project_all(A, B, U, mu)` -> `(At, Bt, gam)`: projected intercepts, slopes and discarded radii, compiled.
- `fast.active_on_boxes(lo, hi, At, Bt)` -> `(A, B, nk)`: removes the pieces of a surrogate that attain its maximum nowhere in the cell boxes. In each box a piece is dropped if its difference to the piece largest at the centre is negative on the whole box. The surrogate is unchanged at every scenario. Used by `classify_tiered`, where the boxes exist already; `classify_pass` has none and keeps all pieces.
- `nk=` in `exact_tvar_all` and `band_tvar_all`: number of pieces used per candidate.
- `fast.band_tvar_all`: one pass over the retained coordinates instead of three over an array of length N; only the coordinates the candidate uses are read on the band; a band wider than 20% of the scenarios (50% for candidates with 100 coefficients or more) is not listed and the loss is evaluated everywhere. The second value returned is now the number of scenarios at which the loss was evaluated (N in that case), not the size of the band; `band_fraction_all` gives the latter.
- `fast.active_on_rows(Ft, A, B)` -> `(nk, A, B)`: pieces that attain the maximum at some scenario. A full pass, for the comparison in `exp22` only.
- `screening._best_first`: rounds double up to 1,024 candidates while the search goes on.
- `exp22_regime_grid.py`: 256 candidates (64 also timed), `classify_cells` included, and in every cell the time of exact evaluation on the active pieces alone with that set given free of charge (a lower bound for any exact method that removes inactive pieces), with the cost of finding the set by a full pass.
- `exp21_selection_tiered.py --spread`, stage `selection_near_ties`: populations whose risks are drawn together towards the minimum by adding constants.
- `check_fast_kernels.py`, block K8: many pieces, with a control that must fail.

### Version 1.6.0 (17 December 2026)

Timings of earlier versions, 1.5.0 included, are superseded.

- `fast.exact_tvar_all`: candidates with at most 10 pieces are evaluated together, up to 160 pieces in one matrix product (1.8 to 2.9 times faster on one thread on the Treasury and catastrophe candidates). The surrogate pass uses the same function; the cell bounds group candidates when d >= 50.
- `Projection`: residual norms are compiled; the residual matrix `E` is formed only when it is asked for.
- `exp24`: 8,192 candidates, with 512 and 2,048 also timed. `exp17` is no longer a stage.
- `check_fast_kernels.py`, K8: grouped evaluation.
- 1.6.1: cell bounds that contradict each other beyond the margin (rounding) decide nothing; a band shorter than the tail count is evaluated in full; a search returns the smallest index among equal minimisers evaluated; `exp25` uses only exactly active pieces. None of these cases occurs in the reported runs.
- `exp26_portfolio_loop.py`, stage `portfolio_loop`: a book built in 20 steps, the risk of every candidate changing at each.
- `exp27_real_highdim.py`, stages `real_highdim_K5`, `real_highdim_K125`: 30 yields and 49 industry portfolios. The two public files are not redistributed: put them in `data_external/` (Federal Reserve `feds200628.csv`; French data library, 49 industry portfolios, daily).
- `exp28_column_generation.py`, stages `column_generation_check`, `column_generation`, `column_generation_N1e6`: column generation for a TVaR portfolio over a library, exact against screened pricing.
- `exp29_projection_ablation.py`, stage `projection_ablation`: cell bounds on a partition of all coordinates against one of the retained coordinates.
- `exp28_column_generation.py --quotes`, stage `column_generation_quotes`: time of forming the premiums (mean and standard deviation of every candidate on the 40,000 quoting scenarios), which the loop times leave out on both sides.
- `exp28_column_generation.py --synthetic d decay K`, stage `column_generation_d50`: the same loop on a synthetic catalogue with 50 factors, cells in all coordinates and in projected ones.
- `exp31_robust_oracle.py`, stage `robust_oracle`: the interval of the second-order robust rule against a reference value of the robust TVaR from an independent conic solver (needs `cvxpy` with Clarabel; SCS for a cross-check), on small instances including ties, nearly active pieces, repeated scenarios, slopes orthogonal to the retained axis, affine and constant losses; one control that must fail.
- `exp32_common_slope.py`, stage `common_slope`: number of candidates of the main table whose pieces share one discarded slope, at ranks one to four, and of those whose slopes are identical before projection. Added on 23 December 2026; the package is unchanged.
- `exp30_bandwidth.py`, stage `bandwidth`: the Treasury catalogue at half, once and twice the bandwidth, same seed and candidates; rows of `exp29`.
- `exp25_wasserstein_rules.py`, stage `wasserstein_rules`: certified shares of the first-order and second-order robust rules, and the width of the undecided strip at order two.
