# iML 26/27 – Exercise 3: Theoretical guarantees of IML methods and their limitations

Every method in the lecture comes with *implications* of the form "if A holds, the method outputs B". The
slides themselves note several times that **the converse does not hold**. This repository tests such converses
on **real datasets** for the methods of the lectures of 23 Nov (loss-based feature importance: PFI, PIMP, CFI,
LOCO), 30 Nov (Shapley values / SHAP) and 21 Dec (LIME).

* New to the topic? Read [`docs/GUIDE.md`](docs/GUIDE.md) (plain-language explanation of the task and cases).
* Want to know what every file does and how to run it? Read [`docs/PROJECT_FILES.md`](docs/PROJECT_FILES.md).

## The lecture's framework

Week 5 defines three interpretation goals for a feature `x_j`:

1. **(1) causal for the prediction**: the *model relies* on `x_j` (changing it changes the predictions),
2. **(2) prediction-relevant information**: `x_j` contains information about `y`,
3. **(3) required by the model**: `x_j` contributes *unique* information (`y` not independent of `x_j` given `x_-j`).

Each importance method gets an "Implications of …" slide saying which goals it can and cannot reveal. We turn
those statements around and measure goals (1)–(3) **independently of the method under test**:

| goal | independent measurement (`iml_guarantees/importance.py`) |
|---|---|
| (1) model relies on `x_j` | `prediction_sensitivity`: change of the *predictions* when `x_j` is permuted (never looks at `y`) |
| (2) `x_j` informative about `y` | `solo_r2`: cross-validated R² of a model that sees only `x_j` |
| (3) model requires `x_j` | `conditional_solo_r2`: gain in CV R² from adding `x_j` to all other features; `loco` (approximately) |

## Datasets

| Dataset | Rows | Target | Source | Why it is useful |
|---|---|---|---|---|
| **Diamonds** | 6 000 (subsample of 53 940) | `price` | seaborn-data / Kaggle | `x`, `y`, `z`, `carat` are near-copies (r up to 0.99) |
| **Credit** | 400 | `Balance` | ISLR via Rdatasets | `Limit` and `Rating` correlate with r = 0.997 |
| **Concrete** | 1 030 | `compressive_strength` | UCI via Rdatasets | small and noisy, little correlation, many exact zeros |

Downloaded on the first run (internet needed) and cached in `data/`.

## The four cases

Numbers are means over several random train/test splits (3 for cases 2 and 3, 5 for case 1; case 4 uses one split
and 40 test observations per dataset). All tables are in `results/`, figures in `docs/figures/`.

### Case 1 – PFI: "PFI ≠ 0 ⇒ model relies on x_j" holds, the converse does not (goal 1)

*Lecture (Week 5, "Test vs. training data", "Implications of PFI"):* "As the training vs. test data example
demonstrates, the converse does not hold."
*Setup:* 9 columns of random noise are appended to Concrete and Credit; random forests are fit on 30 % of the
data from underfit (depth 1) to overfit (fully grown).

| dataset | model | train R² | test R² | model relies on noise | PFI noise (train) | PFI noise (test) |
|---|---|---|---|---|---|---|
| concrete | depth 1 | 0.355 | 0.329 | 0.001 | 0.000 | 0.000 |
| concrete | fully grown | 0.970 | 0.798 | 0.031 | 0.008 | 0.000 |
| credit | depth 1 | 0.624 | 0.571 | 0.004 | 0.000 | 0.000 |
| credit | fully grown | 0.974 | 0.823 | 0.023 | 0.007 | 0.001 |

*Reading:* the more the model overfits, the more its predictions depend on pure noise columns, but PFI on test
data stays ≈ 0. Only PFI on *training* data shows the reliance. *Caveat:* the reliance is small in absolute terms
(about 2–3 % of the spread of the predictions, averaged over noise columns) and test PFI is not exactly 0 for Credit
(0.001). The trend (0 → growing with overfitting) is what matters.

![case 1](docs/figures/case1_pfi_reliance.png)

### Case 2 – PFI and Shapley values under extrapolation: large importance ⇏ required (goal 3)

*Lecture (Week 5 "PFI – extrapolation", Week 6 "Disadvantages"):* PFI evaluates the model on unrealistic points; for
goal 3 "such insight is not possible"; Shapley values "suffer from the inclusion of unrealistic data observations".
*Setup:* linear regression (OLS) on near-duplicate features, like the slide's `f(x) = 0.3 x1 − 0.3 x2 + x3`.

| dataset | feature | PFI | CFI | LOCO | PIMP p | alone predicts y (R²) | unrealistic PFI points |
|---|---|---|---|---|---|---|---|
| diamonds | x | **0.72** | 0.005 | 0.001 | 0.17 | 0.86 | 91 % |
| diamonds | y | **0.43** | 0.002 | 0.000 | 0.33 | 0.87 | 90 % |
| diamonds | clarity (control) | 0.08 | 0.057 | 0.035 | 0.01 | 0.01 | 0 % |
| credit | Limit | **1.34** | 0.064 | 0.006 | 0.39 | 0.75 | 74 % |
| credit | Rating | **0.55** | 0.025 | −0.001 | 0.49 | 0.72 | 69 % |
| credit | Income (control) | 0.72 | 0.268 | 0.150 | 0.01 | 0.10 | 26 % |

* In Diamonds the OLS coefficients of `x` and `y` offset each other (−2491 vs +1628 per standard deviation in split 0; same signs in splits 1 and 2), exactly
  like the slide. Their Shapley values correlate at **−0.99**; the mean |φ_x| = 2124 USD and mean |φ_y| = 1395 USD, but
  mean |φ_x + φ_y| = 769 USD, so the two largely cancel.
* In Credit the coefficients have the same sign: no cancellation (Shapley correlation +0.98), but PFI is large
  while LOCO ≈ 0: the model can use either feature, so neither is *required*.
* PIMP gives the redundant features large p-values (it avoids the false alarm), but each of them alone predicts
  `y` (R² 0.72–0.87), so "not significant" must not be read as "independent of y".
* *Caveats:* "Income" is not independent of `Limit` (r = 0.79), hence 26 % unrealistic points. Features without a
  correlated partner cannot be extrapolated, hence 0 %. Shapley values use 100 samples per feature and observation
  (100 observations), so individual values are noisy; the correlations are robust.

![case 2](docs/figures/case2_marginal_sampling.png)

### Case 3 – CFI and LOCO: "unique information ⇒ importance ≠ 0" holds, "relied on / informative ⇒ importance ≠ 0" does not (goals 1, 2)

*Lecture (Week 5, "Implications of CFI", "Interpretation of LOCO"):* "CFI_j ≠ 0 ⇒ model relies on x_j (converse does
not hold)"; for LOCO goals (1) and (2): "In general, no". *Setup:* gradient boosting, same datasets.

| dataset | feature | model relies on it | alone predicts y (R²) | CFI | LOCO | unique gain |
|---|---|---|---|---|---|---|
| diamonds | carat | 0.50 | 0.87 | 0.005 | 0.004 | 0.003 |
| diamonds | y | 0.47 | 0.87 | 0.002 | −0.002 | 0.001 |
| diamonds | x | 0.07 | 0.86 | 0.000 | 0.000 | 0.000 |
| diamonds | clarity (control) | 0.21 | 0.01 | 0.114 | 0.068 | 0.069 |
| credit | Limit | 0.74 | 0.75 | 0.026 | 0.007 | 0.006 |
| credit | Rating | 0.62 | 0.72 | 0.006 | −0.005 | 0.001 |
| credit | Income (control) | 0.38 | 0.10 | 0.204 | 0.132 | 0.128 |

*Reading:* the model relies heavily on `y` and `carat` and each is informative, yet CFI and LOCO are ≈ 0, because
each can be reconstructed from the others. *Caveat:* which copy the model uses is arbitrary (here `y`, not `x`); in
other splits it can differ. Values are means over 3 splits.

![case 3](docs/figures/case3_conditional_importance.png)

### Case 4 – LIME: a faithful surrogate is not a trustworthy explanation

*Lecture (Week 7, "LIME pitfalls": sampling, locality, robustness).* *Setup:* gradient boosting, 40 test
observations per dataset, kernel widths 1, 2, 4 and the default `0.75·√p`.

| dataset | fidelity (weighted R²) | unrealistic samples | same coefficient sign across widths | median coefficient spread over widths | top feature changes with width |
|---|---|---|---|---|---|
| concrete | 0.75 | **97 %** | 99 % | 0.41 | 8 % |
| credit | 0.79 | **31 %** | 100 % | 0.24 | 40 % |
| diamonds | 0.75 | **90 %** | 100 % | 0.49 | 43 % |

* **Sampling (clear):** LIME samples every feature independently from a normal distribution, so most of its
  samples are far from any real observation, even in Concrete, where this is due to non-normal marginals (zeros,
  discrete ages) rather than correlation.
* **Locality (partly):** signs are stable but magnitudes change with the kernel width and, for 40 % of the
  observations in Credit and Diamonds, a different feature becomes the most important.
* **Robustness (not observed):** with 2000 samples the signs are identical across sampling seeds.
* *Correction made during development:* an earlier version also used width 0.5. There all kernel weights are ≈ 0
  (effective sample size ≈ 1), the coefficients collapse to 0 and "sign flips" appeared; that regime is degenerate
  and excluded. The kernel width of 1 has only 14–40 effective samples (column `effective_n_width1`).
* *Limit:* fidelity is measured on LIME's own samples, which is exactly the problem; we do not have a ground truth
  for the "true" local behaviour of the model.

![case 4](docs/figures/case4_lime.png)

## Reproduce

```bash
uv sync --extra dev                       # or: python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
uv run pytest                             # offline tests on synthetic data (about 20 s)
uv run python scripts/run_experiment.py   # all cases, about 8 min, needs internet on first run
uv run python scripts/run_experiment.py --case 2 4
```

Outputs go to `results/` (`caseN_*.csv`, `caseN_*.png`). The figures in `docs/figures/` are copies of such a run.
Seeds are fixed, so results are reproducible up to library versions.

## Limitations of this study

* One model class per case with default hyper-parameters; another model can pick a different one of several copies.
* The "unrealistic points" measure is a nearest-neighbour heuristic (95 % quantile of real held-out points), not a test.
* Cases 2 and 3 use similar features on purpose (the same redundancy seen from two sides): marginal methods
  over-report, conditional methods under-report.
* Case 1's effect sizes are small in absolute terms; Case 4 uses a single split.
* Shapley values are only used in Case 2; SHAP's `KernelSHAP`/`TreeSHAP` are not implemented, our estimator is
  the sampling algorithm from the slides.

## AI statement

> **Edit this so that it is true for you.** Draft: I used Claude (Anthropic) to implement the methods, cases, tests
> and documentation of this repository, guided by the lecture slides of weeks 5–7. I read the code, ran the tests and the experiment, checked the numbers
> in this README against `results/*.csv`, and I take full responsibility for the content of this repository.
