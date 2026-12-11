# Algorithm

ParaPick fits a 3D Gaussian mixture model (GMM) to 2D detections spread over the tilt
images, by expectation-maximisation (EM). This page maps the Methods of the paper
to the code. It then describes the implementation choices and the robustness components.

## Notation

| Symbol | Meaning | Code |
|---|---|---|
| `i = 1..N` | tilt images | axis 0 of `Observations.detections` |
| `j = 1..M_i` | detections on tilt `i` (padded to `M`) | axis 1, with `Observations.mask` |
| `k = 1..K` | mixture components (candidate particles) | `EMState.means` rows |
| `P_i ∈ R^{2×3}` | projection of tilt `i` | `TiltSeries.projections`, `Observations.projections` |
| `ŷ_ij` | detection with the tilt's translation removed | `Observations.detections` |
| `μ_k`, `π_k`, `σ_i²` | centres, weights, per-tilt variances | `EMState.means`, `.log_weights`, `.sigma2` |

`TiltSeries` stores, for each tilt, a general affine map `y = P_i X + t_i` from the specimen
frame to the tilt image (both in Å). The paper writes `ŷ_ij = R_iᵀ(y_ij − δ_i)` with `P_i`
the first two rows of the tilt rotation. That is the same model: ParaPick folds the in-plane
rotation into `P_i` and uses `ŷ_ij = y_ij − t_i`. Squared distances are unchanged because
`R_i` is orthogonal (`workflows/localize.py::localize_tilt_series`).

## Equations ↔ code

| Methods step | What | Where |
|---|---|---|
| Distance | `d²_ijk = ‖ŷ_ij − P_i μ_k‖²` | `gmm/em.py::tilt_statistics` |
| Capped Sinkhorn | `r_ijk = u_ij v_ik K_ijk`, `Σ_k r = 1`, `Σ_j r ≤ 1` (particle columns only) | `gmm/sinkhorn.py::capped_sinkhorn` |
| Background column | `K_ij0 = π_0 · 2πσ_i² / A_i`, uncapped | `gmm/em.py::tilt_statistics`; `A_i` in `gmm/padding.py` |
| Mean update | `μ_k = (Σ_i n_ik/σ_i² PᵢᵀPᵢ + εI)⁻¹ Σ_i Pᵢᵀ Σ_j r_ijk ŷ_ij/σ_i²` | `gmm/em.py::em_step` (batched 3×3 solves) |
| Variance update | `σ_i² = Σ_{j,k≥1} r_ijk d²_ijk / (2 Σ_{j,k≥1} r_ijk)` | `gmm/em.py::em_step` |
| Annealing | `σ_i² ← max(σ_i², τ)`, `τ ← γ² τ` | `gmm/em.py::em_step` |
| Weights, pruning | `π_k ∝ max(0, n_k + α − 1)`, `π_0 ∝ n_0` (Dirichlet MAP) | `gmm/em.py::em_step` |
| Informed initialisation | picks of the least tilted image lifted to random depths | `gmm/initialization.py::LiftedPicksInitializer` |
| Back-projected initialisation | local maxima of `V(x) = Σ_i Σ_j exp(−‖P_i x + t_i − y_ij‖² / 2τ²)` | `gmm/initialization.py::BackProjectedInitializer` |
| Merging | greedy, by decreasing `n_k`, within `ρ = 5 · median σ_i` | `gmm/postprocess.py::merge_duplicates` |
| Score | `s_k = n_k / N`, after merging | `gmm/fitter.py::EMFitter.fit` |

`tests/helpers/numpy_em.py` is a literal NumPy transcription of the core EM equations
(distance, capped Sinkhorn, M-step, Dirichlet MAP weights), structured like the original
proof of concept. `tests/unit/test_gmm.py` checks that one JAX EM step
matches it to numerical precision.

## Implementation notes

- **Static shapes.** Picks are padded to `(N_pad, M_pad)` with masks. `M` is rounded up to
  a power of two and `N` to a multiple of 8. The initial `K` is rounded to a coarse grid, so
  similar tilt-series reuse one compiled XLA program. Pruning masks components
  (`log π_k = −∞`) instead of removing them.
- **Memory.** The E-step runs with `lax.scan` over tilts, accumulating sufficient statistics
  (`n_ik`, `Σ_j r_ijk ŷ_ij`, `Σ r d²`). Memory is `O(M·K)`, not `O(N·M·K)`.
- **Sinkhorn in the linear domain.** Each kernel row is divided by its maximum, which only
  rescales `u` and leaves the responsibilities unchanged. The alternating projections are
  then two matrix-vector products each, about 3× faster than log-domain iterations, with the
  same result. The last projection is a row projection, so `Σ_k r_ijk = 1` holds exactly.
- **Regularisation.** `ε = regularization × trace(A_k)/3`, so it is scale-free in Å.
- **Convergence.** Iteration stops when three conditions hold together: the mean
  displacement of the surviving components is below `tolerance` (Å), no component was pruned
  in that iteration, and annealing has finished. Otherwise it stops after `max_iterations`.
- **Initial K.** `K⁽⁰⁾ = overcomplete_factor × max_i M_i`. The cap of one detection per
  tilt means at least `max_i M_i` components are needed. The factor is 4 for the lifted and
  uniform initialisations, whose random centres need the excess for some to land near every
  particle, and 1 for `--init backprojected`, whose centres already are the positions best
  supported by the picks. There, spare components settle on chance agreements of false
  positives and take picks from the particles next to them.

## Robustness components

These four components are part of the method (paper, Methods) and are on by default. Each
can be switched off for ablations. Switching off all of them leaves the plain EM model:
`--no-background --annealing 0 --merge-distance 0 --init uniform`, or in Python
`background_fraction=None`, `annealing=0`, `merge_distance=0` and `UniformBoxInitializer`.

1. **Uniform background (outlier) term**, `background_fraction`. An extra column of the
   soft assignment has kernel `π_0 · 2πσ_i² / A_i`, which is the density `π_0 / A_i` of a
   uniform background over the image area `A_i`, relative to the components' unnormalised
   Gaussians. This column is *not* capped. `π_0` is re-estimated jointly with the weights.
   `σ_i²` is computed over the responsibility held by the components.
   *Why:* in the closed-world model, every false-positive pick must be explained by some
   component, which inflates `σ_i` and creates spurious particles. On simulations with
   ~15–30% false positives, F1 went from ~0.3–0.7 to ~0.95–0.99. With no false positives
   the results are essentially unchanged.
2. **Deterministic annealing**, `annealing`. The variances are bounded below by a floor
   that starts at `σ⁽⁰⁾²` and is multiplied by `annealing²` each iteration.
   *Why:* well-fitted particles quickly drive `σ_i` down to the pick noise. Components that
   are still misplaced in depth then freeze, collecting only near-zero-tilt detections.
   Annealing lets them settle coarse-to-fine.
3. **Lifted initialisation**, `LiftedPicksInitializer`. The picks of the least tilted image
   are back-projected along the viewing direction, at a random depth inside the box, so most
   initial components start on the ray of a real particle. Uniform initialisation in the
   box is available as `--init uniform`.
   `--init backprojected` (`BackProjectedInitializer`) instead back-projects the picks of
   all the tilts: every pick votes for the points that project within a tolerance of it (a
   quarter of the median distance between neighbouring picks), and the components start at
   the highest local maxima of the votes, with the tolerance as the initial `σ`. *Why:* when
   most picks of every tilt are false (e.g. template matching of low-dose tilts), few lifted
   components land near a particle, and a `σ⁽⁰⁾` of a fraction of the box lets the false picks
   pull every component; the positions that many tilts agree on are a start the fit only has
   to refine.
4. **Duplicate merging**, `merge_distance`. After the fit, components closer than
   `5 × median σ_i` are merged (support-weighted mean, summed support). They are duplicates
   of one particle that took its detections on different tilts. Set it to about the
   particle radius for best results.

## Scores of the picks (optional)

`--use-pick-scores` (`LocalizeConfig.use_pick_scores`) also models the figure of merit `s_ij`
that the picker gave each pick. On every tilt, it is Gaussian with mean `m_i¹` for the picks
of particles and `m_i⁰` for the background, and a common variance `v_i`. The kernel of the
components is then multiplied by

```
exp(β_i (s_ij − c_i)),    β_i = (m_i¹ − m_i⁰) / v_i,    c_i = (m_i¹ + m_i⁰) / 2
```

before the capped Sinkhorn scaling, so a pick with a low score is more likely to go to the
background. The M-step re-estimates the two means and the variance of each tilt from the
responsibilities: `m_i¹` over the mass held by the components, `m_i⁰` over the rest. `β_i` is
never negative, and it is 0 when the scores do not separate the two groups, which is the
model without scores. The fitted `β_i` are in the report (`score_log_odds_slope`).

*Why:* a picker run permissively, to miss few particles on low-dose tilts, returns mostly
false positives, and treating them all alike lets the many weak ones outvote the few strong
ones. The alternative, a threshold on the score, has to be chosen by hand and discards the
weak picks of real particles. It needs the background term, and scores that are higher for
the more reliable picks.

## Confidence scores

`s_k = n_k / N` is the effective fraction of tilts that support particle `k`. If the 2D
picker has per-image recall `R`, a true particle has an expected score of about `R`.
Spurious components collect only occasional detections. Thresholding the score at `K/N`
corresponds to requiring `K` supporting views. Under a binomial model, the resulting 3D
recall is `P(X ≥ K)` with `X ~ Binom(N, R)` (paper, recall model).
