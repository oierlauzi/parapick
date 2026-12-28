# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `match-particles` (optional, with Leopard-EM installed): scores 3D positions by matching
  the template over all the tilts at once, with one orientation shared by the tilts (the
  matched filter of the tilt-series, with the CTF, dose, radiation damage and whitening of
  each tilt), searching the orientations and small 3D shifts as one matrix product. On binned
  low-dose tilts, single-tilt template matching finds the dense objects of the size of the
  particle; the shared orientation tells the particle from them. The score becomes the match
  in standard deviations of the noise, positions are refined and duplicates removed;
  orientations go to `<output>.matches.csv`; `--min-score auto` thresholds each tilt-series
  from the noise in its own scores (their main peak, so it does not rise in crowded
  tilt-series). EMPIAR-10499, three tilt-series binned by 4: F1 against 3D template
  matching from 0.30-0.52 (`localize` alone) to 0.69-0.76. In Python: `parapick.matching.coherent`,
  `parapick.workflows.match_particles`.
- `match-template --score average`: ranks the peaks by the correlation averaged over the
  orientations searched (band-passed and normalised over the image as `mip`). On low-dose
  binned tilts a particle correlates alike at every orientation, and the best of tens of
  thousands of correlations is mostly the largest of their noise. Picked from the results of
  searches already made, without searching again.
- `localize --use-pick-scores`: also models the figure of merit of the picks. On each tilt
  it is Gaussian with one mean for the picks of particles and another for the background;
  both are fitted, and shift the odds of each pick being background. A picker whose scores
  say nothing changes nothing. For picks kept down to where most are false, which had to be
  cut by hand before (`--min-pick-score`) or cost accuracy. The report gives the fitted
  log-odds per unit of score of every tilt. In Python: `LocalizeConfig.use_pick_scores`,
  `Fitter.fit(scores=...)`, `GMMFit.score_slopes`.
- `localize --init backprojected`: starts from the local maxima of the back-projection of the
  picks of all the tilts, with an initial pick deviation equal to its tolerance. For picks
  with many false positives on each tilt, where the lifted start with a deviation of a
  fraction of the box does not converge to the particles (same tilt-series: F1 0.04 to 0.50).
- `match-template --score mip` band-passes the best correlation before taking peaks (smoothed
  over half a resolution element, high-passed over a quarter of the particle) and keeps peaks
  at least an eighth of the particle apart: one peak per particle, and peaks no longer gather
  on the dense regions of the sample. Runs made before are picked again from their results.
- `match-template` (optional, `pip install "parapick[leopard]"`, Python ≥ 3.12): 2D template
  matching of every tilt image with [Leopard-EM](https://github.com/Lucaslab-Berkeley/Leopard-EM),
  with the parameters of each tilt inferred from the acquisition. The low-pass follows the
  dose received before the tilt (Grant & Grigorieff, 2015), the angular and defocus steps the
  resolution left, and the defocus range the tilt of the sample. The dose and acquisition
  order come from `rlnMicrographPreExposure`, the CTF from `rlnDefocusU/V/Angle`, and the
  angle of the sample (pre-tilt included) and direction of its defocus gradient from the
  geometry. Writes `schedule.csv`, one Leopard-EM configuration and result per tilt, and the
  peaks as `picks.star` for `localize`. `--max-tilts` searches only the tilts with the highest
  predicted SNR; runs resume. `--binning N` searches the tilts binned by Fourier cropping
  (the template is binned too if given at the native pixel size; picks stay in native
  pixels). `--sampling fast` keeps the steps proportional to the resolution of each tilt,
  uncapped, with the fewest defocus planes covering the range. Searches use Leopard-EM's
  batched backend with an orientation batch sized for about 4 GB of GPU memory, and
  `--concurrent-searches K` (default 3) runs several tilts at once, each in its own process,
  so that Leopard-EM's start-up of each search overlaps with the others: 4.3x faster on
  binned tilts (EMPIAR-10499, bin 4: 41 tilts in 10 min instead of 42), same results. Peaks are kept down to one
  resolution element of each tilt apart, not the particle size, since particles overlap in
  projection. `--score mip` ranks peaks by the best correlation normalised over the image
  instead of Leopard-EM's z-score, whose normalisation over the orientations removes the
  signal of particles that correlate at every orientation (low-dose, binned tilts);
  `--peaks-per-tilt N` keeps the N best peaks of each tilt. Changing only the picking re-reads
  the results of the searched tilts, without searching again. The command is only
  registered when Leopard-EM is installed.
  In Python: `parapick.matching` (the schedule needs only numpy and scipy). Leopard-EM
  (Giammar et al., 2026) is credited in the README, `CITATION.cff`, the command's help and
  its log.
- Pick assignments: `localize --write-assignments` writes `assignments.star`, which lists the
  2D picks each particle explains (at most one per tilt), with their input row
  (`ppkPickIndex`), responsibility and residual. `--assignment-threshold` (default 0.5) sets
  the minimum responsibility. In Python: `LocalizationResult.assignments(selection)` and
  `parapick.gmm.assign_detections`.
- Particles carry a stable per-tilt-series id (`Particles.ids`, `ppkParticleId` in
  `particles.star`) that selection does not renumber.

### Changed
- `localize --init backprojected` starts with one component per pick of the most crowded tilt
  instead of four (`--overcomplete-factor` still sets it; the other initialisations keep
  four). Its centres already are the positions best supported by the picks, and spare
  components settled on chance agreements of false positives, taking picks from the
  particles next to them. `LocalizeConfig.overcomplete_factor` defaults to `None`: the factor
  that the initialiser suggests, or 4.
- `unstack` runs as an asynchronous pipeline on vitrio: several batches are read and written
  at once, and each file is finished with `close_async` as soon as it is written. New
  `--in-flight` option (`in_flight=` in Python, replacing `max_pending_writes=`); `--batch-size`
  now defaults to 4. Files left incomplete by a failed run are deleted.
- `VitrioImageIO` reads and writes asynchronously. The `ImageIO` interface gains `finish(path)`,
  which a file written with `write_batch` needs before it is complete.
- Stacks flagged as volumes are read section by section, no longer whole.
- Requires vitrio ≥ 0.2.0.

### Fixed
- `localize` converges: the per-tilt σ is bounded below by default by the rounding error of the
  picks on their pixel grid, `pixel_size / √12` (the pixel size of the picked images:
  `rlnMicrographPixelSize`, `--picks-pixel-size` or the tilt-series'). The bound was 0, so once the
  annealing floor had decayed, the σ of one tilt could collapse to zero; that tilt then
  dominated and the fit oscillated (mean displacement of about 30 Å) until `--max-iterations`.
  On EMPIAR-10499 the fits now converge in 110–180 iterations instead of never, and keep about
  twice the particles. `--min-sigma` still overrides the bound (0 restores the old behaviour).
- `localize` converges on GPUs: the EM uses full float32 matrix products. JAX's GPU default
  (TF32, about 1e-3 relative error) put several Å of noise on the means every iteration, above
  the convergence tolerance. On an RTX PRO 4500 a tilt-series now converges in 3–5 s.
- Piping CLI output into a command that closes early (e.g. `parapick formats | head -1`) no
  longer logs `[Errno 32] Broken pipe`.

## [0.1.0] - 2026-10-27

### Added
- Pick formats `cryolo-cbox` (crYOLO CBOX, STAR and legacy, with confidences), `eman-box`
  (EMAN `.box`), `cryosparc` (`.cs` picker output) and `xmipp-pos` (Xmipp/Scipion `.pos`,
  read and write). They share a per-micrograph base (`formats/per_micrograph.py`), onto
  which `relion-coords` was refactored.
- `--flip-y` for `localize` and `convert-picks`, for pickers with the opposite y axis.
- `parapick unstack`: writes one 2D `.mrc` per tilt image, because most SPA pickers (crYOLO,
  Topaz in 2D mode) need one micrograph per file. It also writes matching geometry, so picks
  on the unstacked images localise directly.
- Image I/O through [vitrio](https://pypi.org/project/vitrio/) (MRC, TIFF, EER, DM), behind a
  batch `ImageIO` interface that returns pending results. It is synchronous for now and ready
  for asynchronous implementations. `mrcfile` is no longer a runtime dependency.
- The RELION 5 reader supports the stacked layout (`rlnTomoTiltSeriesName`, with or without
  per-tilt `rlnMicrographName`). `TiltSeries.images` separates where each tilt's pixels are
  from how the tilt is identified.
- First implementation of ParaPick: 3D particle localization from 2D tilt-series picks via a
  projected Gaussian mixture fitted by EM (capped Sinkhorn E-step, Dirichlet MAP pruning),
  written in JAX (CPU/GPU).
- Robustness components (each can be disabled): uniform background term, deterministic
  annealing, lifted initialisation, duplicate merging.
- Format-neutral data model, with format plug-ins: RELION 5 (tomograms, picks, particles,
  optimisation set), per-micrograph RELION coordinates, Topaz. Third-party formats register
  through the `parapick.formats` entry-point group.
- `parapick` CLI with the sub-commands `localize`, `convert-picks`, `project`, `filter`,
  `evaluate`, `simulate` and `formats`, plus a Python API.

[Unreleased]: https://github.com/oierlauzi/parapick/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/oierlauzi/parapick/releases/tag/v0.1.0
