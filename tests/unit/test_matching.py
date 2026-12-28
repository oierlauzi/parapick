from __future__ import annotations

import dataclasses
import itertools
import math

import numpy as np
import pandas as pd
import pytest

from parapick.formats.relion5 import labels as L
from parapick.matching import (
    Acquisition,
    TiltImage,
    infer_acquisition,
    leopard,
    leopard_config,
    plan_matching,
    schedule_table,
    schedule_tilts,
    wavelength,
)
from parapick.tomography import TiltSeries, TomogramSet, xyz_euler_to_matrix
from parapick.workflows.match_template import collect_picks

from helpers.factories import make_tilt_series

# Reference case of the specification: 70S ribosome, 1.7 Å/px, ±60° in 3° steps,
# dose-symmetric, 133 e/Å² in total, 300 kV.
REFERENCE = Acquisition(
    pixel_size=1.7, image_size=(3838, 3710), voltage=300.0, thickness=2000.0,
    particle_diameter=250.0,
)  # fmt: skip


def _dose_symmetric(step: float = 3.0, limit: float = 60.0) -> list[float]:
    order, n = [0.0], int(limit / step)
    for i in range(1, n + 1):
        order += [i * step, -i * step]
    return order


def _reference_tilts() -> list[TiltImage]:
    order = _dose_symmetric()
    dose = 133.0 / len(order)
    return [TiltImage(angle=a, pre_exposure=i * dose, dose=dose) for i, a in enumerate(order)]


def test_wavelength_at_300kv():
    assert wavelength(300.0) == pytest.approx(0.01969, abs=1e-5)


def test_schedule_reproduces_the_reference_table():
    # Section 8.3 of the specification (acquisition index -> expected values)
    expected = {
        0: (None, 2.5, 1.5, 294, 1468, 0.571),
        1: (None, 2.5, 1.5, 294, 1762, 0.481),
        4: (0.3754, 3.33, 2.0, 500, 2000, 0.303),
        6: (0.2589, 4.0, 2.9, 500, 2000, 0.240),
        12: (0.1536, 4.0, 3.0, 500, 2500, 0.157),
        40: (0.0699, 4.0, 3.0, 500, 8000, 0.056),
    }
    schedule = schedule_tilts(REFERENCE, _reference_tilts())
    for i, (cutoff, theta, psi, step, half, snr) in expected.items():
        p = schedule[i]
        assert p.high_freq_cutoff == cutoff
        assert p.lowpass == (cutoff is not None)
        assert (p.theta_step, p.psi_step) == (theta, psi)
        assert p.defocus_step == pytest.approx(step, abs=1)
        assert p.defocus_half_range == pytest.approx(half, abs=1)
        assert p.relative_snr == pytest.approx(snr, abs=1e-3)
        assert p.low_freq_cutoff == pytest.approx(0.00425, abs=1e-5)  # 400 Å high-pass
    # Coarser with dose, wider with tilt, worse SNR down the acquisition
    assert all(a.relative_snr > b.relative_snr for a, b in itertools.pairwise(schedule))


def test_defocus_range_follows_the_gradient_direction():
    tilt = TiltImage(angle=45.0, pre_exposure=0.0, dose=3.0)
    wide = Acquisition(1.0, (4000, 1000), 300.0, 0.0, 250.0)
    along_x, along_y = (
        schedule_tilts(wide, [dataclasses.replace(tilt, gradient=g)])[0]
        for g in ((1.0, 0.0), (0.0, 1.0))
    )
    # Half-extent along the gradient x tan(45°) + margin, rounded up to the step
    assert along_x.defocus_half_range >= 2000.0 + 300.0
    assert along_y.defocus_half_range < along_x.defocus_half_range


def test_leopard_fragment():
    p = schedule_tilts(REFERENCE, _reference_tilts())[4]
    fragment = p.leopard(falloff=0.02, whitening_max_freq=0.5)
    assert fragment["defocus_search_config"]["defocus_min"] == -p.defocus_half_range
    bandpass = fragment["preprocessing_filters"]["bandpass_filter"]
    assert bandpass == {
        "enabled": True, "low_freq_cutoff": p.low_freq_cutoff,
        "high_freq_cutoff": 0.3754, "falloff": 0.02,
    }  # fmt: skip


# --------------------------------------------------------------------- inferred inputs
def _relion_tilt_series(
    *, pre_exposure: bool = True, ctf: bool = True, x_tilt: float = 0.0, name: str = "TS_01"
) -> TiltSeries:
    order = _dose_symmetric(step=10.0, limit=60.0)
    angles = np.sort(np.array(order))  # stored by angle, acquired dose-symmetrically
    ts = make_tilt_series(name, angles, pixel_size=2.0, image_size=(1000, 800), tilt_axis=85.0)
    if x_tilt:
        projections = xyz_euler_to_matrix(x_tilt, angles, 85.0)[:, :2]
        ts = dataclasses.replace(ts, projections=projections)
    tilts = pd.DataFrame({L.NOMINAL_TILT: angles})
    if pre_exposure:
        tilts[L.PRE_EXPOSURE] = [3.0 * order.index(a) for a in angles]
    if ctf:
        tilts[L.DEFOCUS_U] = 30000.0 + angles
        tilts[L.DEFOCUS_V] = 29000.0 + angles
        tilts[L.DEFOCUS_ANGLE] = 45.0
    row = {L.VOLTAGE: 200.0, L.SPHERICAL_ABERRATION: 2.7, L.AMPLITUDE_CONTRAST: 0.07}
    return dataclasses.replace(ts, metadata={"relion5.global": row, "relion5.tilts": tilts})


def test_infer_acquisition_from_relion_metadata():
    ts = _relion_tilt_series()
    inputs = infer_acquisition(ts, particle_diameter=250.0)
    angles = ts.metadata["relion5.tilts"][L.NOMINAL_TILT].to_numpy()
    assert inputs.acquisition.thickness == 1000.0  # Z size of the tomogram
    assert inputs.acquisition.voltage == 200.0
    assert inputs.optics.amplitude_contrast == 0.07
    np.testing.assert_allclose([t.angle for t in inputs.tilts], np.abs(angles), atol=1e-9)
    np.testing.assert_allclose([t.dose for t in inputs.tilts], 3.0)  # increments (last: median)
    assert inputs.acquisition_order[int(np.argmin(np.abs(angles)))] == 0
    assert inputs.ctfs[0].defocus_u == 30000.0 + angles[0]
    # The defocus gradient is perpendicular to the tilt axis: Y, rotated by ZRot = 85°
    gx, gy = inputs.tilts[0].gradient
    axis = (-math.sin(math.radians(85.0)), math.cos(math.radians(85.0)))
    assert gx * axis[0] + gy * axis[1] == pytest.approx(0.0, abs=1e-9)


def test_excluded_tilts_do_not_inflate_the_dose():
    ts = _relion_tilt_series()
    tilts = ts.metadata["relion5.tilts"]
    keep = (tilts[L.PRE_EXPOSURE] != 6.0).to_numpy()  # third acquired tilt excluded
    ts = dataclasses.replace(
        ts,
        tilt_ids=tuple(np.array(ts.tilt_ids)[keep]),
        images=(),
        projections=ts.projections[keep],
        translations=ts.translations[keep],
        metadata={**ts.metadata, "relion5.tilts": tilts[keep].reset_index(drop=True)},
    )
    inputs = infer_acquisition(ts, particle_diameter=250.0)
    np.testing.assert_allclose([t.dose for t in inputs.tilts], 3.0)


def test_pretilt_is_included_in_the_angle():
    ts = _relion_tilt_series(x_tilt=10.0)
    inputs = infer_acquisition(ts, particle_diameter=250.0)
    untilted = int(np.argmin(np.abs(ts.metadata["relion5.tilts"][L.NOMINAL_TILT])))
    assert inputs.tilts[untilted].angle == pytest.approx(10.0)


def test_missing_pre_exposure_needs_the_dose():
    ts = _relion_tilt_series(pre_exposure=False)
    with pytest.raises(ValueError, match="dose-per-tilt"):
        infer_acquisition(ts, particle_diameter=250.0)
    inputs = infer_acquisition(ts, particle_diameter=250.0, dose_per_tilt=2.0)
    pre = {abs(round(t.angle)): t.pre_exposure for t in inputs.tilts}
    assert pre[0] == 0.0 and pre[60] > pre[10]


def test_missing_ctf_is_an_error():
    with pytest.raises(ValueError, match="CTF"):
        infer_acquisition(_relion_tilt_series(ctf=False), particle_diameter=250.0)


def test_metadata_is_required():
    with pytest.raises(ValueError, match="RELION 5"):
        infer_acquisition(make_tilt_series(), particle_diameter=250.0)


# --------------------------------------------------------------------------- planning
def test_plan_selects_the_best_tilts_of_each_tilt_series(tmp_path):
    tomograms = TomogramSet.of(
        [_relion_tilt_series(name="TS_01"), _relion_tilt_series(name="TS_02")]
    )
    plan = plan_matching(tomograms, particle_diameter=250.0, max_tilts=3)
    snr = [t.parameters.relative_snr for t in plan]
    assert snr == sorted(snr, reverse=True)
    for name in ("TS_01", "TS_02"):
        chosen = [t for t in plan if t.tilt_series == name and t.selected]
        assert sorted(t.acquisition_order for t in chosen) == [0, 1, 2]

    table = schedule_table(plan)
    assert len(table) == len(plan) and table["selected"].sum() == 6
    assert list(table["acquisition_order"][:13]) == list(range(13))

    tilt = plan[0]
    config = leopard_config(tilt, template=tmp_path / "t.mrc", result=tmp_path / "r.h5")
    assert config["optics_group"]["defocus_u"] == tilt.ctf.defocus_u
    assert config["optics_group"]["voltage"] == 200.0
    assert config["orientation_search_config"]["symmetry"] == "C1"
    assert config["match_template_result"]["hdf5_path"].endswith("r.h5")


def test_collect_picks_from_peaks(tmp_path):
    plan = plan_matching(
        TomogramSet.of([_relion_tilt_series()]), particle_diameter=250.0, max_tilts=2
    )
    (tmp_path / "peaks").mkdir()
    for tilt in plan[:3]:  # the third one is not selected: ignored
        pd.DataFrame(
            {"pos_x_img": [10.0, 20.0], "pos_y_img": [5.0, 6.0], "scaled_mip": [9.0, 8.5]}
        ).to_csv(tmp_path / "peaks" / f"{tilt.stem}.csv", index=False)
    picks = collect_picks(plan, tmp_path)
    assert len(picks) == 4
    assert set(picks.tilt_ids) == {plan[0].tilt_id, plan[1].tilt_id}
    np.testing.assert_allclose(picks.scores, [9.0, 8.5, 9.0, 8.5])


def test_command_only_registered_with_leopard(monkeypatch):
    from parapick.cli import commands

    monkeypatch.setattr(leopard, "available", lambda: False)
    assert commands._optional_commands() == ()
    monkeypatch.setattr(leopard, "available", lambda: True)
    assert [c.name for c in commands._optional_commands()] == [
        "match-template",
        "match-particles",
    ]


# ---------------------------------------------------------------- binning and sampling
def test_fourier_crop_keeps_mean_and_origin():
    from parapick.matching.binning import binned_shape, fourier_crop

    assert binned_shape((3710, 3838), 4) == (927, 959)
    rng = np.random.default_rng(0)
    image = rng.normal(5.0, 1.0, (64, 48))
    binned = fourier_crop(image, 2)
    assert binned.shape == (32, 24) and binned.dtype == np.float32
    assert binned.mean() == pytest.approx(image.mean(), rel=1e-5)
    # A smooth blob at native (x=20, y=36) lands at binned (10, 18)
    y, x = np.mgrid[:64, :48]
    blob = np.exp(-((x - 20.0) ** 2 + (y - 36.0) ** 2) / (2 * 4.0**2))
    peak = np.unravel_index(np.argmax(fourier_crop(blob, 2)), (32, 24))
    assert peak == (18, 10)
    volume = rng.normal(size=(16, 16, 16))
    assert fourier_crop(volume, 4).shape == (4, 4, 4)
    np.testing.assert_array_equal(fourier_crop(image, 1), image.astype(np.float32))


def test_binned_plan_uses_the_binned_pixel_size():
    tomograms = TomogramSet.of([_relion_tilt_series()])
    native = plan_matching(tomograms, particle_diameter=250.0)
    binned = plan_matching(tomograms, particle_diameter=250.0, binning=4)
    by_stem = {t.stem: t for t in native}
    for tilt in binned:
        assert tilt.binning == 4 and tilt.pixel_size == 8.0
        assert tilt.parameters.resolution >= by_stem[tilt.stem].parameters.resolution
    with pytest.raises(ValueError, match="binning"):
        plan_matching(tomograms, particle_diameter=250.0, binning=0)


def test_fast_sampling_is_proportional_and_uncapped():
    from parapick.matching.schedule import SAMPLINGS

    tilts = _reference_tilts()
    default = schedule_tilts(REFERENCE, tilts, SAMPLINGS["default"])
    fast = schedule_tilts(REFERENCE, tilts, SAMPLINGS["fast"])
    # Identical where the default is not capped (first tilt, at Nyquist)
    assert (fast[0].theta_step, fast[0].psi_step) == (2.5, 1.5)
    assert fast[0].defocus_step == pytest.approx(default[0].defocus_step)
    # Coarser at the end of the series, where the default is capped
    last_default, last_fast = default[-1], fast[-1]
    assert last_fast.theta_step / last_fast.psi_step == pytest.approx(2.5 / 1.5, rel=0.01)
    assert last_fast.theta_step > last_default.theta_step == 4.0
    assert last_fast.defocus_step > 500.0
    assert last_fast.n_defocus < last_default.n_defocus
    # Every defocus of the range within half a step of a plane, with no extra plane
    extent = 3838 * 1.7 / 2  # gradient along x
    for tilt, p in zip(tilts, fast, strict=True):
        alpha = math.radians(tilt.angle)
        required = extent * abs(math.tan(alpha)) + 2000.0 / (2 * math.cos(alpha)) + 300.0
        required = max(required, 1200.0)
        assert p.defocus_half_range + 0.5 * p.defocus_step >= required
        assert p.defocus_half_range == 0 or p.defocus_half_range - 0.5 * p.defocus_step < required
    cost = sum(p.n_orientations * p.n_defocus for p in fast)
    # At full size the first tilts (at Nyquist) dominate: about 3x cheaper overall
    assert cost < sum(p.n_orientations * p.n_defocus for p in default) / 3


def test_picks_of_binned_tilts_are_in_native_pixels(tmp_path):
    plan = plan_matching(
        TomogramSet.of([_relion_tilt_series()]), particle_diameter=250.0, binning=4, max_tilts=1
    )
    (tmp_path / "peaks").mkdir()
    pd.DataFrame({"pos_x_img": [10.0], "pos_y_img": [5.0], "scaled_mip": [9.0]}).to_csv(
        tmp_path / "peaks" / f"{plan[0].stem}.csv", index=False
    )
    picks = collect_picks(plan, tmp_path)
    np.testing.assert_allclose(picks.coordinates, [[40.0, 20.0]])
    assert picks.pixel_size is None


def test_minimal_defocus_planes_cover_the_range():
    from parapick.matching.schedule import ScheduleConstants

    flat = Acquisition(10.0, (100, 100), 300.0, 400.0, 250.0)  # coarse: steps of ~2500 Å
    c = ScheduleConstants(defocus_step_max=math.inf, minimal_defocus_planes=True)
    p = schedule_tilts(flat, [TiltImage(0.0, 0.0, 3.0)], c)[0]
    assert p.defocus_step > 2 * 1200.0  # one plane covers the minimum range of ±1200 Å
    assert (p.n_defocus, p.defocus_half_range) == (1, 0.0)
    rounded = schedule_tilts(
        flat, [TiltImage(0.0, 0.0, 3.0)], ScheduleConstants(defocus_step_max=math.inf)
    )[0]
    assert rounded.n_defocus == 3


def test_peak_separation_is_one_resolution_element_not_the_particle_size():
    tomograms = TomogramSet.of([_relion_tilt_series()])
    for diameter in (100.0, 400.0):
        for tilt in plan_matching(tomograms, particle_diameter=diameter, binning=2):
            assert tilt.peak_separation == pytest.approx(
                tilt.parameters.resolution / tilt.pixel_size
            )
            assert tilt.peak_separation >= 2.0  # Nyquist
    first = plan_matching(tomograms, particle_diameter=400.0)[0]
    assert first.peak_separation == pytest.approx(2.0)  # 4 Å at 2 Å/px, not 100 px


# ------------------------------------------------------------------------------ picking
def test_find_peaks_greedy_separation_count_and_threshold():
    from parapick.matching.peaks import find_peaks

    values = np.zeros((20, 20))
    values[5, 5], values[5, 7], values[5, 10], values[15, 15] = 9.0, 8.0, 7.0, 6.0
    rows, cols = find_peaks(values, separation=2.5)
    assert list(zip(rows, cols, strict=True))[:2] == [(5, 5), (5, 10)]  # (5, 7) is 2 px away
    rows, cols = find_peaks(values, separation=2.0)  # 2 px apart is allowed
    assert (5, 7) in set(zip(rows, cols, strict=True))
    assert len(find_peaks(values, separation=2.5, count=2)[0]) == 2
    rows, _ = find_peaks(values, separation=2.5, threshold=6.5)
    assert len(rows) == 2


def test_picking_settings_and_scores():
    from parapick.matching.peaks import (
        PickingSettings,
        gaussian_threshold,
        robust_normalise,
        score_map,
    )

    with pytest.raises(ValueError, match="peaks_per_tilt"):
        PickingSettings("mip")
    with pytest.raises(ValueError, match="peaks_per_tilt"):
        PickingSettings("average")
    assert PickingSettings("average", 400).as_dict()["score"] == "average"
    with pytest.raises(ValueError, match="score"):
        PickingSettings("other")
    assert PickingSettings("mip", 400).as_dict() == {
        "version": 2, "score": "mip", "peaks_per_tilt": 400, "false_positives": None,
    }  # fmt: skip
    # Leopard-EM's threshold: sqrt(2) erfcinv(2 fp / n)
    assert gaussian_threshold(864 * 896 * 54834, 1.0) == pytest.approx(6.58, abs=0.01)
    rng = np.random.default_rng(0)
    mip = rng.normal(3.0, 2.0, (200, 200))
    normalised = robust_normalise(mip)
    assert np.median(normalised) == pytest.approx(0.0, abs=1e-9)
    assert normalised.std() == pytest.approx(1.0, abs=0.05)
    np.testing.assert_array_equal(score_map("zscore", mip=mip, scaled_mip=mip * 2), mip * 2)


def test_extract_peaks_from_results(tmp_path, monkeypatch):
    from parapick.matching import leopard
    from parapick.matching.peaks import PickingSettings
    from parapick.workflows.match_template import extract_peaks

    tilt = plan_matching(TomogramSet.of([_relion_tilt_series()]), particle_diameter=250.0)[0]
    shape = (40, 50)
    tensors = {name: np.zeros(shape) for name in leopard.RESULT_TENSORS}
    tensors["mip"][10, 20], tensors["mip"][30, 40] = 50.0, 40.0
    tensors["mip"] += np.random.default_rng(0).normal(0, 1, shape)
    tensors["scaled_mip"][30, 40] = 9.0  # the z-score ranks the other peak first
    tensors["orientation_psi"][10, 20] = 33.0
    monkeypatch.setattr(leopard, "read_results", lambda path: (tensors, 1000))
    peaks = extract_peaks(tmp_path, tilt, PickingSettings("mip", 2), half_box=16)
    assert list(peaks["pos_x_img"]) == [36, 56] and list(peaks["pos_y_img"]) == [26, 46]
    assert peaks["orientation_psi"].iloc[0] == 33.0
    assert peaks["score"].iloc[0] > peaks["score"].iloc[1] > 10
    z = extract_peaks(tmp_path, tilt, PickingSettings("zscore", 1), half_box=16)
    assert (z["pos_x_img"].iloc[0], z["pos_y_img"].iloc[0]) == (56, 46)
    # The average over the orientations ranks a third position first, and is no column
    with pytest.raises(ValueError, match="correlation average"):
        extract_peaks(tmp_path, tilt, PickingSettings("average", 1), half_box=16)
    tensors["correlation_average"] = np.random.default_rng(1).normal(0, 0.1, shape)
    tensors["correlation_average"][20, 25] = 5.0
    average = extract_peaks(tmp_path, tilt, PickingSettings("average", 1), half_box=16)
    assert (average["pos_x_img"].iloc[0], average["pos_y_img"].iloc[0]) == (41, 36)
    assert list(average.columns) == list(peaks.columns)


def test_automatic_batch_size_follows_the_image_size():
    from parapick.matching import leopard

    assert 180 <= leopard.automatic_batch_size((928, 960)) <= 220  # binned by 4
    assert 10 <= leopard.automatic_batch_size((3710, 3838)) <= 16  # full size
    assert leopard.automatic_batch_size((10, 10)) == leopard.MAX_BATCH_SIZE
    assert leopard.automatic_batch_size((100000, 100000)) == 1


def test_leopard_config_uses_the_batched_backend(tmp_path):
    tilt = plan_matching(TomogramSet.of([_relion_tilt_series()]), particle_diameter=250.0)[0]
    config = leopard_config(tilt, template=tmp_path / "t.mrc", result=tmp_path / "r.h5")
    assert config["computational_config"]["backend"] == "batched"


def test_band_passed_mip_gives_one_peak_per_particle():
    from parapick.matching.peaks import band_pass, find_peaks, score_map

    rng = np.random.default_rng(0)
    y, x = np.mgrid[:200, :200]
    blobs = [(50, 60), (120, 150), (160, 40)]
    signal = sum(4.0 * np.exp(-((x - bx) ** 2 + (y - by) ** 2) / (2 * 3.0**2)) for bx, by in blobs)
    slope = 0.2 * x  # the sample gets denser across the image: stronger than the particles
    mip = signal + slope + rng.normal(0, 1, (200, 200))
    kwargs = {"mip": mip, "scaled_mip": mip}
    _, columns = find_peaks(score_map("mip", **kwargs), separation=2, count=3)
    assert all(column > 150 for column in columns)  # the slope, not the particles
    banded = score_map("mip", smoothing=2.0, highpass=12.0, **kwargs)
    rows, columns = find_peaks(banded, separation=6, count=3)
    found = sorted(zip(columns.tolist(), rows.tolist(), strict=True))
    for (px, py), (bx, by) in zip(found, sorted(blobs), strict=True):
        assert abs(px - bx) <= 2 and abs(py - by) <= 2
    np.testing.assert_array_equal(band_pass(mip), mip)


def test_average_score_is_free_of_the_noise_of_the_maximum():
    from parapick.matching.peaks import find_peaks, score_map

    # Particles that correlate alike at every orientation, weaker than the noise of one
    # correlation: the maximum over many orientations is mostly the largest of their noise
    rng = np.random.default_rng(0)
    y, x = np.mgrid[:120, :120]
    blobs = [(30, 30), (30, 90), (90, 30), (90, 90), (60, 60)]
    signal = sum(0.4 * np.exp(-((x - bx) ** 2 + (y - by) ** 2) / (2 * 2.0**2)) for bx, by in blobs)
    correlations = signal + rng.normal(0, 1, (300, 120, 120))
    maps = {"mip": correlations.max(0), "scaled_mip": correlations.max(0)}

    def found(score, **extra):
        values = score_map(score, smoothing=1.0, highpass=8.0, **maps, **extra)
        rows, columns = find_peaks(values, separation=6, count=len(blobs))
        return sum(
            any(abs(c - bx) <= 2 and abs(r - by) <= 2 for bx, by in blobs)
            for r, c in zip(rows.tolist(), columns.tolist(), strict=True)
        )

    assert found("average", average=correlations.mean(0)) == len(blobs)
    assert found("mip") < len(blobs)
    with pytest.raises(ValueError, match="correlation average"):
        score_map("average", **maps)


def test_planned_tilt_peak_picking_follows_the_particle():
    tilt = plan_matching(TomogramSet.of([_relion_tilt_series()]), particle_diameter=250.0)[0]
    assert tilt.particle_diameter == 250.0
    assert tilt.mip_smoothing == pytest.approx(0.5 * tilt.peak_separation)
    assert tilt.mip_highpass == pytest.approx(62.5 / tilt.pixel_size)
    assert tilt.mip_peak_separation >= tilt.peak_separation
    assert tilt.mip_peak_separation >= 31.25 / tilt.pixel_size - 1e-9


# -- Matching of 3D positions over all the tilts ------------------------------------------- #


def _coherent_problem(seed: int = 0):
    """Tilt images of noise with one particle, rendered with the conventions of the module."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("leopard_em")
    import roma
    from leopard_em.utils.fourier_slice import volume_to_rfft_fourier_slice
    from torch_ctf import calculate_ctf_2d
    from torch_fourier_slice import extract_central_slices_rfft_3d

    from parapick.matching.acquisition import Optics, TiltCtf
    from parapick.matching.coherent import TiltView

    rng = np.random.default_rng(seed)
    box, pixel, size = 24, 8.0, 160
    grid = np.stack(np.meshgrid(*[np.arange(box) - box / 2] * 3, indexing="ij"), -1)
    template = np.zeros((box,) * 3, dtype=np.float32)
    for centre, sigma in [
        ((3, -2, 1), 2.0),
        ((-4, 1, -2), 1.5),
        ((0, 4, 3), 1.2),
        ((-1, -4, 4), 1.0),
    ]:
        template += np.exp(-((grid - np.array(centre)) ** 2).sum(-1) / (2 * sigma**2))
    angles = np.linspace(-45, 45, 7)
    full = xyz_euler_to_matrix(0.0, angles, 85.0)
    position = np.array([120.0, -80.0, 40.0])
    orientation = roma.euler_to_rotmat("ZYZ", torch.tensor([40.0, 70.0, 110.0]), degrees=True)
    optics = Optics(300.0, 2.7, 0.1)
    ctf = TiltCtf(20000.0, 20000.0, 0.0)
    kernel = calculate_ctf_2d(
        defocus=2.0, astigmatism=0.0, astigmatism_angle=0.0, voltage=300.0,
        spherical_aberration=2.7, amplitude_contrast=0.1, phase_shift=0.0, pixel_size=pixel,
        image_shape=(box, box), rfft=True, fftshift=False,
    )  # fmt: skip
    template_dft = volume_to_rfft_fourier_slice(torch.as_tensor(template))
    views = []
    for i, angle in enumerate(angles):
        projection = full[i, :2]
        rows = torch.as_tensor(
            np.stack([projection[0], projection[1], np.cross(projection[0], projection[1])])
        ).float()
        slices = extract_central_slices_rfft_3d(
            volume_rfft=template_dft, rotation_matrices=(orientation @ rows.T)[None]
        )
        patch = torch.fft.irfft2(-torch.fft.ifftshift(slices, dim=(-2,))[0] * kernel, s=(box, box))
        patch = torch.fft.fftshift(patch).numpy()
        translation = np.array([size / 2, size / 2]) * pixel
        centre = np.round((projection @ position + translation) / pixel).astype(int)
        image = rng.normal(0, 4.0 * patch.std(), (size, size)).astype(np.float32)
        x0, y0 = centre - box // 2
        image[y0 : y0 + box, x0 : x0 + box] += patch
        views.append(
            TiltView(
                image=image,
                projection=projection,
                translation=translation,
                ctf=ctf,
                tilt=TiltImage(angle=float(angle), pre_exposure=3.0 * i, dose=3.0),
            )
        )
    acquisition = Acquisition(
        pixel_size=pixel, image_size=(size, size), voltage=300.0, thickness=1000.0,
        particle_diameter=120.0,
    )  # fmt: skip
    return views, position, template, pixel, acquisition, optics


def test_match_positions_finds_the_particle_and_its_position():
    from parapick.matching.coherent import CoherentSettings, match_positions, shift_grid

    views, position, template, pixel, acquisition, optics = _coherent_problem()
    rng = np.random.default_rng(1)
    elsewhere = rng.uniform([-350, -350, -100], [350, 350, 100], (30, 3))
    elsewhere = elsewhere[np.linalg.norm(elsewhere - position, axis=1) > 200]
    start = position + np.array([16.0, -8.0, 0.0])
    settings = CoherentSettings(
        resolution=32.0, angular_step=20.0, search_range=16.0, search_step=8.0
    )
    result = match_positions(
        views, np.concatenate([[start], elsewhere]), template,
        pixel_size=pixel, acquisition=acquisition, optics=optics, settings=settings, device="cpu",
    )  # fmt: skip
    assert result.n_shifts == 125 == len(shift_grid(16.0, 8.0))
    noise = result.scores[1:]
    assert result.scores[0] > noise.max() + 3 * noise.std()
    np.testing.assert_allclose(result.shifts[0, :2], [-16.0, 8.0], atol=8.0)
    assert result.n_tilts[0] == len(views)
    # A position whose patch leaves the images is not seen on those tilts
    outside = match_positions(
        views, np.array([[620.0, 0.0, 0.0]]), template,
        pixel_size=pixel, acquisition=acquisition, optics=optics,
        settings=CoherentSettings(resolution=32.0, angular_step=40.0), device="cpu",
    )  # fmt: skip
    assert outside.n_tilts[0] < len(views) and outside.n_shifts == 1
    with pytest.raises(ValueError, match="search_step"):
        CoherentSettings(resolution=32.0, angular_step=20.0, search_range=10.0)


def test_match_particles_settings_and_duplicates():
    from parapick.workflows.match_particles import (
        default_settings,
        noise_threshold,
        remove_duplicates,
    )

    settings = default_settings(6.8, 325.0)
    assert settings.resolution == pytest.approx(27.2)
    assert settings.angular_step == pytest.approx(math.degrees(27.2 / 162.5))
    assert settings.search_range == pytest.approx(54.4)
    assert settings.search_step == pytest.approx(13.6)
    assert default_settings(6.8, 325.0, search_range=0.0).search_range == 0.0
    coordinates = np.array([[0.0, 0, 0], [50.0, 0, 0], [300.0, 0, 0], [320.0, 0, 0]])
    keep = remove_duplicates(coordinates, np.array([5.0, 9.0, 7.0, 3.0]), 100.0)
    assert keep.tolist() == [False, True, True, False]
    assert remove_duplicates(coordinates, np.ones(4), 0.0).all()
    # Noise around 7 +- 1 with a tail of particles: the threshold ignores the tail
    rng = np.random.default_rng(0)
    scores = np.concatenate([rng.normal(7.0, 1.0, 2000), rng.uniform(10.0, 20.0, 300)])
    assert noise_threshold(scores) == pytest.approx(9.5, abs=0.4)
    assert noise_threshold(np.empty(0)) == math.inf
    assert noise_threshold(np.array([8.0])) == 8.0
    assert noise_threshold(np.full(10, 8.0)) == 8.0


@pytest.mark.parametrize("abundance", [0.0, 0.1, 0.4, 0.8])
def test_noise_threshold_does_not_depend_on_the_abundance_of_particles(abundance):
    from parapick.workflows.match_particles import noise_threshold

    rng = np.random.default_rng(1)
    noise = rng.normal(7.0, 0.8, 2000)
    particles = rng.normal(13.0, 1.5, round(abundance * len(noise)))
    # 7 + 2.5 * 0.8
    assert noise_threshold(np.concatenate([noise, particles])) == pytest.approx(9.0, abs=0.4)
