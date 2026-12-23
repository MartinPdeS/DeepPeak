"""Numerical and hardware checks for the streaming pulse estimator."""

import json
import shutil
import subprocess
import numpy as np
import pytest
from TypedUnit import ureg
import DeepPeak as dp


@pytest.mark.parametrize("spacing,latency", [(6, 124), (7, 137)])
def test_stream_latency_and_gaps(spacing, latency):
    """Invalid samples consume a tick and cannot leak into their neighbors."""
    pipeline = dp.fpga.Pipeline(spacing=spacing, baseline=-333)
    assert pipeline.latency == latency
    assert pipeline.resources["accumulator_bound"] < 2**31
    adc = np.resize([-32768, 32767, 0, -1, 25], 503)
    valid = np.arange(len(adc)) % 7 != 2
    output = pipeline.run(adc=adc, valid=valid)
    np.testing.assert_array_equal(np.flatnonzero(output["valid"]), np.flatnonzero(valid) + latency)
    np.testing.assert_array_equal(output["index"][output["valid"]], np.flatnonzero(valid))
    assert not output["event"][~output["valid"]].any()
    adc[~valid] = 123
    changed = pipeline.run(adc=adc, valid=valid)
    for field in output:
        np.testing.assert_array_equal(changed[field], output[field])


@pytest.mark.parametrize("centers", [[320], [320, 404]])
def test_stream_measurements(centers):
    """Check offset-corrected timing, height and Gaussian sigma in ADC units."""
    pipeline = dp.fpga.Pipeline()
    heights = np.array([4096, 3277])[: len(centers)]
    distance = np.arange(768) - np.array(centers)[:, None]
    adc = np.rint(heights @ np.exp(-0.5 * (distance / 30) ** 2)).astype(int)
    result = pipeline.run(adc=adc)
    peaks = result["event"]
    positions = result["index"][peaks] + result["offset"][peaks] * 6 / 4096
    np.testing.assert_allclose(positions, centers, atol=2)
    np.testing.assert_allclose(result["height"][peaks], heights, rtol=0.06)
    np.testing.assert_allclose(result["width"][peaks] * 24 / 4096, 30, atol=3)


def test_stream_input():
    """Reject ambiguous sample and configuration types."""
    for adc in ([], [32768], [-32769], [0.1], [[1]]):
        with pytest.raises(ValueError):
            dp.fpga.Pipeline().run(adc=adc)
    with pytest.raises(ValueError):
        dp.fpga.Pipeline().run(adc=[1], valid=[1])
    with pytest.raises(TypeError):
        dp.fpga.Pipeline(spacing=True)
    with pytest.raises(ValueError):
        dp.fpga.Pipeline(spacing=9)


def test_stream_export(tmp_path):
    """Verify exported settings agree with the integer model."""
    pipeline = dp.fpga.Pipeline()
    directory = pipeline.export(directory=tmp_path)
    config = json.loads((directory / "config.json").read_text())
    assert config["latency"] == pipeline.latency
    assert config["spacing"] == pipeline.spacing
    assert isinstance(pipeline.resources["nonzero_products"], int)
    assert config["nonzero_products"] == sum(int(np.count_nonzero(layer.weights)) for layer in pipeline.layers)
    assert len((directory / "vectors.txt").read_text().splitlines()) == 301 + 3 * (1025 + pipeline.latency)
    for name in ("clock.sdc", "deeppeak.sv", "tb.sv", "event_fifo.sv", "tb_fifo.sv"):
        assert (directory / name).stat().st_size


@pytest.mark.skipif(not shutil.which("verilator"), reason="requires Verilator")
@pytest.mark.parametrize(
    "top,source,model",
    [
        ("tb", "deeppeak", "unrolled"),
        ("tb_fifo", "event_fifo", "unrolled"),
        ("tb", "deeppeak", "waveform"),
        ("tb_axis", "deeppeak_axis", "tiny"),
        ("tb_axis", "deeppeak_axis", "standard"),
        ("tb_axis", "deeppeak_axis", "v2"),
        ("tb_axis", "deeppeak_axis", "v3-standard"),
        ("tb", "deeppeak", "v3-precision"),
        ("tb", "deeppeak", "v4-precision"),
        ("tb_axis", "deeppeak_axis", "v4-standard"),
        ("tb_interpolator", "deeppeak_peaks", "v4-nano"),
        ("tb_interpolator", "deeppeak_peaks", "v3-nano"),
        ("tb_interpolator", "peak_interpolator", "v2"),
        ("tb_interpolator", "deeppeak_peaks", "v2"),
    ],
)
def test_stream_rtl(tmp_path, top, source, model):
    """Check valid words bit for bit or verify queue overflow and ordering."""
    dp.fpga.Pipeline(model=model, sigma={"tiny": 5.75, "standard": 4.25, "v2": 5.625, "v3-standard": 9.25, "v3-nano": 3.5}.get(model), noise_ratio=0.06 if model == "standard" else None).export(directory=tmp_path)
    options = ["-DCHAIN", "deeppeak.sv", "peak_interpolator.sv"] if source == "deeppeak_peaks" else []
    subprocess.run(["verilator", *options, "--binary", "--timing", "-CFLAGS", "-std=c++20", "--top-module", top, source + ".sv", top + ".sv"], cwd=tmp_path, check=True)
    subprocess.run([tmp_path / "obj_dir" / ("V" + top)], cwd=tmp_path, check=True)


def test_model_selection(tmp_path):
    """The named default retains its weights when tap spacing changes."""
    assert dp.fpga.available_models() == ("unrolled", "waveform", "tiny", "standard", "xl", "v2", "v3-nano", "v3-standard", "v3-precision", "v4-nano", "v4-standard", "v4-precision")
    default = dp.fpga.Pipeline()
    named = dp.fpga.Pipeline(model="unrolled", spacing=7)
    assert default.model == named.model == "unrolled"
    assert default.weights_sha256 == named.weights_sha256
    assert named.parameter_count == 643
    for field in ("unrolled", "stream.npz", "643", "INT8", "INT16", "7 samples", "137 clocks", "1 sample/clock"):
        assert field in repr(named)
    with pytest.raises(ValueError, match="Available models: unrolled"):
        dp.fpga.Pipeline(model="unet")
    custom = tmp_path / "custom.npz"
    with np.load(default.weights_path) as archive:
        arrays = dict(archive)
    arrays["b4"][0] += 1
    np.savez(custom, **arrays)
    pipeline = dp.fpga.Pipeline(model="unrolled", weights=custom)
    assert pipeline.weights_sha256 != default.weights_sha256
    config = json.loads((pipeline.export(directory=tmp_path) / "config.json").read_text())
    assert config["model"] == "unrolled"
    assert config["weights"] == "custom.npz"
    assert config["weights_sha256"] == pipeline.weights_sha256
    assert config["parameter_count"] == 643


@pytest.mark.parametrize("sigma", [4, 5, 6, 30])
def test_sharpen_doublet(sigma):
    """Recover a pair with a single maximum and preserve physical units."""
    samples = np.arange(24 * sigma)
    centers = np.array([11, 12.6]) * sigma
    distance = samples[:, None] - centers
    measured = np.exp(-0.5 * (distance / sigma) ** 2) @ [150, 105]
    target = np.exp(-0.5 * (distance / (0.3 * sigma)) ** 2) @ [150, 105]
    trace = dp.Trace(signal=measured * ureg.mV, sampling_rate=2 * ureg.MHz)
    output = dp.deconvolve_waveform(trace=trace, amplitude=0.15 * ureg.V, sigma=(sigma / 2) * ureg.us).m_as("mV")
    assert output.shape == measured.shape
    assert np.min(output) >= 0
    assert np.sqrt(np.mean((output - target) ** 2)) < 5
    for center, height in zip(centers, [150, 105]):
        window = abs(samples - center) < 0.6 * sigma
        assert np.max(output[window]) == pytest.approx(height, rel=0.11)


def test_waveform_clock_and_padding(tmp_path):
    """Check sample alignment, pedestal cancellation and bounded lookahead."""
    pipeline = dp.fpga.Pipeline(model="waveform", baseline=-400)
    assert pipeline.latency == 66
    assert pipeline.resources["lookahead"] == 23
    assert pipeline.resources["accumulator_bound"] < 2**31
    samples = np.arange(300)
    signal = np.exp(-0.5 * ((samples - 120) / 5) ** 2)
    adc = np.rint(4096 * signal).astype(int)
    valid = np.ones(len(adc), bool)
    valid[50:60] = False
    words = pipeline.run(adc=adc - 400, valid=valid)
    np.testing.assert_array_equal(np.flatnonzero(words["valid"]), samples[valid] + 66)
    np.testing.assert_array_equal(words["index"][words["valid"]], samples[valid])
    predicted = words["waveform"][66:]
    assert np.argmax(predicted) == 120
    assert predicted.max() == pytest.approx(4096, rel=0.05)
    trace = dp.Trace(signal=adc / 4096)
    np.testing.assert_array_equal(predicted, dp.deconvolve_waveform(trace=trace, amplitude=1) * 4096)
    changed = adc.copy()
    changed[144:] = 10000
    np.testing.assert_array_equal(predicted[:121], pipeline.run(adc=changed - 400, valid=valid)["waveform"][66:187])
    pipeline.export(directory=tmp_path)
    assert "signed [15:0] waveform" in (tmp_path / "deeppeak.sv").read_text()
    assert json.loads((tmp_path / "config.json").read_text())["model"] == "waveform"


def test_waveform_invalid_input():
    """Reject ambiguous detector options and out-of-range conversion."""
    for settings in (dict(spacing=6), dict(threshold=0)):
        with pytest.raises(ValueError):
            dp.fpga.Pipeline(model="waveform", **settings)
    for amplitude, sigma in [(0, 5), (0.01, 5), (1, 0), (1, 41)]:
        with pytest.raises(ValueError):
            dp.deconvolve_waveform(trace=dp.Trace(signal=np.ones(128)), amplitude=amplitude, sigma=sigma)
