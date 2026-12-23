"""Instrument replay, compressed CNN output and held-out comparisons."""

import numpy as np
import pytest
from TypedUnit import ureg
import DeepPeak as dp


@pytest.fixture
def instrument():
    """Independent 2 MHz calibration with a 5-sample Gaussian width."""
    samples = np.arange(1280)
    values = 3 + 100 * np.exp(-0.5 * ((samples % 80 - 40) / 5) ** 2) + np.random.default_rng(16).normal(0, 2, len(samples))
    return dp.Instrument.from_trace(trace=dp.Trace(signal=values * ureg.mV, sampling_rate=2 * ureg.MHz))


@pytest.mark.parametrize("shape,noise", [("gaussian", "white"), ("empirical", "measured"), ("lorentzian", "pink"), ("voigt", "shot"), ("asymmetric", "impulsive"), ("gaussian", "correlated")])
def test_forward_model(instrument, shape, noise):
    """Check acquisition provenance, paired truth and repeatability."""
    settings = dict(n_signals=16, seed=491, shape=shape, noise_model=noise, event_count=2, ratio=0.01, separation=8)
    dataset = instrument.simulate(**settings)
    np.testing.assert_array_equal(dataset.signals, instrument.simulate(**settings).signals)
    assert np.isfinite(dataset.signals).all()
    np.testing.assert_array_equal(dataset.labels.sum(1), 2)
    truth = dataset.events[0]
    assert np.diff(truth.positions).item() == pytest.approx(8)
    assert truth.heights[1] / truth.heights[0] == pytest.approx(0.01)
    if shape == "gaussian":
        expected = np.exp(-0.5 * ((np.arange(128)[:, None] - truth.positions) / truth.widths) ** 2) @ truth.heights
        np.testing.assert_allclose(dataset.clean_signals[0], expected)
    train, validation, test = dataset.split()
    assert not set(train.acquisition) & set(validation.acquisition)
    assert not set(test.acquisition) & set(train.acquisition)


def test_adc_and_empty(instrument):
    """Missing codes must stay unreachable even when the input clips."""
    from dataclasses import replace

    adc = replace(instrument, bit_depth=8, voltage_range=(0 * ureg.V, 0.2 * ureg.V), missing_codes=(4, 5))
    data = adc.simulate(n_signals=5, event_count=0)
    assert not data.labels.any()
    codes = data.signals * 255 / 0.2
    assert not np.isin(codes.round(), [4, 5]).any()
    np.testing.assert_allclose(codes, np.round(codes), atol=1e-10)
    dense = adc.simulate(n_signals=5, max_events=30, event_count=30)
    assert dense.signals.max() <= 0.2 and dense.labels.sum() == 150


@pytest.mark.parametrize("profile,budget,latency", [("nano", 64, 35), ("standard", 256, 65), ("precision", 768, 90)])
@pytest.mark.parametrize("sigma", [3.5, 5, 9])
def test_six_heads(profile, budget, latency, sigma):
    """Match all heads to the cycle reference at three width settings."""
    model = dp.models.WaveformV4(profile=profile, sigma=sigma)
    core = model.to_fpga(max_multipliers=budget)
    if sigma == 5:
        assert core.latency <= latency
    samples = np.arange(240)
    adc = np.rint(4096 * np.exp(-0.5 * ((samples - 120) / sigma) ** 2)).astype(int)
    trace = dp.Trace(signal=adc / 4096, sampling_rate=2e6)
    result = model.deconvolve(trace)
    words = core.run(adc=adc)
    for name in core.heads:
        if name == "width_ratio":
            data = result.local_width / sigma
        elif name == "waveform":
            data = result.output
        else:
            data = getattr(result, name)
        np.testing.assert_allclose(words[name][core.latency :], 4096 * data)
    if sigma == 5 and profile == "precision":
        assert abs(result.output.argmax() - 120) <= 1
        assert abs(result.local_width[120] - 5) < 1
    with pytest.raises(ValueError, match="limits"):
        model.to_fpga(max_latency=1)


def test_instrument_report(instrument):
    """Check matched acquisition study against simple references."""
    report = dp.Benchmark(instrument=instrument, models=["precision", "wiener", "fit", "sparse", "scientific"], separation=(6, 10), trials=3).run()
    table = report.results
    assert (table.lower <= table.joint + 1e-12).all() and (table.joint <= table.upper + 1e-12).all()
    assert table.bound.min() > 0
    assert table[table.axis == "nominal"].shape[0] == 5
    assert table[table.model == "scientific"].latency.isna().all()
    assert table[table.model == "v4-precision"].products.max() <= 768


def test_custom_training(instrument):
    """Check reproducible export of a student trained only on synthetic train groups."""
    pytest.importorskip("tensorflow")
    train, _, test = instrument.simulate(n_signals=40, seed=188).split()
    model = dp.models.WaveformV4.train(dataset=train, profile="nano", steps=4)
    result = model.deconvolve(test[0])
    assert np.isfinite(result.output).all()
    assert model.to_fpga().weights_sha256 != dp.Model.pretrained(name="nano", instrument=instrument).to_fpga().weights_sha256


def test_calibrated_offline_models(instrument):
    """Use physical calibration and retain the identity of each neural checkpoint."""
    trace = instrument.simulate(n_signals=1, seed=487, event_count=2, separation=10)[0]
    for name in ("scientific", "scientific-gaussian", "streaming"):
        model = dp.Model.pretrained(name=name, instrument=instrument)
        result = model.deconvolve(trace)
        assert result.model == ("v3-precision" if name == "streaming" else name)
        assert result.deconvolved.m_as("mV").max() > 50
