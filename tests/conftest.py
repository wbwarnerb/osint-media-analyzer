import os

import pytest

from osint_analyzier.audio import write_wav
from osint_analyzier.synthetic import make_test_signal


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("OSINT_ANALYZIER_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OSINT_ALLOW_CLAUDE_CLI", "0")


@pytest.fixture(scope="session")
def synth_60(tmp_path_factory):
    y, sr = make_test_signal(duration=60, grid=60)
    p = tmp_path_factory.mktemp("data") / "synthetic_60hz_aircraft.wav"
    write_wav(p, y, sr)
    return p


@pytest.fixture(scope="session")
def synth_50(tmp_path_factory):
    y, sr = make_test_signal(duration=40, grid=50, aircraft=False)
    p = tmp_path_factory.mktemp("data") / "synthetic_50hz.wav"
    write_wav(p, y, sr)
    return p
