"""Live public-API smoke tests. Run with:  pytest -m network"""
import pytest

from osint_analyzier.detectors import adsb, gbif

pytestmark = pytest.mark.network


def test_gbif_live():
    r = gbif.species_range("Turdus merula")
    assert r["status"] == "ok" and r["countries"]


def test_airplanes_live():
    out = adsb.fetch_aircraft(47.45, -122.31, 40, sources=("airplanes.live",))
    assert "aircraft" in out
