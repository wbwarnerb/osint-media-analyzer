import os

import pytest

from osint_analyzier.audio import write_wav
from osint_analyzier.synthetic import make_test_signal


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("OSINT_ANALYZIER_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OSINT_DISABLE_CLAUDE_CLI", "1")  # tests opt in with a fake claude on PATH
    monkeypatch.setenv("OSINT_ENF_CACHE", str(tmp_path / "enfcache"))
    monkeypatch.setenv("OSINT_ENF_OFFLINE", "1")         # grid logs are never downloaded in tests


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


@pytest.fixture
def fake_claude(tmp_path, monkeypatch):
    """A fake `claude` executable on PATH.

    It `cat`s stdin first: if the caller leaves stdin open the test hangs (like the real CLI did).
    It records its argv and answers with a fenced JSON synthesis.
    """
    import stat

    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    log = tmp_path / "claude_args.txt"
    script = bindir / "claude"
    script.write_text(f"""#!/bin/sh
cat >/dev/null
printf '%s\\n' "$@" > {log}
cat <<'EOF'
Here is my analysis:
```json
{{"hypotheses":[{{"rank":1,"location":"Pacific Northwest, USA","granularity":"region","confidence":0.6,"reasoning":"60 Hz","supporting_evidence":["60 Hz"],"conflicting_evidence":[]}}],"overall_assessment":"US-like","recommended_next_steps":["check ADS-B"]}}
```
EOF
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}:" + os.environ["PATH"])
    monkeypatch.setenv("OSINT_DISABLE_CLAUDE_CLI", "0")
    return log
