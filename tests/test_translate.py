import importlib
import json
import os
import stat
import subprocess

import pytest
from fastapi.testclient import TestClient

from osint_analyzier import synthesis

SEGMENTS = [
    {"start": 0.0, "end": 2.0, "text": "Wir sind gleich am Bahnhof."},
    {"start": 2.0, "end": 4.0, "text": "Nächster Halt: Innsbruck Hauptbahnhof."},
    {"start": 4.0, "end": 5.0, "text": "Danke."},
]
SPEECH = {"status": "ok", "backend": "faster-whisper", "language": "de", "language_probability": 0.97,
          "segments": SEGMENTS, "transcript": " ".join(s["text"] for s in SEGMENTS), "clues": {}}


def _fake_translator(calls):
    def ask(payload, **kw):
        calls.append((payload, kw))
        idx = [int(line[1:line.index("]")]) for line in payload.splitlines() if line.startswith("[")]
        return {"status": "ok", "backend": "fake",
                "translations": [{"i": i, "en": f"EN {i}"} for i in idx if i != 2] + [{"i": "bad", "en": "x"}]}
    return ask


def test_needs_translation():
    assert synthesis.needs_translation(SPEECH)
    assert not synthesis.needs_translation({**SPEECH, "language": "en"})
    assert not synthesis.needs_translation({**SPEECH, "segments": []})
    assert not synthesis.needs_translation({})


def test_translate_segments_aligns_by_index_and_chunks(monkeypatch):
    calls = []
    monkeypatch.setattr(synthesis, "_ask_claude", _fake_translator(calls))
    monkeypatch.setattr(synthesis, "claude_backend", lambda: "cli")
    monkeypatch.setattr(synthesis, "TRANSLATE_CHUNK_CHARS", 10)    # force one segment per call
    res = synthesis.translate_segments(SEGMENTS, "de")
    assert res["status"] == "ok"
    assert res["segments"] == ["EN 0", "EN 1", None] and res["missing"] == 1
    assert len(calls) == 3
    assert "from de into English" in calls[0][0] and "[0] Wir sind gleich am Bahnhof." in calls[0][0]
    assert calls[0][1]["max_tokens"] == 8000


def test_translate_skipped_without_backend(monkeypatch):
    monkeypatch.setattr(synthesis, "claude_backend", lambda: None)
    assert synthesis.translate_segments(SEGMENTS, "de")["status"] == "skipped"


def test_slim_sends_english_transcript():
    rep = {"detectors": {"speech": {**SPEECH, "translation": {"status": "ok", "segments": ["We are", None, "Thanks"]}}}}
    sp = synthesis._slim(rep)["detectors"]["speech"]
    assert sp["transcript_english"] == "We are Thanks"
    assert "translation" not in sp and "segments" not in sp


@pytest.fixture
def client_with_speech(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    (runs / "r1").mkdir(parents=True)
    (runs / "r1" / "report.json").write_text(json.dumps({"input": {}, "options": {}, "detectors": {"speech": SPEECH}}))
    monkeypatch.setenv("OSINT_ANALYZIER_RUNS", str(runs))
    import osint_analyzier.web.app as webapp

    importlib.reload(webapp)
    return TestClient(webapp.app), runs / "r1" / "report.json"


def test_translate_endpoint_persists(client_with_speech, monkeypatch):
    c, path = client_with_speech
    monkeypatch.setattr(synthesis, "_ask_claude", _fake_translator([]))
    monkeypatch.setattr(synthesis, "claude_backend", lambda: "cli")
    r = c.post("/api/runs/r1/translate")
    assert r.status_code == 200, r.text
    assert r.json()["segments"][:2] == ["EN 0", "EN 1"]
    saved = json.loads(path.read_text())["detectors"]["speech"]["translation"]
    assert saved["status"] == "ok" and saved["source_language"] == "de"


def test_translate_endpoint_rejects_english(client_with_speech):
    c, path = client_with_speech
    rep = json.loads(path.read_text())
    rep["detectors"]["speech"]["language"] = "en"
    path.write_text(json.dumps(rep))
    import osint_analyzier.web.app as webapp

    importlib.reload(webapp)
    assert TestClient(webapp.app).post("/api/runs/r1/translate").status_code == 409


# ------------------------------------------------------------- claude CLI is run as a plain completion

def test_cli_call_is_locked_down(fake_claude, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    seen = {}
    real = subprocess.run

    def spy(cmd, **kw):
        seen.update(kw, cmd=cmd)
        return real(cmd, **kw)

    monkeypatch.setattr(synthesis.subprocess, "run", spy)
    assert synthesis.claude_synthesis({"detectors": {}})["status"] == "ok"
    cmd = seen["cmd"]
    assert cmd[cmd.index("--tools") + 1] == ""
    for flag in ("--strict-mcp-config", "--no-session-persistence", "--disable-slash-commands", "--system-prompt"):
        assert flag in cmd
    assert cmd[cmd.index("--effort") + 1] == synthesis.CLAUDE_CLI_EFFORT
    assert seen["cwd"] != os.getcwd() and seen["stdin"] == subprocess.DEVNULL
    assert synthesis.CLAUDE_CLI_TIMEOUT >= 180


def test_cli_json_envelope_and_error(tmp_path, monkeypatch):
    bindir = tmp_path / "b"
    bindir.mkdir()
    exe = bindir / "claude"
    exe.write_text('#!/bin/sh\necho \'{"type":"result","is_error":false,"result":"{\\"ok\\": 1}"}\'\n')
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}:" + os.environ["PATH"])
    monkeypatch.setenv("OSINT_DISABLE_CLAUDE_CLI", "0")
    assert synthesis.run_claude_cli("hi") == '{"ok": 1}'
    exe.write_text('#!/bin/sh\necho \'{"type":"result","is_error":true,"result":"Not logged in"}\'\n')
    with pytest.raises(RuntimeError, match="Not logged in"):
        synthesis.run_claude_cli("hi")


def test_cli_ignores_gateway_overrides(fake_claude, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "ollama")
    seen = {}
    real = subprocess.run

    def spy(cmd, **kw):
        seen.update(kw)
        return real(cmd, **kw)

    monkeypatch.setattr(synthesis.subprocess, "run", spy)
    assert synthesis.claude_synthesis({"detectors": {}})["status"] == "ok"
    assert "ANTHROPIC_BASE_URL" not in seen["env"] and "ANTHROPIC_AUTH_TOKEN" not in seen["env"]
    assert "PATH" in seen["env"]
    assert synthesis.claude_info()["cli_ignored_env"] == ["ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN"]
    monkeypatch.setenv("OSINT_CLAUDE_CLI_KEEP_ENV", "1")
    assert synthesis.cli_env()[0]["ANTHROPIC_BASE_URL"] == "http://localhost:11434"


def test_cli_failure_reports_real_error_not_warning(tmp_path, monkeypatch):
    bindir = tmp_path / "b"
    bindir.mkdir()
    exe = bindir / "claude"
    exe.write_text("#!/bin/sh\necho '⚠ claude.ai connectors are disabled because ANTHROPIC_API_KEY is set' >&2\n"
                   "echo '{\"type\":\"result\",\"is_error\":true,\"result\":\"Invalid API key · Please run /login\"}'\nexit 1\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}:" + os.environ["PATH"])
    monkeypatch.setenv("OSINT_DISABLE_CLAUDE_CLI", "0")
    with pytest.raises(RuntimeError) as ei:
        synthesis.run_claude_cli("hi")
    msg = str(ei.value)
    assert "Invalid API key" in msg and "connectors are disabled" not in msg and "sign in" in msg
