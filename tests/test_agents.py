"""No agent binaries, accounts or networks required."""

import json

import pytest

from cloudex import agents


@pytest.mark.parametrize("client", agents.CLIENTS)
def test_agent_profile(client, tmp_path, monkeypatch):
    monkeypatch.setattr(agents, "command", lambda _: ["agent"])
    args, env, setup = agents.profile(client, 47831, "local-session", 16384, tmp_path)
    data = json.dumps([args, env, setup])
    for file in tmp_path.iterdir():
        data += file.read_text()
    assert "127.0.0.1:47831" in data and "cloudex" in data
    assert env["CLOUDEX_API_KEY"] == "local-session"
    assert "--yolo" not in data and "--auto" not in args
    if client == "pi":
        provider = json.loads((tmp_path / "models.json").read_text())["providers"]["cloudex"]
        assert provider["apiKey"] == "$CLOUDEX_API_KEY"
    if client == "codex":
        assert "responses" in data and env["CODEX_HOME"] == str(tmp_path)
    if client == "cline":
        assert args[args.index("--auto-approve") + 1] == "false"
        assert str(tmp_path) in setup and str(tmp_path) in args


def test_agent_launch_is_scoped(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "existing")
    monkeypatch.setattr(agents, "command", lambda name: ["agent.exe"] if name == "claude" else None)
    calls = []
    monkeypatch.setattr(agents.subprocess, "CREATE_NEW_CONSOLE", 123, raising=False)
    monkeypatch.setattr(agents.subprocess, "Popen", lambda *a, **kw: calls.append((a, kw)))
    folder = tmp_path / "project & spaces"
    folder.mkdir()
    agents.launch("claude", agents.project(str(folder)), 47831, "session", 16384)
    (cmd,), opts = calls.pop()
    assert cmd == ["agent.exe", "--model", "cloudex"]
    assert opts["cwd"] == folder.resolve() and opts["creationflags"] == 123
    assert "ANTHROPIC_API_KEY" not in opts["env"]
    assert opts["env"]["ANTHROPIC_AUTH_TOKEN"] == "session"
    assert not opts.get("shell")
    with pytest.raises(ValueError):
        agents.project("../relative")
    with pytest.raises(ValueError):
        agents.launch("arbitrary", tmp_path, 47831, "session", 4096)
    assert not calls
