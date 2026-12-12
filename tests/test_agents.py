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
    assert (
        agents.launch("claude", agents.project(str(folder)), 47831, "session", 16384)
        == "system console"
    )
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


@pytest.mark.parametrize("alias_dir", ["", "Microsoft.WindowsTerminalPreview_8wekyb3d8bbwe"])
def test_terminal_preserves_local_provider_and_working_directory(tmp_path, monkeypatch, alias_dir):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    terminal = tmp_path / "Microsoft/WindowsApps" / alias_dir / "wt.exe"
    terminal.parent.mkdir(parents=True)
    terminal.touch()
    folder = tmp_path / "coding & project; new-tab"
    folder.mkdir()
    calls = []
    monkeypatch.setattr(agents, "command", lambda _: ["node.exe", "path with spaces/codex.js"])
    monkeypatch.setattr(agents.subprocess, "CREATE_NO_WINDOW", 42, raising=False)
    monkeypatch.setattr(
        agents.subprocess, "Popen", lambda argv, **kwargs: calls.append((argv, kwargs))
    )
    assert agents.launch("codex", folder, 47831, "session-key", 16384) == "Windows Terminal"
    ((argv, opts),) = calls
    assert argv[:4] == [str(terminal), "-w", "new", "new-tab"]
    assert argv[argv.index("-d") + 1] == "."
    assert opts["cwd"] == folder and str(folder) not in argv
    assert argv[argv.index("--") + 1 :][:2] == ["node.exe", "path with spaces/codex.js"]
    assert r"model_providers.cloudex.base_url=\"http://127.0.0.1:47831/v1\"" in argv
    assert opts["env"]["CLOUDEX_API_KEY"] == "session-key" and "session-key" not in str(argv)
    assert not opts.get("shell") and opts["creationflags"] == 42
