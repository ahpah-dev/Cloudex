"""Launch interactive clients with a private provider and no initial task."""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

CLIENTS = {
    "codex": "Codex CLI",
    "claude": "Claude Code",
    "opencode": "OpenCode",
    "copilot": "GitHub Copilot CLI",
    "cline": "Cline CLI",
    "kilo": "Kilo Code CLI",
    "qwen": "Qwen Code",
    "pi": "Pi",
    "aider": "Aider",
    "cn": "Continue CLI",
    "vibe": "Mistral Vibe",
}
# Only known entry points. Never execute a shell shim with request data.
BINS = {
    "cn": ["@continuedev/cli/dist/cn.js"],
    "codex": ["@openai/codex/bin/codex.js"],
    "claude": ["@anthropic-ai/claude-code/cli.js"],
    "opencode": ["@opencode/cli/bin/opencode.exe", "opencode-ai/bin/opencode"],
    "cline": ["cline/bin/cline"],
    "copilot": ["@github/copilot/npm-loader.js"],
    "qwen": ["@qwen-code/qwen-code/cli-entry.js", "@qwen-code/qwen-code/cli.js"],
    "pi": [
        "@earendil-works/pi-coding-agent/dist/cli.js",
        "@mariozechner/pi-coding-agent/dist/cli.js",
    ],
    "kilo": ["@kilocode/cli/bin/kilo"],
}


def command(name):
    if name not in CLIENTS or sys.platform != "win32":
        return None
    # Explicit absolute search directories exclude the working directory.
    directories = [Path(p) for p in os.get_exec_path() if Path(p).is_absolute()]
    directories.extend(
        [
            Path.home() / ".local/bin",
            Path.home() / ".pi/agent/bin",
            Path.home() / "AppData/Roaming/npm",
        ]
    )
    node = next((d / "node.exe" for d in directories if (d / "node.exe").is_file()), None)
    for directory in directories:
        exe = directory / (name + ".exe")
        if exe.is_file():
            return [str(exe)]
        if not (directory / (name + ".cmd")).is_file():
            continue
        scripts = [directory / "node_modules" / path for path in BINS.get(name, ())]
        if name == "pi":
            scripts.append(directory / "pi-launcher.js")
        for script in scripts:
            if script.is_file():
                if script.suffix == ".exe":
                    return [str(script)]
                if node:
                    return [str(node), str(script)]
    if name == "kilo":
        matches = (Path.home() / ".vscode/extensions").glob(
            "kilocode.kilo-code-*-win32-*/bin/kilo.exe"
        )
        latest = max(
            matches,
            key=lambda p: tuple(map(int, re.findall(r"\d+", p.parents[1].name))),
            default=None,
        )
        if latest:
            return [str(latest)]
    return None


def inventory():
    return [
        {"id": name, "name": title, "installed": bool(command(name))}
        for name, title in CLIENTS.items()
    ]


def project(path):
    folder = Path(path)
    if not folder.is_absolute() or str(folder).startswith(("//", "\\\\")) or not folder.is_dir():
        raise ValueError("Choose an existing local project folder using its full path.")
    return folder.resolve()


def profile(name, port, token, window, home):
    """Return non-shell arguments, environment overrides and optional setup arguments."""
    base = f"http://127.0.0.1:{port}"
    api = base + "/v1"
    limit = {"context": window, "output": min(131072, window // 2)}
    env = {"CLOUDEX_API_KEY": token}
    setup = None
    if name == "codex":
        options = {
            "model_provider": "cloudex",
            "model_providers.cloudex.name": "Cloudex",
            "model_providers.cloudex.base_url": api,
            "model_providers.cloudex.env_key": "CLOUDEX_API_KEY",
            "model_providers.cloudex.wire_api": "responses",
            "model_context_window": window,
            "model_auto_compact_token_limit": int(window * 0.75),
            "model_reasoning_effort": "low",
            "check_for_update_on_startup": False,
            "analytics.enabled": False,
        }
        args = ["--model", "cloudex"]
        for key, value in options.items():
            args.extend(["-c", key + "=" + json.dumps(value)])
        env["CODEX_HOME"] = str(home)
    elif name == "claude":
        args = ["--model", "cloudex"]
        env.update(
            ANTHROPIC_BASE_URL=base,
            ANTHROPIC_AUTH_TOKEN=token,
            ANTHROPIC_MODEL="cloudex",
            ANTHROPIC_DEFAULT_SONNET_MODEL="cloudex",
            ANTHROPIC_DEFAULT_HAIKU_MODEL="cloudex",
            ANTHROPIC_DEFAULT_OPUS_MODEL="cloudex",
            CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
            CLAUDE_CONFIG_DIR=str(home),
            CLAUDE_CODE_MAX_OUTPUT_TOKENS=str(limit["output"]),
        )
    elif name in ("opencode", "kilo"):
        modern = name == "opencode" and "opencode-ai" not in " ".join(command(name) or [])
        config = {"model": "cloudex/cloudex"}
        settings = {"baseURL": api, "apiKey": "{env:CLOUDEX_API_KEY}"}
        if modern:
            config["providers"] = {
                "cloudex": {
                    "name": "Cloudex",
                    "package": "@opencode/ai/providers/openai-compatible",
                    "settings": settings,
                    "models": {
                        "cloudex": {
                            "limit": limit,
                            "capabilities": {"tools": True, "input": ["text"], "output": ["text"]},
                        }
                    },
                }
            }
            args = ["--standalone"]
        else:
            config["provider"] = {
                "cloudex": {
                    "name": "Cloudex",
                    "npm": "@ai-sdk/openai-compatible",
                    "options": settings,
                    "models": {"cloudex": {"name": "Cloudex", "limit": limit}},
                }
            }
            args = ["--model", "cloudex/cloudex"]
        env.update(
            OPENCODE_CONFIG_CONTENT=json.dumps(config),
            OPENCODE_DISABLE_MODELS_FETCH="1",
            OPENCODE_DISABLE_AUTOUPDATE="1",
        )
        if name == "kilo":
            env["KILO_CONFIG_CONTENT"] = json.dumps(config)
    elif name == "copilot":
        args = ["--model", "cloudex"]
        env.update(
            COPILOT_HOME=str(home),
            COPILOT_MODEL="cloudex",
            COPILOT_OFFLINE="true",
            COPILOT_PROVIDER_TYPE="openai",
            COPILOT_PROVIDER_API_KEY=token,
            COPILOT_PROVIDER_BASE_URL=api,
        )
    elif name == "cline":
        common = ["--config", str(home), "--data-dir", str(home)]
        setup = ["auth", "-p", "openai", "-b", api, "-k", token, "-m", "cloudex", *common]
        args = [
            "--tui",
            "--auto-approve",
            "false",
            "--provider",
            "openai-compatible",
            "--model",
            "cloudex",
            *common,
        ]
    elif name == "qwen":
        env.update(OPENAI_API_KEY=token, OPENAI_BASE_URL=api)
        args = ["--auth-type", "openai", "--openai-base-url", api, "--model", "cloudex"]
    elif name == "pi":
        env["PI_CODING_AGENT_DIR"] = str(home)
        provider = {
            "baseUrl": api,
            "api": "openai-completions",
            "apiKey": "$CLOUDEX_API_KEY",
            "models": [
                {
                    "id": "cloudex",
                    "name": "Cloudex",
                    "contextWindow": window,
                    "maxTokens": limit["output"],
                }
            ],
        }
        (home / "models.json").write_text(
            json.dumps({"providers": {"cloudex": provider}}), encoding="utf-8"
        )
        args = ["--provider", "cloudex", "--model", "cloudex"]
    elif name == "cn":
        path = home / "config.yaml"
        # JSON is valid YAML and keeps arbitrary credentials correctly quoted.
        config = {
            "name": "Cloudex",
            "version": "1.0.0",
            "schema": "v1",
            "models": [
                {
                    "name": "Cloudex",
                    "provider": "openai",
                    "apiBase": api,
                    "apiKey": token,
                    "model": "cloudex",
                    "roles": ["chat", "edit", "apply"],
                    "capabilities": ["tool_use"],
                    "defaultCompletionOptions": {
                        "contextLength": window,
                        "maxTokens": limit["output"],
                    },
                }
            ],
        }
        path.write_text(json.dumps(config), encoding="utf-8")
        args = ["--config", str(path)]
    elif name == "vibe":
        env["VIBE_HOME"] = str(home)
        (home / "config.toml").write_text(
            f"""active_model = "cloudex"
enable_telemetry = false

[[providers]]
name = "cloudex"
api_base = "{api}"
api_key_env_var = "CLOUDEX_API_KEY"
api_style = "openai"
backend = "generic"

[[models]]
name = "cloudex"
provider = "cloudex"
alias = "cloudex"
max_context_length = {window}
""",
            encoding="utf-8",
        )
        args = []
    elif name == "aider":
        env.update(OPENAI_API_BASE=api, OPENAI_API_KEY=token)
        args = ["--model", "openai/cloudex", "--no-check-update", "--no-analytics"]
    else:
        raise ValueError("Unknown coding agent.")
    return args, env, setup


def windows_terminal():
    # Prefer the user's selected app execution alias, including Terminal Preview.
    apps = (
        Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
        / "Microsoft/WindowsApps"
    )
    for directory in (
        apps,
        apps / "Microsoft.WindowsTerminal_8wekyb3d8bbwe",
        apps / "Microsoft.WindowsTerminalPreview_8wekyb3d8bbwe",
    ):
        alias = directory / "wt.exe"
        if alias.is_file():
            return str(alias)
    return None


def open_terminal(name, argv, folder, env):
    terminal = windows_terminal()
    if terminal:
        # wt parses its arguments a second time. Preserve literal TOML quotes in
        # Codex overrides and escape WT's command separator. Keep user-supplied
        # project paths out of this parser entirely by inheriting cwd via -d .
        args = [arg.replace('"', r"\"").replace(";", r"\;") for arg in argv]
        cmd = [
            terminal,
            "-w",
            "new",
            "new-tab",
            "--title",
            "Cloudex · " + CLIENTS[name],
            "--suppressApplicationTitle",
            "-d",
            ".",
            "--",
            *args,
        ]
        try:
            subprocess.Popen(cmd, cwd=folder, env=env, creationflags=subprocess.CREATE_NO_WINDOW)
            return "Windows Terminal"
        except FileNotFoundError:
            # App execution aliases can disappear during a Store update.
            pass
    subprocess.Popen(argv, env=env, cwd=folder, creationflags=subprocess.CREATE_NEW_CONSOLE)
    return "system console"


def launch(name, folder, port, token, window):
    executable = command(name)
    if not executable:
        raise ValueError("Install the CLI on Windows and restart Cloudex to detect it.")
    root = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local/share")) / "Cloudex" / "Agents"
    root.mkdir(parents=True, exist_ok=True)
    home = Path(tempfile.mkdtemp(prefix=name + "-", dir=root))
    args, extra, setup = profile(name, port, token, window, home)
    env = os.environ.copy()
    for key in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "COPILOT_PROVIDER_API_KEY_COMMAND",
        "COPILOT_PROVIDERS_CONFIG",
        "COPILOT_PROVIDER_HEADERS",
        "OPENCODE_CONFIG",
        "CLINE_BIN_PATH",
    ):
        env.pop(key, None)
    env.update(extra)
    if setup:
        result = subprocess.run(
            executable + setup,
            check=False,
            env=env,
            cwd=home,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=20,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if result.returncode:
            raise RuntimeError(
                "Cline could not configure its isolated provider. Check your CLI version."
            )
    return open_terminal(name, executable + args, folder, env)
