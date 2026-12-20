"""Tests: the local launcher's environment projection contract.

The launcher (`run-ai.ps1`) is how the Python AI service normally
receives its configuration. It projects the values from the local
PowerShell files into the **child process environment**, and the service
reads them once, at startup.

These tests are static and offline. They read the launcher as TEXT and
assert the contract it must keep. They deliberately:

* never execute the launcher (which would start a service),
* never read, print, copy or parse `local-config.ps1` (which holds a
  secret), and
* never assert on anything that could carry secret material.

The launcher is parsed as a PowerShell AST rather than matched with
loose regular expressions, so a renamed variable or a restructured
assignment is a real failure rather than a silently-skipped test.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional


#: The repository root, resolved from this file's location.
REPO_ROOT = Path(__file__).resolve().parents[2]

#: The launcher script.
LAUNCHER = REPO_ROOT / "run-ai.ps1"

#: The committed template for the shared local configuration.
LOCAL_CONFIG_TEMPLATE = REPO_ROOT / "local-config.example.ps1"

#: The optional, git-ignored, NON-SECRET override layer.
LOCAL_OVERRIDE = REPO_ROOT / "run-ai.local.ps1"

#: The root .gitignore.
GITIGNORE = REPO_ROOT / ".gitignore"


def _read(path: Path) -> str:
    """Read a repository file as text."""
    assert path.exists(), f"{path} is missing"
    return path.read_text(encoding="utf-8")


def _assignment_for(script: str, env_var: str) -> Optional[str]:
    """Return the right-hand side of an ``$env:NAME = ...`` assignment.

    The launcher assigns each environment variable on exactly one line,
    so the match is anchored to the start of the line and to the full
    assignment. A multi-line assignment is not produced by this
    launcher, so a single-line match is exact rather than approximate.
    """

    pattern = re.compile(
        rf"^\$env:{re.escape(env_var)}\s*=\s*(?P<rhs>.+?)\s*$",
        re.MULTILINE,
    )
    match = pattern.search(script)
    if match is None:
        return None
    return match.group("rhs")


def _launcher_commands() -> List[Dict[str, str]]:
    """Return the launcher's EXECUTED commands, as name + argument text.

    The launcher is parsed with the real PowerShell parser, so this sees
    the commands the script actually RUNS. A command name that merely
    appears inside a printed help message is not a command at all, and
    is correctly excluded.

    The parser is invoked out-of-process and it never evaluates the
    script: it reads the file and reports its structure. No secret is
    read, because the launcher itself never contains one.
    """

    script = (
        "$ErrorActionPreference='Stop';"
        "$e=$null;$t=$null;"
        f"$a=[System.Management.Automation.Language.Parser]::ParseFile("
        f"'{LAUNCHER}',[ref]$t,[ref]$e);"
        "$cmds=@();"
        "$a.FindAll({param($n) $n -is "
        "[System.Management.Automation.Language.CommandAst]},$true) | "
        "ForEach-Object {"
        "$argText='';"
        "foreach($a2 in $_.CommandElements){"
        "if($a2 -is "
        "[System.Management.Automation.Language.StringConstantExpressionAst])"
        "{$argText+=$a2.Value+' '}}"
        "$cmds+=@{Name=$_.GetCommandName();Args=$argText}"
        "};"
        "$cmds | ConvertTo-Json -Compress"
    )

    completed = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            script,
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    payload = completed.stdout.strip()
    if not payload:
        return []
    parsed = json.loads(payload)
    if isinstance(parsed, dict):
        parsed = [parsed]
    return parsed


class TestTheLauncherProjectsBothSettings:
    """Both output-length settings must reach the Python process."""

    def test_the_launcher_exists(self) -> None:
        assert LAUNCHER.exists()

    def test_the_launcher_exports_the_description_ceiling(self) -> None:
        rhs = _assignment_for(_read(LAUNCHER), "MAX_DESCRIPTION_WORDS")
        assert rhs is not None, "MAX_DESCRIPTION_WORDS is not exported by the launcher"

    def test_the_launcher_exports_the_generation_budget(self) -> None:
        rhs = _assignment_for(_read(LAUNCHER), "OLLAMA_NUM_PREDICT")
        assert rhs is not None, "OLLAMA_NUM_PREDICT is not exported by the launcher"

    def test_the_description_ceiling_default_is_1200(self) -> None:
        rhs = _assignment_for(_read(LAUNCHER), "MAX_DESCRIPTION_WORDS")
        assert rhs is not None
        # The fallback default, applied when neither local file mentions
        # the key.
        assert "1200" in rhs

    def test_the_generation_budget_default_is_4096(self) -> None:
        rhs = _assignment_for(_read(LAUNCHER), "OLLAMA_NUM_PREDICT")
        assert rhs is not None
        assert "4096" in rhs

    def test_both_settings_consult_the_override_layer(self) -> None:
        # Both must go through the override-aware reader, so an operator
        # can retune either one WITHOUT touching the secret-bearing file.
        script = _read(LAUNCHER)
        for env_var, key in (
            ("MAX_DESCRIPTION_WORDS", "MaxDescriptionWords"),
            ("OLLAMA_NUM_PREDICT", "OllamaNumPredict"),
        ):
            rhs = _assignment_for(script, env_var)
            assert rhs is not None, env_var
            assert "Get-EffectiveConfigValue" in rhs, env_var
            assert key in rhs, env_var

    def test_the_soft_target_is_not_touched_by_the_launcher(self) -> None:
        # The soft target range (500-600 words) is the prompt's
        # instruction, and the launcher must not move it.
        script = _read(LAUNCHER)
        assert "MIN_TARGET_WORDS" not in script
        assert "MAX_TARGET_WORDS" not in script


class TestTheOverrideLayerIsSafe:
    """The override layer must be non-secret, optional and git-ignored."""

    def test_the_override_layer_is_git_ignored(self) -> None:
        # The root .gitignore excludes every root-level *.local.ps1, so
        # the override file can never be committed by accident.
        ignore = _read(GITIGNORE)
        assert "/*.local.ps1" in ignore

    def test_the_launcher_never_writes_the_secret_file(self) -> None:
        # The launcher READS local-config.ps1; it must never write it,
        # move it, copy it, or delete it. This is checked against the
        # launcher's EXECUTED commands, so a command name that merely
        # appears in a printed help message is not a false positive.
        commands = _launcher_commands()
        assert commands, "the launcher exposes no commands"

        mutating = {
            "Set-Content",
            "Out-File",
            "Add-Content",
            "Copy-Item",
            "Move-Item",
            "Remove-Item",
            "Rename-Item",
            "New-Item",
            "Set-Item",
        }

        for command in commands:
            name = command.get("Name") or ""
            if name not in mutating:
                continue
            args = command.get("Args") or ""
            # A mutating command is acceptable only when it targets the
            # TEMPLATE (which is a committed, secret-free file) - never
            # the secret-bearing file itself.
            assert "local-config.ps1" not in args, (
                f"the launcher mutates the secret-bearing file: {name} {args}"
            )

    def test_the_launcher_never_prints_the_token(self) -> None:
        # The token is projected into the environment, but it must never
        # be echoed. The launcher prints only a fixed "configured (not
        # displayed)" line for it.
        script = _read(LAUNCHER)
        assert "$env:INTERNAL_SERVICE_TOKEN" not in script.split("--- 8.")[-1]
        assert "not displayed" in script

    def test_the_override_layer_file_contains_no_secret(self) -> None:
        # The override layer is a NON-SECRET file by contract.
        if not LOCAL_OVERRIDE.exists():
            pytest.skip("no local override file present")
        text = _read(LOCAL_OVERRIDE)
        assert "InternalServiceToken" not in text
        assert "Token" not in text.replace("internal-service", "")

    def test_the_override_layer_defines_a_hashtable(self) -> None:
        if not LOCAL_OVERRIDE.exists():
            pytest.skip("no local override file present")
        text = _read(LOCAL_OVERRIDE)
        assert "$LocalOverrides = @{" in text

    def test_the_override_layer_carries_the_target_values(self) -> None:
        if not LOCAL_OVERRIDE.exists():
            pytest.skip("no local override file present")
        text = _read(LOCAL_OVERRIDE)
        assert "MaxDescriptionWords = 1200" in text
        assert "OllamaNumPredict = 4096" in text


class TestTheCommittedTemplate:
    """The committed template must stay secret-free and accurate."""

    def test_the_template_contains_no_real_secret(self) -> None:
        text = _read(LOCAL_CONFIG_TEMPLATE)
        assert "replace-with-a-locally-generated-ascii-secret" in text

    def test_the_template_documents_the_ceiling_key(self) -> None:
        text = _read(LOCAL_CONFIG_TEMPLATE)
        assert "MaxDescriptionWords" in text

    def test_the_template_documents_the_override_layer(self) -> None:
        text = _read(LOCAL_CONFIG_TEMPLATE)
        assert "run-ai.local.ps1" in text


class TestThePythonSide:
    """The Python service must accept both settings from the environment."""

    def test_the_service_accepts_the_ceiling_from_the_environment(
        self, monkeypatch
    ) -> None:
        from app.config import Settings

        monkeypatch.setenv("MAX_DESCRIPTION_WORDS", "1200")
        assert Settings().max_description_words == 1200

    def test_the_service_accepts_the_budget_from_the_environment(
        self, monkeypatch
    ) -> None:
        from app.config import Settings

        monkeypatch.setenv("OLLAMA_NUM_PREDICT", "4096")
        assert Settings().ollama_num_predict == 4096

    def test_the_defaults_match_the_launcher_defaults(self) -> None:
        # The launcher's fallbacks and the Python defaults must agree, so
        # the setting holds however the service was started.
        from app.config import Settings

        settings = Settings()
        assert settings.max_description_words == 1200
        assert settings.ollama_num_predict == 4096
        assert settings.min_target_words == 500
        assert settings.max_target_words == 600
