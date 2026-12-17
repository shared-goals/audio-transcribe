"""Release version consistency guard across Python, Rust and installer metadata."""

import re
import tomllib
from pathlib import Path

import audio_transcribe

ROOT = Path(__file__).resolve().parents[1]


def _toml_package_version(relative: str, section: str) -> str:
    data = tomllib.loads((ROOT / relative).read_text(encoding="utf-8"))
    return str(data[section]["version"])


def _install_sh_versions() -> tuple[str, str]:
    text = (ROOT / "install.sh").read_text(encoding="utf-8")
    comment = re.search(r"Install a specific release \(default: ([^)]+)\)", text)
    default = re.search(r'VERSION="\$\{AUDIO_TRANSCRIBE_VERSION:-([^}]+)\}"', text)
    assert comment is not None, "install.sh header comment has no default version"
    assert default is not None, "install.sh has no AUDIO_TRANSCRIBE_VERSION default"
    return comment.group(1), default.group(1)


def test_release_version_is_consistent_everywhere() -> None:
    version = audio_transcribe.__version__
    assert _toml_package_version("pyproject.toml", "project") == version
    assert _toml_package_version("rust/Cargo.toml", "package") == version
    assert _toml_package_version("desktop/Cargo.toml", "package") == version
    assert _toml_package_version("service/Cargo.toml", "package") == version
    assert _install_sh_versions() == (version, version)
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(rf"^## \[{re.escape(version)}\] - \d{{4}}-\d{{2}}-\d{{2}}$", changelog, re.MULTILINE)
