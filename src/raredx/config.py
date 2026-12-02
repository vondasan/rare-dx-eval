"""Load config/study.toml and resolve paths relative to the repo root."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PLACEHOLDER = "REPLACE_ME"


@dataclass(frozen=True)
class Config:
    raw: dict
    root: Path

    def __getitem__(self, key):
        return self.raw[key]

    def path(self, key: str) -> Path:
        return self.root / self.raw["paths"][key]

    @property
    def seed(self) -> int:
        return int(self.raw["study"]["seed"])

    def system(self, name: str) -> dict:
        """System settings; `model` is overridden by the env var named in `model_env`, if set and non-empty."""
        try:
            sc = dict(self.raw["systems"][name])
        except KeyError as e:
            raise KeyError(f"unknown system {name!r}; known: {list(self.raw['systems'])}") from e
        if sc.get("model_env") and os.environ.get(sc["model_env"]):
            sc["model"] = os.environ[sc["model_env"]]
        return sc

    def assert_runnable(self, name: str) -> None:
        """Refuse to run a system whose model id is still a placeholder."""
        model = self.system(name).get("model", "")
        if not model or PLACEHOLDER in model:
            raise ValueError(
                f"systems.{name}.model is {model!r}. Set the exact model id in config/study.toml "
                "before running (and record it in docs/DEVIATIONS.md if it changes later)."
            )


def load_env(path: Path) -> dict[str, str]:
    """Minimal .env reader (KEY=VALUE, # comments, optional quotes). Never overrides variables
    already set in the shell. Returns the keys it set (values are not logged)."""
    loaded = {}
    if not path.exists():
        return loaded
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v
            loaded[k] = v
    return loaded


def load_config(path: str | Path | None = None, root: Path | None = None, env: bool = True) -> Config:
    root = root or REPO_ROOT
    if env:
        load_env(root / ".env")
    path = Path(path) if path else root / "config" / "study.toml"
    with open(path, "rb") as f:
        return Config(raw=tomllib.load(f), root=root)
