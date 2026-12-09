"""The agent's provider settings: the argument, then the config file, then the environment.

A provider is built from four values (API key, model, base URL, reasoning effort).
Each one comes from the first of these that has it:

1. the argument of :class:`~matsimpy.ai.provider.DeepSeekProvider` (``-k``, ``--model``,
   ``--base-url`` and ``--effort`` on the ``matsimpy-ai`` command line),
2. ``ai.provider.<name>`` in ``~/.matsimpy/config.yaml``, which ``matsimpy-ai config``
   writes,
3. the environment variable (``DEEPSEEK_API_KEY``, ``MATSIMPY_AI_MODEL``,
   ``MATSIMPY_AI_BASE_URL``, ``MATSIMPY_AI_EFFORT``),
4. the built-in default.

The file wins over the environment: a key stored once with ``matsimpy-ai config`` is
the one the agent uses in every shell.  ``matsimpy-ai config`` prints the setting and
its source, and ``--unset-api-key`` hands the choice back to the environment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from ..config import ConfigManager

__all__ = ["CONFIG_KEYS", "ENV_VARS", "ProviderSettings"]

ENV_VARS = {
    "api_key": "DEEPSEEK_API_KEY",
    "model": "MATSIMPY_AI_MODEL",
    "base_url": "MATSIMPY_AI_BASE_URL",
    "reasoning_effort": "MATSIMPY_AI_EFFORT",
}
"""Environment variable that supplies each setting."""

CONFIG_KEYS = {name: f"ai.provider.{name}" for name in ENV_VARS}
"""Key of each setting in ``config.yaml``."""

_FIELDS = tuple(ENV_VARS)


@dataclass(frozen=True)
class ProviderSettings:
    """The provider settings that were found, and where each of them came from.

    ``sources`` maps a setting's name to ``'$DEEPSEEK_API_KEY'``, ``'config.yaml'`` or
    ``'default'``.  A setting that is not found is ``None``, and the provider falls back
    to its own default (the key has none: without it no request can be sent).
    """

    api_key: str | None = None
    model: str | None = None
    base_url: str | None = None
    reasoning_effort: str | None = None
    sources: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, environ: Mapping[str, str] | None = None,
             config_dir: str | Path | None = None) -> ProviderSettings:
        """Read each setting from the config file, else from ``environ``.

        Args:
            environ: Environment to read when the file has no value; default
                ``os.environ``.  Pass ``{}`` to ignore the environment.
            config_dir: Directory holding ``config.yaml``; default ``~/.matsimpy``.
                A missing file is created, and one written before a setting existed is
                completed with the shipped default, so the file stays a full record.
        """
        environ = os.environ if environ is None else environ
        directory = Path(config_dir) if config_dir is not None else None
        # auto_create also writes the keys a newer version added, so the file always
        # documents the settings this class reads (0.12 has no ai.provider).
        config = ConfigManager(config_dir=directory)
        values: dict[str, str | None] = {}
        sources: dict[str, str] = {}
        for name in _FIELDS:
            value = _clean(config.get(CONFIG_KEYS[name]))
            source = "config.yaml"
            if value is None:
                value = _clean(environ.get(ENV_VARS[name]))
                source = f"${ENV_VARS[name]}"
            if value is None:
                source = "default"
            values[name] = value
            sources[name] = source
        return cls(sources=sources, **values)


def _clean(value: object) -> str | None:
    """A stripped string, or ``None`` for anything empty or not a string."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None
