"""
Configuration manager for MatSimPy.

Handles loading, saving, and accessing global configuration.
"""

import copy
import os
import yaml
from pathlib import Path
from typing import Any, Dict, Optional
from .defaults import get_default_config
from .utils import (
    expand_path,
    get_nested_value,
    set_nested_value,
    merge_configs,
    load_env_overrides,
    missing_default_keys,
)


class ConfigManager:
    """
    Manages global configuration for MatSimPy.

    Configuration is loaded from:
    1. Default configuration (built-in)
    2. User config file (~/.matsimpy/config.yaml)
    3. Environment variables (MATSIMPY_*)

    Priority: Environment variables > User config > Defaults

    Example:
        >>> from matsimpy.config import ConfigManager
        >>> config = ConfigManager()
        >>> device = config.get('calculator.mattersim.default_device')
        >>> config.set('calculator.mattersim.default_device', 'cuda')
        >>> config.save()
    """

    def __init__(self, config_dir: Optional[Path] = None, auto_create: bool = True):
        """
        Initialize configuration manager.

        Args:
            config_dir: Custom configuration directory (default: ~/.matsimpy)
            auto_create: If True, create config file if it doesn't exist
        """
        if config_dir is None:
            config_dir = expand_path("~/.matsimpy")

        self.config_dir = Path(config_dir)
        self.config_file = self.config_dir / "config.yaml"
        self._config: Optional[Dict[str, Any]] = None

        # Load configuration
        self._load_config(auto_create=auto_create)

    def _load_config(self, auto_create: bool = True) -> None:
        """
        Load configuration from file or create default.

        Args:
            auto_create: If True, create the file when it is missing, and rewrite it
                when a newer version has added settings it does not contain.
        """
        # Start with defaults
        default_config = get_default_config()

        # Load user config if exists
        user_config = {}
        loaded = False
        if self.config_file.exists():
            try:
                with open(self.config_file, "r") as f:
                    user_config = yaml.safe_load(f) or {}
                if not isinstance(user_config, dict):
                    raise ValueError(f"the top level is {type(user_config).__name__}, not a mapping")
                loaded = True
            except Exception as e:
                # If loading fails, warn but continue with defaults.  The file is not
                # rewritten, so a syntax error never loses the user's settings.
                import warnings

                warnings.warn(
                    f"Failed to load config file {self.config_file}: {e}. "
                    "Using defaults."
                )

        # Merge user config with defaults.  This is the *persistable* layer;
        # environment overrides are applied on top only in memory, so that
        # save()/reset()/auto-create never write a transient MATSIMPY_* value
        # into the user's config file (0.8.1 and earlier did).
        self._file_config = copy.deepcopy(merge_configs(user_config, default_config))
        self._apply_env_overrides()

        # Save merged config if file doesn't exist and auto_create is True
        if auto_create and not self.config_file.exists():
            self._save_config()
        elif auto_create and loaded and missing_default_keys(user_config, default_config):
            # A newer version added settings (0.12 has no ai.provider): write the
            # merged configuration so the new keys are visible and editable.
            self._save_config()

    def _apply_env_overrides(self) -> None:
        """Recompute the effective config = env overrides over the file layer."""
        self._config = merge_configs(load_env_overrides(), copy.deepcopy(self._file_config))

    def _save_config(self) -> None:
        """Save the persistable configuration (without env overrides) to file.

        The file may hold a provider API key (``ai.provider.api_key``), so it is
        created and left owner-readable only (mode 600).
        """
        # Create config directory if it doesn't exist
        self.config_dir.mkdir(parents=True, exist_ok=True)

        # Save to file
        umask = os.umask(0o077)  # do not create the file readable by others
        try:
            with open(self.config_file, "w") as f:
                yaml.dump(self._file_config, f, default_flow_style=False, sort_keys=False)
            os.chmod(self.config_file, 0o600)  # tighten a file written by an older version
        except Exception as e:
            import warnings

            warnings.warn(f"Failed to save config file {self.config_file}: {e}")
        finally:
            os.umask(umask)

    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Get configuration value using dot-notation.

        Args:
            key_path: Dot-separated path (e.g., 'calculator.mattersim.default_device')
            default: Default value if key not found

        Returns:
            Configuration value or default

        Examples:
            >>> config.get('calculator.mattersim.default_device')
            'cpu'
            >>> config.get('paths.models')
            '~/.matsimpy/models'
        """
        if self._config is None:
            return default

        value = get_nested_value(self._config, key_path, default=None)
        if value is None:
            return default

        # Expand paths for path-related keys
        if "path" in key_path.lower() or key_path.startswith("paths."):
            if isinstance(value, str):
                return str(expand_path(value))

        return value

    def set(self, key_path: str, value: Any, save: bool = False) -> None:
        """
        Set configuration value.

        Args:
            key_path: Dot-separated path
            value: Value to set
            save: If True, save to file immediately

        Examples:
            >>> config.set('calculator.mattersim.default_device', 'cuda')
            >>> config.set('paths.models', '~/my_models', save=True)
        """
        if self._config is None:
            self._file_config = get_default_config()
            self._apply_env_overrides()

        set_nested_value(self._file_config, key_path, copy.deepcopy(value))
        set_nested_value(self._config, key_path, value)

        if save:
            self.save()

    def save(self) -> None:
        """Save current configuration to file."""
        self._save_config()

    def reset(self) -> None:
        """Reset configuration to defaults."""
        self._file_config = get_default_config()
        self._apply_env_overrides()
        self._save_config()

    def reload(self) -> None:
        """Reload configuration from file."""
        self._load_config(auto_create=False)

    def get_config_file(self) -> Path:
        """Get path to configuration file."""
        return self.config_file

    def get_config_dir(self) -> Path:
        """Get path to configuration directory."""
        return self.config_dir


# Global instance
_global_config: Optional[ConfigManager] = None


def get_config_manager() -> ConfigManager:
    """
    Get global configuration manager instance.

    Returns:
        ConfigManager: Global configuration manager
    """
    global _global_config
    if _global_config is None:
        _global_config = ConfigManager()
    return _global_config


def get_config(key_path: str, default: Any = None) -> Any:
    """
    Get configuration value from global config.

    Convenience function for accessing global configuration.

    Args:
        key_path: Dot-separated path (e.g., 'calculator.mattersim.default_device')
        default: Default value if key not found

    Returns:
        Configuration value or default

    Examples:
        >>> from matsimpy.config import get_config
        >>> device = get_config('calculator.mattersim.default_device')
        >>> model_dir = get_config('paths.models')
    """
    return get_config_manager().get(key_path, default)


__all__ = ["ConfigManager", "get_config_manager", "get_config"]
