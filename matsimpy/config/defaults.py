"""
Default configuration for MatSimPy.

Defines the default configuration structure and values.
"""

from pathlib import Path
from typing import Dict, Any


def get_default_config() -> Dict[str, Any]:
    """
    Get default configuration dictionary.

    Returns:
        dict: Default configuration with all settings
    """
    return {
        "calculator": {
            "classical": {
                "lennard_jones": {
                    "default_cutoff": None,  # Auto-calculate as 3*sigma
                    "default_rc_smooth": None,
                }
            },
            "mattersim": {
                "default_device": "cpu",
                "default_model_dir": "~/.matsimpy/models",
                "default_model_type": "mace",
            },
            "dft": {
                "default_directory": "./calc",
                "default_restart": True,
                "vasp": {
                    "default_command": "vasp",
                    "default_npar": 1,
                    "default_ncore": 1,
                },
            },
        },
        "paths": {
            "models": "~/.matsimpy/models",
            "cache": "~/.matsimpy/cache",
            "output": "./output",
            "dft_workdir": "./calc",
        },
        "io": {
            "default_format": "vasp",  # For crystals
            "precision": 8,  # Decimal places
            "significant_figures": 6,
        },
        "units": {
            "energy": "eV",
            "length": "angstrom",
            "force": "eV/angstrom",
            "pressure": "GPa",
        },
        "logging": {
            "level": "INFO",  # DEBUG, INFO, WARNING, ERROR
            "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            "file": None,  # None = no file logging
        },
        "performance": {
            "cache_enabled": True,
            "cache_size_mb": 100,
            "num_threads": None,  # None = auto-detect
        },
        "visualization": {
            "backend": "matplotlib",
            "style": "default",
            "figure_size": [10, 8],
        },
        "storage": {
            "default_path": "~/.matsimpy/storage/data.json",
            "default_store_type": "json",  # 'json' or 'memory'
            "auto_save": True,
        },
        "ai": {
            "provider": {
                # Read by matsimpy.ai.provider.  A value here wins over the
                # environment variable of the same name; set a key to null to let
                # $DEEPSEEK_API_KEY / $MATSIMPY_AI_MODEL / $MATSIMPY_AI_BASE_URL /
                # $MATSIMPY_AI_EFFORT win.  `matsimpy-ai config` writes this
                # section (config.yaml is mode 600).
                "api_key": None,
                "model": "deepseek-flash",
                "base_url": "https://api.deepseek.com",
                "reasoning_effort": "high",
            },
        },
    }


__all__ = ["get_default_config"]
