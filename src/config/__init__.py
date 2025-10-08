"""
Configuration module.

This module provides centralized configuration management using Pydantic.
"""

from .settings import Settings, settings

__all__ = [
    "Settings",
    "settings"
]
