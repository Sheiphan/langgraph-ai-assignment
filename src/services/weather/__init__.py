"""
Weather service module.

This module provides weather-related functionality including API client
and data models.
"""

from .client import WeatherAPIClient
from .models import WeatherData

__all__ = [
    "WeatherAPIClient",
    "WeatherData"
]
