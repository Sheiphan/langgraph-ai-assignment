"""
Weather data models.

This module contains data models specific to weather functionality.
"""

from dataclasses import dataclass
from datetime import datetime


@dataclass
class WeatherData:
    """
    Structured weather information from OpenWeatherMap API.
    
    Contains the key weather metrics returned by the API, formatted
    for easy consumption by the LLM processing layer.
    
    Attributes:
        location: Name of the location (city, region, country)
        temperature: Current temperature in Fahrenheit or Celsius
        feels_like: "Feels like" temperature accounting for humidity/wind
        humidity: Relative humidity percentage (0-100)
        description: Human-readable weather condition description
        wind_speed: Wind speed in mph or m/s
        timestamp: Time when the weather data was retrieved
    """
    location: str
    temperature: float
    feels_like: float
    humidity: int
    description: str
    wind_speed: float
    timestamp: datetime
