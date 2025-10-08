"""
Weather API service for fetching real-time weather data.

This module provides the WeatherAPIClient class that interfaces with the
OpenWeatherMap API to fetch weather data based on location queries. It includes
location extraction from natural language queries, error handling with retry logic,
and response formatting.
"""

import re
import time
from datetime import datetime
from typing import Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.config.settings import settings
from .models import WeatherData
from src.core.exceptions import WeatherAPIError
from src.utils.logging_config import get_logger


logger = get_logger("weather_service")


class WeatherAPIClient:
    """
    Client for interacting with OpenWeatherMap API.
    
    Provides methods to fetch weather data for locations and extract location
    information from natural language queries. Includes robust error handling
    with retry logic and exponential backoff.
    
    Attributes:
        api_key: OpenWeatherMap API key
        base_url: Base URL for OpenWeatherMap API
        session: Requests session with retry configuration
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the Weather API client.
        
        Args:
            api_key: OpenWeatherMap API key. If None, uses settings.openweather_api_key
        """
        self.api_key = api_key or settings.openweather_api_key
        self.base_url = "https://api.openweathermap.org/data/2.5/weather"
        self.session = self._create_session_with_retries()
    
    def _create_session_with_retries(self) -> requests.Session:
        """
        Create a requests session with retry logic and exponential backoff.
        
        Configures retries for common transient errors (500, 502, 503, 504)
        with exponential backoff strategy.
        
        Returns:
            Configured requests Session object
        """
        session = requests.Session()
        
        # Configure retry strategy with exponential backoff
        retry_strategy = Retry(
            total=3,  # Maximum number of retries
            backoff_factor=1,  # Exponential backoff: {backoff factor} * (2 ** (retry - 1))
            status_forcelist=[500, 502, 503, 504],  # HTTP status codes to retry
            allowed_methods=["GET"]  # Only retry GET requests
        )
        
        adapter = HTTPAdapter(max_retries=retry_strategy)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        
        return session
    
    def extract_location(self, query: str) -> str:
        """
        Extract location from natural language query.
        
        Uses regex patterns and keyword matching to identify location information
        in user queries. Handles common patterns like "weather in [location]",
        "[location] weather", etc.
        
        Args:
            query: Natural language query containing location information
            
        Returns:
            Extracted location string
            
        Raises:
            WeatherAPIError: If no location can be extracted from the query
            
        Examples:
            >>> client.extract_location("What's the weather in New York?")
            'New York'
            >>> client.extract_location("Tell me about London weather")
            'London'
        """
        query_lower = query.lower().strip()
        
        # Pattern 1: "weather in [location]" or "weather for [location]"
        pattern1 = r'weather\s+(?:in|for|at)\s+([a-zA-Z\s,]+?)(?:\?|$|\.)'
        match = re.search(pattern1, query_lower)
        if match:
            location = match.group(1).strip()
            logger.info(f"Extracted location using pattern 1: {location}")
            return location
        
        # Pattern 2: "[location] weather"
        pattern2 = r'^([a-zA-Z\s,]+?)\s+weather'
        match = re.search(pattern2, query_lower)
        if match:
            location = match.group(1).strip()
            logger.info(f"Extracted location using pattern 2: {location}")
            return location
        
        # Pattern 3: "in [location]" anywhere in query
        pattern3 = r'\bin\s+([a-zA-Z\s,]+?)(?:\?|$|\.|\s+(?:today|now|currently))'
        match = re.search(pattern3, query_lower)
        if match:
            location = match.group(1).strip()
            logger.info(f"Extracted location using pattern 3: {location}")
            return location
        
        # Pattern 4: Look for capitalized words that might be location names
        # Remove common weather-related words first
        weather_words = {'weather', 'temperature', 'forecast', 'rain', 'sunny', 
                        'cloudy', 'hot', 'cold', 'warm', 'cool', 'what', 'how',
                        'is', 'the', 'in', 'at', 'for', 'today', 'now', 'currently'}
        
        words = query.split()
        potential_locations = []
        for word in words:
            # Check if word starts with capital and is not a weather word
            cleaned_word = word.strip('?,.')
            if (cleaned_word and 
                cleaned_word[0].isupper() and 
                cleaned_word.lower() not in weather_words):
                potential_locations.append(cleaned_word)
        
        if potential_locations:
            location = ' '.join(potential_locations)
            logger.info(f"Extracted location using pattern 4: {location}")
            return location
        
        # If no location found, raise error
        logger.error(f"Could not extract location from query: {query}")
        raise WeatherAPIError(
            "Could not identify a location in your query. "
            "Please specify a city or location (e.g., 'weather in New York')"
        )
    
    def get_weather(self, location: str) -> WeatherData:
        """
        Fetch weather data for the specified location.
        
        Makes an API call to OpenWeatherMap and formats the response into
        a WeatherData object. Includes error handling for various failure modes.
        
        Args:
            location: City name or location string (e.g., "New York", "London, UK")
            
        Returns:
            WeatherData object containing formatted weather information
            
        Raises:
            WeatherAPIError: If API call fails or returns invalid data
            
        Examples:
            >>> client.get_weather("New York")
            WeatherData(location='New York', temperature=72.5, ...)
        """
        try:
            # Prepare API request parameters
            params = {
                'q': location,
                'appid': self.api_key,
                'units': 'imperial'  # Use Fahrenheit for temperature
            }
            
            logger.info(f"Fetching weather data for location: {location}")
            
            # Make API request with timeout
            response = self.session.get(
                self.base_url,
                params=params,
                timeout=10  # 10 second timeout
            )
            
            # Check for HTTP errors
            if response.status_code == 401:
                logger.error("Invalid API key")
                raise WeatherAPIError("Invalid API key. Please check your OpenWeatherMap API key.")
            
            elif response.status_code == 404:
                logger.error(f"Location not found: {location}")
                raise WeatherAPIError(
                    f"Location '{location}' not found. Please check the spelling or try a different location."
                )
            
            elif response.status_code == 429:
                logger.error("API rate limit exceeded")
                raise WeatherAPIError(
                    "Weather API rate limit exceeded. Please try again in a few moments."
                )
            
            response.raise_for_status()
            
            # Parse JSON response
            data = response.json()
            
            # Format response into WeatherData model
            weather_data = self._format_response(data)
            
            logger.info(f"Successfully fetched weather data for {location}")
            return weather_data
            
        except requests.exceptions.Timeout:
            logger.error(f"Request timeout for location: {location}")
            raise WeatherAPIError(
                "Weather API request timed out. Please try again."
            )
        
        except requests.exceptions.ConnectionError:
            logger.error("Connection error to weather API")
            raise WeatherAPIError(
                "Could not connect to weather service. Please check your internet connection."
            )
        
        except requests.exceptions.RequestException as e:
            logger.error(f"Request error: {e}")
            raise WeatherAPIError(f"Error fetching weather data: {str(e)}")
        
        except (KeyError, ValueError) as e:
            logger.error(f"Error parsing API response: {e}")
            raise WeatherAPIError("Received invalid data from weather service.")
    
    def _format_response(self, data: dict) -> WeatherData:
        """
        Format OpenWeatherMap API response into WeatherData model.
        
        Extracts relevant fields from the API response and creates a
        structured WeatherData object.
        
        Args:
            data: Raw JSON response from OpenWeatherMap API
            
        Returns:
            WeatherData object with formatted weather information
            
        Raises:
            KeyError: If required fields are missing from API response
        """
        return WeatherData(
            location=data['name'],
            temperature=data['main']['temp'],
            feels_like=data['main']['feels_like'],
            humidity=data['main']['humidity'],
            description=data['weather'][0]['description'],
            wind_speed=data['wind']['speed'],
            timestamp=datetime.now()
        )
