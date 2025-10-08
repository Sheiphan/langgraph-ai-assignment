"""
Unit tests for weather service module.

Tests cover location extraction, API calls, error handling, retry logic,
and response formatting for the WeatherAPIClient.
"""

import os
from datetime import datetime
from unittest.mock import Mock, patch

import pytest
import requests
from requests.exceptions import ConnectionError, RequestException, Timeout

# Set dummy environment variables before importing
os.environ.setdefault('OPENAI_API_KEY', 'test-key')
os.environ.setdefault('OPENWEATHER_API_KEY', 'test-weather-key')
os.environ.setdefault('LANGCHAIN_API_KEY', 'test-langchain-key')

from src.weather_service import WeatherAPIClient, WeatherAPIError
from src.models import WeatherData


class TestWeatherAPIClient:
    """Test suite for WeatherAPIClient class."""
    
    @pytest.fixture
    def client(self):
        """Create a WeatherAPIClient instance for testing."""
        return WeatherAPIClient(api_key='test-api-key')
    
    @pytest.fixture
    def mock_weather_response(self):
        """Mock successful weather API response."""
        return {
            'name': 'New York',
            'main': {
                'temp': 72.5,
                'feels_like': 70.0,
                'humidity': 65
            },
            'weather': [
                {'description': 'partly cloudy'}
            ],
            'wind': {
                'speed': 10.5
            }
        }
    
    def test_client_initialization_with_explicit_key(self):
        """Test client initialization with explicit API key."""
        client = WeatherAPIClient(api_key='explicit-key')
        assert client.api_key == 'explicit-key'
        assert client.base_url == "https://api.openweathermap.org/data/2.5/weather"
        assert client.session is not None
    
    def test_client_initialization_with_settings_key(self):
        """Test client initialization using settings API key."""
        client = WeatherAPIClient()
        assert client.api_key == 'test-weather-key'
    
    def test_session_has_retry_configuration(self, client):
        """Test that session is configured with retry logic."""
        assert client.session is not None
        assert 'https://' in client.session.adapters
        assert 'http://' in client.session.adapters
    
    # Location Extraction Tests
    
    def test_extract_location_pattern_weather_in(self, client):
        """Test location extraction with 'weather in [location]' pattern."""
        queries = [
            ("What's the weather in New York?", "new york"),
            ("weather in San Francisco", "san francisco"),
            ("How is the weather in Tokyo today?", "tokyo"),
        ]
        
        for query, expected in queries:
            location = client.extract_location(query)
            assert expected in location.lower()
    
    def test_extract_location_pattern_weather_for(self, client):
        """Test location extraction with 'weather for [location]' pattern."""
        location = client.extract_location("weather for London")
        assert "london" in location.lower()
    
    def test_extract_location_pattern_location_weather(self, client):
        """Test location extraction with '[location] weather' pattern."""
        queries = [
            ("Paris weather forecast", "paris"),
            ("London weather", "london"),
        ]
        
        for query, expected in queries:
            location = client.extract_location(query)
            assert expected in location.lower()
    
    def test_extract_location_with_multi_word_cities(self, client):
        """Test location extraction with multi-word city names."""
        queries = [
            "weather in Los Angeles",
            "What's the weather in San Francisco?",
            "New York weather today",
        ]
        
        for query in queries:
            location = client.extract_location(query)
            assert len(location.split()) >= 2
    
    def test_extract_location_raises_error_for_non_location_query(self, client):
        """Test that non-location queries raise WeatherAPIError."""
        non_location_queries = [
            "what is the meaning of life?",
            "tell me about programming",
            "how are you doing today?",
        ]
        
        for query in non_location_queries:
            with pytest.raises(WeatherAPIError) as exc_info:
                client.extract_location(query)
            assert "Could not identify a location" in str(exc_info.value)
    
    # API Call Tests with Mocking
    
    @patch('src.weather_service.requests.Session.get')
    def test_get_weather_success(self, mock_get, client, mock_weather_response):
        """Test successful weather data retrieval."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = mock_weather_response
        mock_get.return_value = mock_response
        
        weather_data = client.get_weather("New York")
        
        # Verify API was called correctly
        mock_get.assert_called_once()
        call_args = mock_get.call_args
        assert call_args[1]['params']['q'] == 'New York'
        assert call_args[1]['params']['appid'] == 'test-api-key'
        assert call_args[1]['params']['units'] == 'imperial'
        
        # Verify returned data
        assert isinstance(weather_data, WeatherData)
        assert weather_data.location == 'New York'
        assert weather_data.temperature == 72.5
        assert weather_data.feels_like == 70.0
        assert weather_data.humidity == 65
        assert weather_data.description == 'partly cloudy'
        assert weather_data.wind_speed == 10.5
    
    @patch('src.weather_service.requests.Session.get')
    def test_get_weather_invalid_api_key(self, mock_get, client):
        """Test handling of invalid API key (401 error)."""
        mock_response = Mock()
        mock_response.status_code = 401
        mock_get.return_value = mock_response
        
        with pytest.raises(WeatherAPIError) as exc_info:
            client.get_weather("New York")
        assert "Invalid API key" in str(exc_info.value)
    
    @patch('src.weather_service.requests.Session.get')
    def test_get_weather_location_not_found(self, mock_get, client):
        """Test handling of location not found (404 error)."""
        mock_response = Mock()
        mock_response.status_code = 404
        mock_get.return_value = mock_response
        
        with pytest.raises(WeatherAPIError) as exc_info:
            client.get_weather("InvalidCityName123")
        assert "not found" in str(exc_info.value)
    
    @patch('src.weather_service.requests.Session.get')
    def test_get_weather_rate_limit_exceeded(self, mock_get, client):
        """Test handling of rate limit exceeded (429 error)."""
        mock_response = Mock()
        mock_response.status_code = 429
        mock_get.return_value = mock_response
        
        with pytest.raises(WeatherAPIError) as exc_info:
            client.get_weather("New York")
        assert "rate limit" in str(exc_info.value).lower()
    
    @patch('src.weather_service.requests.Session.get')
    def test_get_weather_timeout(self, mock_get, client):
        """Test handling of request timeout."""
        mock_get.side_effect = Timeout("Request timed out")
        
        with pytest.raises(WeatherAPIError) as exc_info:
            client.get_weather("New York")
        assert "timed out" in str(exc_info.value).lower()
    
    @patch('src.weather_service.requests.Session.get')
    def test_get_weather_connection_error(self, mock_get, client):
        """Test handling of connection errors."""
        mock_get.side_effect = ConnectionError("Connection failed")
        
        with pytest.raises(WeatherAPIError) as exc_info:
            client.get_weather("New York")
        assert "connect" in str(exc_info.value).lower()
    
    @patch('src.weather_service.requests.Session.get')
    def test_get_weather_generic_request_exception(self, mock_get, client):
        """Test handling of generic request exceptions."""
        mock_get.side_effect = RequestException("Generic error")
        
        with pytest.raises(WeatherAPIError) as exc_info:
            client.get_weather("New York")
        assert "Error fetching weather data" in str(exc_info.value)
    
    @patch('src.weather_service.requests.Session.get')
    def test_get_weather_invalid_response_data(self, mock_get, client):
        """Test handling of invalid/malformed API response."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {'invalid': 'data'}
        mock_get.return_value = mock_response
        
        with pytest.raises(WeatherAPIError) as exc_info:
            client.get_weather("New York")
        assert "invalid data" in str(exc_info.value).lower()
    
    # Response Formatting Tests
    
    def test_format_response(self, client, mock_weather_response):
        """Test formatting of API response into WeatherData model."""
        weather_data = client._format_response(mock_weather_response)
        
        assert isinstance(weather_data, WeatherData)
        assert weather_data.location == 'New York'
        assert weather_data.temperature == 72.5
        assert weather_data.feels_like == 70.0
        assert weather_data.humidity == 65
        assert weather_data.description == 'partly cloudy'
        assert weather_data.wind_speed == 10.5
        assert isinstance(weather_data.timestamp, datetime)
    
    def test_format_response_missing_fields(self, client):
        """Test that missing fields in response raise KeyError."""
        incomplete_response = {
            'name': 'New York',
            'main': {'temp': 72.5}
        }
        
        with pytest.raises(KeyError):
            client._format_response(incomplete_response)
    
    # Retry Logic Tests
    
    def test_session_retry_adapter_configured(self, client):
        """Test that session has retry adapter configured for server errors."""
        # Verify the session has adapters with retry configuration
        https_adapter = client.session.get_adapter('https://')
        http_adapter = client.session.get_adapter('http://')
        
        assert https_adapter is not None
        assert http_adapter is not None
        
        # Verify retry configuration exists
        assert https_adapter.max_retries is not None
        assert https_adapter.max_retries.total == 3
