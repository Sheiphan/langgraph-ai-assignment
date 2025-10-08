"""
Unit tests for query router.
Tests keyword-based and LLM-based classification logic.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock

from src.router import QueryRouter


class TestQueryRouter:
    """Test suite for QueryRouter class."""
    
    @pytest.fixture
    def router(self):
        """Create QueryRouter instance with mocked LLM."""
        with patch("src.router.ChatOpenAI"):
            return QueryRouter()
    
    def test_clear_weather_query_keyword_classification(self, router):
        """Test that clear weather queries are classified correctly using keywords."""
        # Test various weather query formats
        weather_queries = [
            "What's the weather in New York?",
            "Tell me the temperature in London",
            "Is it going to rain in Seattle?",
            "How's the forecast for Tokyo?",
            "What's the weather like in Paris today?",
            "Temperature in San Francisco",
            "Will it be sunny in Miami?"
        ]
        
        for query in weather_queries:
            query_type, location = router.route_query(query)
            assert query_type == "weather", f"Failed to classify as weather: {query}"
            assert location is not None, f"Failed to extract location from: {query}"
    
    def test_clear_document_query_keyword_classification(self, router):
        """Test that clear document queries are classified correctly using keywords."""
        # Test various document query formats
        document_queries = [
            "Summarize the document",
            "What does the PDF say about climate change?",
            "Explain the content of the file",
            "According to the document, what is the main point?",
            "Tell me about the text in the document",
            "What's the definition in the file?",
            "Describe what the document contains"
        ]
        
        for query in document_queries:
            query_type, location = router.route_query(query)
            assert query_type == "document", f"Failed to classify as document: {query}"
            assert location is None, f"Should not extract location for document query: {query}"
    
    def test_location_extraction_pattern_in(self, router):
        """Test location extraction with 'in [location]' pattern."""
        test_cases = [
            ("What's the weather in New York?", "New York"),
            ("Temperature in London", "London"),
            ("Weather in San Francisco", "San Francisco"),
            ("Forecast in Tokyo, Japan", "Tokyo, Japan"),
        ]
        
        for query, expected_location in test_cases:
            location = router.extract_location(query)
            assert expected_location.lower() in location.lower(), \
                f"Expected '{expected_location}' in extracted location '{location}' for query: {query}"
    
    def test_location_extraction_pattern_location_first(self, router):
        """Test location extraction with '[location] weather' pattern."""
        test_cases = [
            ("Seattle weather", "Seattle"),
            ("Paris temperature", "Paris"),
            ("Miami forecast", "Miami"),
        ]
        
        for query, expected_location in test_cases:
            location = router.extract_location(query)
            assert expected_location.lower() in location.lower(), \
                f"Expected '{expected_location}' in extracted location '{location}' for query: {query}"
    
    def test_location_extraction_capitalized_words(self, router):
        """Test location extraction using capitalized words."""
        query = "How is Boston doing today?"
        location = router.extract_location(query)
        assert "Boston" in location
    
    def test_location_extraction_fallback(self, router):
        """Test fallback when no location can be extracted."""
        query = "What's the weather like?"
        location = router.extract_location(query)
        assert location == "current location"
    
    def test_keyword_classification_weather_priority(self, router):
        """Test that weather keywords take priority when more prevalent."""
        query = "What's the weather and temperature forecast?"
        query_type = router._classify_by_keywords(query)
        assert query_type == "weather"
    
    def test_keyword_classification_document_priority(self, router):
        """Test that document keywords take priority when more prevalent."""
        query = "Summarize and explain the document content"
        query_type = router._classify_by_keywords(query)
        assert query_type == "document"
    
    def test_keyword_classification_unknown(self, router):
        """Test that queries without clear keywords return unknown."""
        query = "Hello, how are you?"
        query_type = router._classify_by_keywords(query)
        assert query_type == "unknown"
    
    @patch("src.router.QueryRouter._classify_by_llm")
    def test_fallback_to_llm_for_ambiguous_query(self, mock_llm_classify, router):
        """Test that ambiguous queries fall back to LLM classification."""
        # Mock LLM to return "weather"
        mock_llm_classify.return_value = "weather"
        
        # Query with no clear keywords
        query = "How is it outside?"
        query_type, _ = router.route_query(query)
        
        # Verify LLM was called
        mock_llm_classify.assert_called_once_with(query)
        assert query_type == "weather"
    
    def test_llm_classification_weather(self, router):
        """Test LLM classification returns weather for weather queries."""
        # Mock the LLM chain
        mock_response = "weather"
        router.classification_chain = Mock()
        router.classification_chain.invoke = Mock(return_value=mock_response)
        
        query = "Is it nice out?"
        result = router._classify_by_llm(query)
        
        assert result == "weather"
        router.classification_chain.invoke.assert_called_once_with({"query": query})
    
    def test_llm_classification_document(self, router):
        """Test LLM classification returns document for document queries."""
        # Mock the LLM chain
        mock_response = "document"
        router.classification_chain = Mock()
        router.classification_chain.invoke = Mock(return_value=mock_response)
        
        query = "What's in the file?"
        result = router._classify_by_llm(query)
        
        assert result == "document"
    
    def test_llm_classification_unknown(self, router):
        """Test LLM classification returns unknown for unclear queries."""
        # Mock the LLM chain
        mock_response = "unknown"
        router.classification_chain = Mock()
        router.classification_chain.invoke = Mock(return_value=mock_response)
        
        query = "Random question"
        result = router._classify_by_llm(query)
        
        assert result == "unknown"
    
    def test_llm_classification_invalid_response(self, router):
        """Test LLM classification handles invalid responses."""
        # Mock the LLM chain to return invalid response
        mock_response = "invalid_category"
        router.classification_chain = Mock()
        router.classification_chain.invoke = Mock(return_value=mock_response)
        
        query = "Some query"
        result = router._classify_by_llm(query)
        
        # Should default to unknown for invalid responses
        assert result == "unknown"
    
    def test_llm_classification_error_handling(self, router):
        """Test LLM classification handles errors gracefully."""
        # Mock the LLM chain to raise an exception
        router.classification_chain = Mock()
        router.classification_chain.invoke = Mock(side_effect=Exception("API Error"))
        
        query = "Some query"
        result = router._classify_by_llm(query)
        
        # Should return unknown on error
        assert result == "unknown"
    
    def test_clean_location(self, router):
        """Test location cleaning removes punctuation and extra whitespace."""
        test_cases = [
            ("New York,", "New York"),
            ("London.", "London"),
            ("Paris  ", "Paris"),
            ("  Tokyo  ", "Tokyo"),
            ("Seattle!", "Seattle"),
        ]
        
        for raw, expected in test_cases:
            cleaned = router._clean_location(raw)
            assert cleaned == expected
    
    def test_route_query_returns_tuple(self, router):
        """Test that route_query returns a tuple of (query_type, location)."""
        query = "What's the weather in Boston?"
        result = router.route_query(query)
        
        assert isinstance(result, tuple)
        assert len(result) == 2
        query_type, location = result
        assert query_type in ["weather", "document", "unknown"]
    
    def test_weather_query_extracts_location(self, router):
        """Test that weather queries extract and return location."""
        query = "Temperature in Chicago"
        query_type, location = router.route_query(query)
        
        assert query_type == "weather"
        assert location is not None
        assert "Chicago" in location
    
    def test_document_query_no_location(self, router):
        """Test that document queries return None for location."""
        query = "Summarize the document"
        query_type, location = router.route_query(query)
        
        assert query_type == "document"
        assert location is None
