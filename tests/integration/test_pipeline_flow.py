"""
Integration tests for LangGraph pipeline flow.

Tests complete query flows through the state machine including:
- Weather query routing and processing
- Document query routing and RAG retrieval
- State transitions and conditional routing
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from typing import List, Dict, Any

from src.pipeline import Pipeline, create_pipeline
from src.models import PipelineState, WeatherData
from src.router import QueryRouter
from src.weather_service import WeatherAPIClient
from src.rag_retriever import RAGRetriever
from src.llm_processor import LLMProcessor
from src.vector_store import QdrantVectorStore


@pytest.fixture
def mock_router():
    """Create a mock QueryRouter."""
    router = Mock(spec=QueryRouter)
    return router


@pytest.fixture
def mock_weather_client():
    """Create a mock WeatherAPIClient."""
    client = Mock(spec=WeatherAPIClient)
    return client


@pytest.fixture
def mock_rag_retriever():
    """Create a mock RAGRetriever."""
    retriever = Mock(spec=RAGRetriever)
    return retriever


@pytest.fixture
def mock_llm_processor():
    """Create a mock LLMProcessor."""
    processor = Mock(spec=LLMProcessor)
    return processor


@pytest.fixture
def pipeline(mock_router, mock_weather_client, mock_rag_retriever, mock_llm_processor):
    """Create a Pipeline instance with mocked components."""
    return Pipeline(
        router=mock_router,
        weather_client=mock_weather_client,
        rag_retriever=mock_rag_retriever,
        llm_processor=mock_llm_processor
    )


class TestWeatherQueryFlow:
    """Test complete weather query flow through the graph."""
    
    def test_weather_query_routing(self, pipeline, mock_router):
        """Test that weather queries are correctly routed to weather node."""
        # Setup
        query = "What's the weather in New York?"
        mock_router.route_query.return_value = ("weather", "New York")
        
        # Create initial state
        state: PipelineState = {
            "query": query,
            "query_type": "unknown",
            "location": None,
            "weather_data": None,
            "retrieved_chunks": None,
            "context": None,
            "llm_response": "",
            "error": None
        }
        
        # Execute router node
        result_state = pipeline.router_node(state)
        
        # Verify
        assert result_state["query_type"] == "weather"
        assert result_state["location"] == "New York"
        mock_router.route_query.assert_called_once_with(query)
    
    def test_weather_data_fetching(self, pipeline, mock_weather_client):
        """Test that weather node fetches data correctly."""
        # Setup
        from datetime import datetime
        mock_weather_data = WeatherData(
            location="New York",
            temperature=72.5,
            feels_like=70.0,
            humidity=65,
            description="partly cloudy",
            wind_speed=10.5,
            timestamp=datetime.now()
        )
        mock_weather_client.get_weather.return_value = mock_weather_data
        
        state: PipelineState = {
            "query": "What's the weather in New York?",
            "query_type": "weather",
            "location": "New York",
            "weather_data": None,
            "retrieved_chunks": None,
            "context": None,
            "llm_response": "",
            "error": None
        }
        
        # Execute weather node
        result_state = pipeline.weather_node(state)
        
        # Verify
        assert result_state["weather_data"] is not None
        assert result_state["weather_data"]["location"] == "New York"
        assert result_state["weather_data"]["temperature"] == 72.5
        assert result_state["weather_data"]["description"] == "partly cloudy"
        mock_weather_client.get_weather.assert_called_once_with("New York")
    
    def test_weather_llm_response_generation(self, pipeline, mock_llm_processor):
        """Test that LLM node generates response for weather queries."""
        # Setup
        mock_llm_processor.process_weather.return_value = (
            "The weather in New York is currently 72.5°F with partly cloudy skies."
        )
        
        state: PipelineState = {
            "query": "What's the weather in New York?",
            "query_type": "weather",
            "location": "New York",
            "weather_data": {
                "location": "New York",
                "temperature": 72.5,
                "feels_like": 70.0,
                "humidity": 65,
                "description": "partly cloudy",
                "wind_speed": 10.5
            },
            "retrieved_chunks": None,
            "context": None,
            "llm_response": "",
            "error": None
        }
        
        # Execute LLM node
        result_state = pipeline.llm_node(state)
        
        # Verify
        assert result_state["llm_response"] != ""
        assert "New York" in result_state["llm_response"]
        mock_llm_processor.process_weather.assert_called_once()
    
    def test_complete_weather_flow(self, pipeline, mock_router, mock_weather_client, mock_llm_processor):
        """Test complete end-to-end weather query flow."""
        # Setup mocks
        from datetime import datetime
        query = "What's the weather in San Francisco?"
        
        mock_router.route_query.return_value = ("weather", "San Francisco")
        mock_weather_client.get_weather.return_value = WeatherData(
            location="San Francisco",
            temperature=65.0,
            feels_like=63.0,
            humidity=70,
            description="foggy",
            wind_speed=8.0,
            timestamp=datetime.now()
        )
        mock_llm_processor.process_weather.return_value = (
            "San Francisco is currently 65°F with foggy conditions."
        )
        
        # Execute pipeline
        result = pipeline.run(query)
        
        # Verify
        assert result.query == query
        assert result.query_type == "weather"
        assert result.response != ""
        assert "San Francisco" in result.response or "65" in result.response
        assert result.error is None
        assert result.processing_time > 0


class TestDocumentQueryFlow:
    """Test complete document query flow through the graph."""
    
    def test_document_query_routing(self, pipeline, mock_router):
        """Test that document queries are correctly routed to RAG node."""
        # Setup
        query = "What does the document say about AI?"
        mock_router.route_query.return_value = ("document", None)
        
        state: PipelineState = {
            "query": query,
            "query_type": "unknown",
            "location": None,
            "weather_data": None,
            "retrieved_chunks": None,
            "context": None,
            "llm_response": "",
            "error": None
        }
        
        # Execute router node
        result_state = pipeline.router_node(state)
        
        # Verify
        assert result_state["query_type"] == "document"
        assert result_state["location"] is None
        mock_router.route_query.assert_called_once_with(query)
    
    def test_document_retrieval(self, pipeline, mock_rag_retriever):
        """Test that RAG node retrieves relevant chunks."""
        # Setup
        mock_chunks = [
            {
                "id": "chunk1",
                "text": "AI is transforming technology...",
                "score": 0.95,
                "metadata": {"source_file": "doc.pdf", "page_number": 1}
            },
            {
                "id": "chunk2",
                "text": "Machine learning enables...",
                "score": 0.88,
                "metadata": {"source_file": "doc.pdf", "page_number": 2}
            }
        ]
        mock_rag_retriever.retrieve.return_value = mock_chunks
        mock_rag_retriever.build_context.return_value = (
            "AI is transforming technology...\n---\nMachine learning enables..."
        )
        
        state: PipelineState = {
            "query": "What does the document say about AI?",
            "query_type": "document",
            "location": None,
            "weather_data": None,
            "retrieved_chunks": None,
            "context": None,
            "llm_response": "",
            "error": None
        }
        
        # Execute RAG node
        result_state = pipeline.rag_node(state)
        
        # Verify
        assert result_state["retrieved_chunks"] is not None
        assert len(result_state["retrieved_chunks"]) == 2
        assert result_state["context"] is not None
        assert "AI is transforming" in result_state["context"]
        mock_rag_retriever.retrieve.assert_called_once()
        mock_rag_retriever.build_context.assert_called_once()
    
    def test_document_llm_response_generation(self, pipeline, mock_llm_processor):
        """Test that LLM node generates response for document queries."""
        # Setup
        mock_llm_processor.process_document.return_value = (
            "According to the document, AI is transforming technology through machine learning."
        )
        
        state: PipelineState = {
            "query": "What does the document say about AI?",
            "query_type": "document",
            "location": None,
            "weather_data": None,
            "retrieved_chunks": ["AI is transforming technology...", "Machine learning enables..."],
            "context": "AI is transforming technology...\n---\nMachine learning enables...",
            "llm_response": "",
            "error": None
        }
        
        # Execute LLM node
        result_state = pipeline.llm_node(state)
        
        # Verify
        assert result_state["llm_response"] != ""
        assert "AI" in result_state["llm_response"]
        mock_llm_processor.process_document.assert_called_once()
    
    def test_complete_document_flow(self, pipeline, mock_router, mock_rag_retriever, mock_llm_processor):
        """Test complete end-to-end document query flow."""
        # Setup mocks
        query = "Summarize the main points of the document"
        
        mock_router.route_query.return_value = ("document", None)
        mock_rag_retriever.retrieve.return_value = [
            {
                "id": "chunk1",
                "text": "The main point is that AI is important.",
                "score": 0.92,
                "metadata": {"source_file": "doc.pdf", "page_number": 1}
            }
        ]
        mock_rag_retriever.build_context.return_value = "The main point is that AI is important."
        mock_llm_processor.process_document.return_value = (
            "The document's main point is that AI is important for modern technology."
        )
        
        # Execute pipeline
        result = pipeline.run(query)
        
        # Verify
        assert result.query == query
        assert result.query_type == "document"
        assert result.response != ""
        assert result.context_used is not None
        assert result.error is None
        assert result.processing_time > 0


class TestStateTransitionsAndRouting:
    """Test state transitions and conditional routing logic."""
    
    def test_conditional_routing_weather(self, pipeline):
        """Test conditional routing directs weather queries correctly."""
        state: PipelineState = {
            "query": "weather query",
            "query_type": "weather",
            "location": "Boston",
            "weather_data": None,
            "retrieved_chunks": None,
            "context": None,
            "llm_response": "",
            "error": None
        }
        
        next_node = pipeline.route_query(state)
        assert next_node == "weather"
    
    def test_conditional_routing_document(self, pipeline):
        """Test conditional routing directs document queries correctly."""
        state: PipelineState = {
            "query": "document query",
            "query_type": "document",
            "location": None,
            "weather_data": None,
            "retrieved_chunks": None,
            "context": None,
            "llm_response": "",
            "error": None
        }
        
        next_node = pipeline.route_query(state)
        assert next_node == "document"
    
    def test_conditional_routing_unknown(self, pipeline):
        """Test conditional routing handles unknown queries."""
        state: PipelineState = {
            "query": "unknown query",
            "query_type": "unknown",
            "location": None,
            "weather_data": None,
            "retrieved_chunks": None,
            "context": None,
            "llm_response": "",
            "error": None
        }
        
        next_node = pipeline.route_query(state)
        assert next_node == "unknown"
    
    def test_state_persistence_through_nodes(self, pipeline, mock_router, mock_weather_client):
        """Test that state is properly maintained across node transitions."""
        # Setup
        from datetime import datetime
        query = "What's the weather?"
        mock_router.route_query.return_value = ("weather", "Boston")
        mock_weather_client.get_weather.return_value = WeatherData(
            location="Boston",
            temperature=55.0,
            feels_like=52.0,
            humidity=60,
            description="clear",
            wind_speed=5.0,
            timestamp=datetime.now()
        )
        
        # Initial state
        state: PipelineState = {
            "query": query,
            "query_type": "unknown",
            "location": None,
            "weather_data": None,
            "retrieved_chunks": None,
            "context": None,
            "llm_response": "",
            "error": None
        }
        
        # Execute router node
        state = pipeline.router_node(state)
        assert state["query"] == query  # Original query preserved
        assert state["query_type"] == "weather"
        assert state["location"] == "Boston"
        
        # Execute weather node
        state = pipeline.weather_node(state)
        assert state["query"] == query  # Still preserved
        assert state["query_type"] == "weather"  # Still preserved
        assert state["location"] == "Boston"  # Still preserved
        assert state["weather_data"] is not None  # New data added
    
    def test_error_handling_in_state(self, pipeline, mock_router):
        """Test that errors are properly captured in state."""
        # Setup router to raise exception
        mock_router.route_query.side_effect = Exception("Router error")
        
        state: PipelineState = {
            "query": "test query",
            "query_type": "unknown",
            "location": None,
            "weather_data": None,
            "retrieved_chunks": None,
            "context": None,
            "llm_response": "",
            "error": None
        }
        
        # Execute router node
        result_state = pipeline.router_node(state)
        
        # Verify error is captured with user-friendly message
        assert result_state["error"] is not None
        assert "Unable to determine query type" in result_state["error"]
        assert result_state["query_type"] == "unknown"
    
    def test_error_propagation_to_llm_node(self, pipeline, mock_llm_processor):
        """Test that errors from previous nodes are handled in LLM node."""
        state: PipelineState = {
            "query": "test query",
            "query_type": "weather",
            "location": "Boston",
            "weather_data": None,
            "retrieved_chunks": None,
            "context": None,
            "llm_response": "",
            "error": "Weather API failed"
        }
        
        # Execute LLM node
        result_state = pipeline.llm_node(state)
        
        # Verify error is reflected in response
        assert result_state["llm_response"] != ""
        assert "error" in result_state["llm_response"].lower()
        # LLM processor should not be called when there's an error
        mock_llm_processor.process_weather.assert_not_called()
        mock_llm_processor.process_document.assert_not_called()


class TestPipelineCreation:
    """Test pipeline factory functions."""
    
    @patch('src.pipeline.QueryRouter')
    @patch('src.pipeline.WeatherAPIClient')
    @patch('src.pipeline.LLMProcessor')
    @patch('src.pipeline.QdrantVectorStore')
    @patch('src.pipeline.RAGRetriever')
    def test_create_pipeline_with_defaults(
        self,
        mock_rag_class,
        mock_vector_store_class,
        mock_llm_class,
        mock_weather_class,
        mock_router_class
    ):
        """Test that create_pipeline initializes all components."""
        # Setup mocks
        mock_router_class.return_value = Mock()
        mock_weather_class.return_value = Mock()
        mock_llm_class.return_value = Mock()
        mock_vector_store_class.return_value = Mock()
        mock_rag_class.return_value = Mock()
        
        # Create pipeline
        pipeline = create_pipeline()
        
        # Verify all components were initialized
        assert pipeline is not None
        assert isinstance(pipeline, Pipeline)
        mock_router_class.assert_called_once()
        mock_weather_class.assert_called_once()
        mock_llm_class.assert_called_once()
        mock_vector_store_class.assert_called_once()
        mock_rag_class.assert_called_once()
    
    @patch('src.pipeline.QueryRouter')
    @patch('src.pipeline.WeatherAPIClient')
    @patch('src.pipeline.LLMProcessor')
    @patch('src.pipeline.RAGRetriever')
    def test_create_pipeline_with_custom_vector_store(
        self,
        mock_rag_class,
        mock_llm_class,
        mock_weather_class,
        mock_router_class
    ):
        """Test that create_pipeline accepts custom vector store."""
        # Setup mocks
        mock_router_class.return_value = Mock()
        mock_weather_class.return_value = Mock()
        mock_llm_class.return_value = Mock()
        mock_rag_class.return_value = Mock()
        
        custom_vector_store = Mock(spec=QdrantVectorStore)
        
        # Create pipeline with custom vector store
        pipeline = create_pipeline(vector_store=custom_vector_store)
        
        # Verify custom vector store was used
        assert pipeline is not None
        mock_rag_class.assert_called_once()
        # Verify RAGRetriever was initialized with custom vector store
        call_args = mock_rag_class.call_args
        assert call_args[1]['vector_store'] == custom_vector_store
