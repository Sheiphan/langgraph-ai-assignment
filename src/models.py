"""
Core data models and state schema for the AI pipeline.

This module defines the data structures used throughout the pipeline including:
- PipelineState: TypedDict for LangGraph state management
- DocumentChunk: Representation of document text chunks with embeddings
- ChunkMetadata: Metadata associated with document chunks
- WeatherData: Structured weather information from API
- PipelineResult: Final result of pipeline execution
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from typing_extensions import TypedDict


class PipelineState(TypedDict):
    """
    State schema for LangGraph pipeline execution.
    
    This TypedDict defines the state that flows through the LangGraph state machine,
    tracking query information, routing decisions, retrieved data, and responses.
    
    Attributes:
        query: The user's input query string
        query_type: Classification of query intent (weather, document, or unknown)
        location: Extracted location for weather queries (None for document queries)
        weather_data: Raw weather data from API (None for document queries)
        retrieved_chunks: List of relevant document chunks from RAG (None for weather queries)
        context: Formatted context string for LLM prompt
        llm_response: Final generated response from the LLM
        error: Error message if any step fails (None on success)
    """
    query: str
    query_type: Literal["weather", "document", "unknown"]
    location: Optional[str]
    weather_data: Optional[Dict[str, Any]]
    retrieved_chunks: Optional[List[str]]
    context: Optional[str]
    llm_response: str
    error: Optional[str]


@dataclass
class ChunkMetadata:
    """
    Metadata associated with a document chunk.
    
    Tracks the source and position of a chunk within the original document
    to enable proper attribution and context reconstruction.
    
    Attributes:
        source_file: Name or path of the source PDF file
        page_number: Page number where this chunk originated (1-indexed)
        chunk_index: Index of this chunk in the sequence (0-indexed)
        total_chunks: Total number of chunks in the source document
    """
    source_file: str
    page_number: int
    chunk_index: int
    total_chunks: int


@dataclass
class DocumentChunk:
    """
    Representation of a document text chunk with its embedding.
    
    Combines the text content, vector embedding, and metadata for a single
    chunk of a processed document. Used for storage in vector database and
    retrieval during RAG operations.
    
    Attributes:
        id: Unique identifier for this chunk
        text: The actual text content of the chunk
        embedding: Vector embedding representation of the text
        metadata: Associated metadata about chunk source and position
    """
    id: str
    text: str
    embedding: List[float]
    metadata: ChunkMetadata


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


@dataclass
class PipelineResult:
    """
    Final result of pipeline execution.
    
    Encapsulates the complete result of processing a user query through
    the pipeline, including the response, metadata, and any errors.
    
    Attributes:
        query: The original user query
        query_type: Determined type of the query (weather or document)
        response: Final generated response from the LLM
        context_used: Context that was provided to the LLM (if any)
        processing_time: Total time taken to process the query in seconds
        error: Error message if processing failed (None on success)
    """
    query: str
    query_type: str
    response: str
    context_used: Optional[str]
    processing_time: float
    error: Optional[str]
