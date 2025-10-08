"""
LangGraph state machine pipeline for intelligent query routing and processing.

This module implements the core agentic pipeline using LangGraph's StateGraph.
It orchestrates the flow from query routing through specialized processing
(weather or RAG) to final LLM response generation.
"""

import os
import time
from typing import Literal

from langgraph.graph import StateGraph, END
from langchain_core.runnables import RunnableConfig

from .models import PipelineState, PipelineResult
from ..services.llm.router import QueryRouter
from ..services.weather.client import WeatherAPIClient
from ..rag.retriever import RAGRetriever
from ..services.llm.processor import LLMProcessor
from ..rag.vector_store import QdrantVectorStore
from .exceptions import (
    PipelineError,
    WeatherAPIError,
    DocumentProcessingError,
    VectorStoreError,
    LLMError,
    RouterError
)
from ..utils.logging_config import setup_logging, get_logger
from ..config.settings import settings

# Setup logging
setup_logging(level=settings.log_level if hasattr(settings, 'log_level') else "INFO")
logger = get_logger("pipeline")

# Enable LangSmith tracing
os.environ["LANGCHAIN_TRACING_V2"] = str(settings.langchain_tracing_v2).lower()
os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project
os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key

logger.info(f"LangSmith tracing enabled: {settings.langchain_tracing_v2}")
logger.info(f"LangSmith project: {settings.langchain_project}")


def handle_pipeline_error(error: Exception, state: PipelineState, context: str = "") -> PipelineState:
    """
    Centralized error handler for pipeline errors.
    
    Logs the error with appropriate context and updates state with
    user-friendly error messages.
    
    Args:
        error: The exception that occurred
        state: Current pipeline state
        context: Additional context about where the error occurred
        
    Returns:
        Updated state with error information
    """
    # Log the error with full traceback
    logger.error(f"Pipeline error in {context}: {error}", exc_info=True)
    
    # Determine user-friendly message
    if isinstance(error, PipelineError):
        # Use the custom user message from our exception classes
        user_message = error.user_message
    elif isinstance(error, ConnectionError):
        user_message = "Unable to connect to external services. Please check your internet connection and try again."
    elif isinstance(error, TimeoutError):
        user_message = "The request timed out. Please try again."
    elif isinstance(error, ValueError):
        user_message = "Invalid input provided. Please check your query and try again."
    else:
        # Generic error message for unexpected errors
        user_message = "An unexpected error occurred. Please try again or contact support if the issue persists."
    
    # Update state with error information
    state["error"] = user_message
    
    # Log the user-facing message
    logger.info(f"User-facing error message: {user_message}")
    
    return state


class Pipeline:
    """
    LangGraph-based pipeline for intelligent query processing.
    
    Orchestrates the flow through routing, specialized data retrieval,
    and LLM response generation using a state machine pattern.
    """
    
    def __init__(
        self,
        router: QueryRouter,
        weather_client: WeatherAPIClient,
        rag_retriever: RAGRetriever,
        llm_processor: LLMProcessor
    ):
        """
        Initialize pipeline with required components.
        
        Args:
            router: QueryRouter for intent classification
            weather_client: WeatherAPIClient for weather data
            rag_retriever: RAGRetriever for document retrieval
            llm_processor: LLMProcessor for response generation
        """
        self.router = router
        self.weather_client = weather_client
        self.rag_retriever = rag_retriever
        self.llm_processor = llm_processor
        
        # Build the graph
        self.graph = self._build_graph()
        
        logger.info("Pipeline initialized successfully")
    
    def _build_graph(self) -> StateGraph:
        """
        Build the LangGraph state machine.
        
        Returns:
            Compiled StateGraph ready for execution
        """
        # Create state graph
        workflow = StateGraph(PipelineState)
        
        # Add nodes
        workflow.add_node("router", self.router_node)
        workflow.add_node("weather", self.weather_node)
        workflow.add_node("rag", self.rag_node)
        workflow.add_node("llm", self.llm_node)
        
        # Set entry point
        workflow.set_entry_point("router")
        
        # Add conditional edges from router
        workflow.add_conditional_edges(
            "router",
            self.route_query,
            {
                "weather": "weather",
                "document": "rag",
                "unknown": "llm"  # Go directly to LLM for unknown queries
            }
        )
        
        # Add edges from specialized nodes to LLM
        workflow.add_edge("weather", "llm")
        workflow.add_edge("rag", "llm")
        
        # LLM node ends the graph
        workflow.add_edge("llm", END)
        
        # Compile the graph
        compiled_graph = workflow.compile()
        
        logger.info("LangGraph state machine compiled")
        return compiled_graph
    
    def router_node(self, state: PipelineState) -> PipelineState:
        """
        Router node: Classify query intent and extract location using LLM-based routing.
        
        Args:
            state: Current pipeline state
            
        Returns:
            Updated state with query_type, location, and routing metadata
        """
        try:
            logger.info(f"[ROUTER] Processing query: {state['query']}")
            
            # Use the LangGraph-compatible routing method
            updated_state = self.router.route_for_langgraph(state)
            
            # Log routing decision with enhanced details
            logger.info(
                f"[ROUTER] Routing decision: query_type={updated_state['query_type']}, "
                f"location={updated_state['location']}, "
                f"confidence={updated_state.get('routing_confidence', 0.0):.2f}, "
                f"query='{state['query']}'"
            )
            
            return updated_state
            
        except RouterError as e:
            return handle_pipeline_error(e, state, "router_node")
        except Exception as e:
            router_error = RouterError(f"Unexpected error in router: {str(e)}")
            return handle_pipeline_error(router_error, state, "router_node")
    
    def weather_node(self, state: PipelineState) -> PipelineState:
        """
        Weather node: Fetch weather data for the extracted location.
        
        Args:
            state: Current pipeline state
            
        Returns:
            Updated state with weather_data
        """
        try:
            location = state.get("location")
            logger.info(f"[WEATHER] Fetching weather data for location: {location}")
            
            if not location:
                raise WeatherAPIError("No location provided for weather query")
            
            # Fetch weather data
            logger.info(f"[WEATHER] Calling OpenWeatherMap API for: {location}")
            weather_data = self.weather_client.get_weather(location)
            
            # Convert to dict for state
            state["weather_data"] = {
                "location": weather_data.location,
                "temperature": weather_data.temperature,
                "feels_like": weather_data.feels_like,
                "humidity": weather_data.humidity,
                "description": weather_data.description,
                "wind_speed": weather_data.wind_speed
            }
            
            # Log successful API call with data summary
            logger.info(
                f"[WEATHER] API call successful - Location: {weather_data.location}, "
                f"Temp: {weather_data.temperature}°F, Conditions: {weather_data.description}"
            )
            
            return state
            
        except WeatherAPIError as e:
            return handle_pipeline_error(e, state, "weather_node")
        except Exception as e:
            weather_error = WeatherAPIError(f"Unexpected error: {str(e)}", location=state.get("location"))
            return handle_pipeline_error(weather_error, state, "weather_node")
    
    def rag_node(self, state: PipelineState) -> PipelineState:
        """
        RAG node: Retrieve relevant document chunks for the query.
        
        Args:
            state: Current pipeline state
            
        Returns:
            Updated state with retrieved_chunks and context
        """
        try:
            logger.info(f"[RAG] Retrieving documents for query: {state['query']}")
            logger.info(f"[RAG] Requesting top-{settings.top_k_results} results from vector store")
            
            # Retrieve relevant chunks
            chunks = self.rag_retriever.retrieve(
                query=state["query"],
                top_k=settings.top_k_results
            )
            
            # Extract text from chunks
            state["retrieved_chunks"] = [chunk["text"] for chunk in chunks]
            
            # Build context for LLM
            state["context"] = self.rag_retriever.build_context(chunks)
            
            # Log retrieval results with details
            logger.info(f"[RAG] Retrieved {len(chunks)} relevant chunks")
            if chunks:
                # Log first chunk preview and scores
                for i, chunk in enumerate(chunks[:3]):  # Log first 3 chunks
                    score = chunk.get("score", "N/A")
                    text_preview = chunk["text"][:100] + "..." if len(chunk["text"]) > 100 else chunk["text"]
                    logger.info(f"[RAG] Chunk {i+1} (score: {score}): {text_preview}")
            
            return state
            
        except VectorStoreError as e:
            state["context"] = "No relevant information found in the documents."
            return handle_pipeline_error(e, state, "rag_node")
        except DocumentProcessingError as e:
            state["context"] = "No relevant information found in the documents."
            return handle_pipeline_error(e, state, "rag_node")
        except Exception as e:
            state["context"] = "No relevant information found in the documents."
            doc_error = DocumentProcessingError(f"Unexpected error during retrieval: {str(e)}")
            return handle_pipeline_error(doc_error, state, "rag_node")
    
    def llm_node(self, state: PipelineState) -> PipelineState:
        """
        LLM node: Generate final response based on query type and retrieved data.
        
        Args:
            state: Current pipeline state
            
        Returns:
            Updated state with llm_response
        """
        try:
            query_type = state["query_type"]
            logger.info(f"[LLM] Generating response for {query_type} query")
            
            # Check if there was an error in previous nodes
            if state.get("error"):
                logger.warning(f"[LLM] Previous node error detected: {state['error']}")
                state["llm_response"] = f"I encountered an error: {state['error']}"
                return state
            
            if query_type == "weather":
                # Process weather query
                weather_data = state.get("weather_data")
                if not weather_data:
                    logger.warning("[LLM] No weather data available")
                    state["llm_response"] = "I couldn't retrieve weather data for your query."
                else:
                    logger.info(f"[LLM] Processing weather query with data for: {weather_data.get('location')}")
                    logger.info(f"[LLM] Calling LLM with model: {settings.llm_model}")
                    
                    response = self.llm_processor.process_weather(
                        query=state["query"],
                        weather_data=weather_data
                    )
                    state["llm_response"] = response
                    
                    logger.info(f"[LLM] Weather response generated (length: {len(response)} chars)")
                    
            elif query_type == "document":
                # Process document query
                context = state.get("context", "")
                context_length = len(context)
                logger.info(f"[LLM] Processing document query with context length: {context_length} chars")
                logger.info(f"[LLM] Calling LLM with model: {settings.llm_model}")
                
                response = self.llm_processor.process_document(
                    query=state["query"],
                    context=context
                )
                state["llm_response"] = response
                
                logger.info(f"[LLM] Document response generated (length: {len(response)} chars)")
                
            else:
                # Unknown query type
                logger.warning(f"[LLM] Unknown query type: {query_type}")
                state["llm_response"] = (
                    "I'm not sure how to help with that query. "
                    "I can answer questions about weather or document content. "
                    "Please try rephrasing your question."
                )
            
            logger.info("[LLM] Response generation completed successfully")
            return state
            
        except LLMError as e:
            state["llm_response"] = e.user_message
            return handle_pipeline_error(e, state, "llm_node")
        except Exception as e:
            llm_error = LLMError(f"Unexpected error in LLM processing: {str(e)}")
            state["llm_response"] = llm_error.user_message
            return handle_pipeline_error(llm_error, state, "llm_node")
    
    def route_query(self, state: PipelineState) -> Literal["weather", "document", "unknown"]:
        """
        Conditional routing function for the graph.
        
        Determines which specialized node to route to based on query_type.
        
        Args:
            state: Current pipeline state
            
        Returns:
            Next node name to execute
        """
        query_type = state.get("query_type", "unknown")
        logger.info(f"Routing to: {query_type}")
        return query_type
    
    def run(self, query: str, config: RunnableConfig = None) -> PipelineResult:
        """
        Execute the pipeline for a given query.
        
        Args:
            query: User's input query
            config: Optional LangChain runnable config
            
        Returns:
            PipelineResult with response and metadata
        """
        start_time = time.time()
        
        try:
            logger.info("=" * 80)
            logger.info(f"[PIPELINE] Starting execution for query: '{query}'")
            logger.info("=" * 80)
            
            # Initialize state
            initial_state: PipelineState = {
                "query": query,
                "query_type": "unknown",
                "location": None,
                "weather_data": None,
                "retrieved_chunks": None,
                "context": None,
                "llm_response": "",
                "error": None
            }
            
            # Execute graph
            logger.info("[PIPELINE] Invoking LangGraph state machine")
            final_state = self.graph.invoke(initial_state, config=config)
            
            # Calculate processing time
            processing_time = time.time() - start_time
            
            # Build result
            result = PipelineResult(
                query=query,
                query_type=final_state["query_type"],
                response=final_state["llm_response"],
                context_used=final_state.get("context"),
                processing_time=processing_time,
                error=final_state.get("error")
            )
            
            # Log completion summary
            logger.info("=" * 80)
            logger.info(
                f"[PIPELINE] Execution completed successfully in {processing_time:.2f}s - "
                f"Query Type: {result.query_type}, "
                f"Response Length: {len(result.response)} chars, "
                f"Error: {result.error or 'None'}"
            )
            logger.info("=" * 80)
            
            return result
            
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error("=" * 80)
            logger.error(f"[PIPELINE] Execution failed after {processing_time:.2f}s: {e}", exc_info=True)
            logger.error("=" * 80)
            
            return PipelineResult(
                query=query,
                query_type="unknown",
                response=f"An error occurred while processing your query: {str(e)}",
                context_used=None,
                processing_time=processing_time,
                error=str(e)
            )


def create_pipeline(
    vector_store: QdrantVectorStore = None,
    collection_name: str = "documents"
) -> Pipeline:
    """
    Factory function to create a fully configured pipeline.
    
    Args:
        vector_store: Optional pre-configured vector store
        collection_name: Name of the Qdrant collection to use
        
    Returns:
        Configured Pipeline instance ready for execution
    """
    logger.info("Creating pipeline components")
    
    # Initialize components
    router = QueryRouter()
    weather_client = WeatherAPIClient()
    llm_processor = LLMProcessor()
    
    # Initialize vector store if not provided
    if vector_store is None:
        vector_store = QdrantVectorStore(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            collection_name=collection_name
        )
    
    # Initialize RAG retriever
    rag_retriever = RAGRetriever(
        vector_store=vector_store,
        embedding_model=settings.embedding_model,
        openai_api_key=settings.openai_api_key
    )
    
    # Create pipeline
    pipeline = Pipeline(
        router=router,
        weather_client=weather_client,
        rag_retriever=rag_retriever,
        llm_processor=llm_processor
    )
    
    logger.info("Pipeline created successfully")
    return pipeline


def run_pipeline(query: str, vector_store: QdrantVectorStore = None) -> PipelineResult:
    """
    Convenience function to create and run pipeline in one call.
    
    Args:
        query: User's input query
        vector_store: Optional pre-configured vector store
        
    Returns:
        PipelineResult with response and metadata
    """
    pipeline = create_pipeline(vector_store=vector_store)
    return pipeline.run(query)


if __name__ == "__main__":
    query = "What's the docuemnt talking about."
    result = run_pipeline(query)
    print(result)
