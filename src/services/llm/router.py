"""
Query Router for intelligent query classification.
Routes queries to either weather API or document RAG based on intent.
Uses LLM-based classification for accurate query routing.
"""

from typing import Literal, Optional, Tuple
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from src.config.settings import settings
from src.utils.logging_config import get_logger

logger = get_logger("router")


class QueryClassification(BaseModel):
    """Structured output for query classification."""
    query_type: Literal["weather", "document", "unknown"] = Field(
        description="The type of query: weather, document, or unknown"
    )
    location: Optional[str] = Field(
        default=None,
        description="Extracted location for weather queries, null otherwise"
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence score for the classification (0.0 to 1.0)"
    )
    reasoning: str = Field(
        description="Brief explanation of why this classification was chosen"
    )


class QueryRouter:
    """
    Classifies user queries to determine routing to weather or document handlers.
    Uses LLM-based classification with structured output for reliable routing.
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None
    ):
        """
        Initialize query router with LLM-based classification.
        
        Args:
            model_name: OpenAI model name for LLM classification
            api_key: OpenAI API key
        """
        self.model_name = model_name or settings.llm_model
        self.api_key = api_key or settings.openai_api_key
        
        # Initialize LLM for classification
        self.llm = ChatOpenAI(
            model=self.model_name,
            temperature=0.1,  # Low temperature for consistent classification
            api_key=self.api_key
        )
        
        # Initialize structured output parser
        self.output_parser = PydanticOutputParser(pydantic_object=QueryClassification)
        
        # Enhanced classification prompt template
        self.classification_prompt = PromptTemplate(
            input_variables=["query"],
            template="""You are an intelligent query classifier for an AI assistant that can handle weather queries and document-based questions.

                Your task is to classify the user's query and extract relevant information:

                1. **Query Types:**
                - "weather": Questions about current weather, forecasts, temperature, climate conditions, or weather-related information
                - "document": Questions about document content, asking for explanations, summaries, or information from uploaded files
                - "unknown": Queries that don't clearly fit either category

                2. **Location Extraction:**
                - For weather queries, extract the location mentioned (city, country, region, etc.)
                - If no specific location is mentioned, use "current location"
                - For non-weather queries, set location to null

                3. **Confidence Scoring:**
                - Rate your confidence from 0.0 (completely uncertain) to 1.0 (completely certain)
                - Consider factors like query clarity, context, and intent

                4. **Reasoning:**
                - Provide a brief explanation of your classification decision

                Examples:
                - "What's the weather in Paris?" → weather, location="Paris", high confidence
                - "Explain the main points from the document" → document, location=null, high confidence
                - "How are you?" → unknown, location=null, medium confidence

                Query: {query}

                {format_instructions}

                Classification:"""
        )
        
        # Add format instructions to the prompt
        self.classification_prompt = self.classification_prompt.partial(
            format_instructions=self.output_parser.get_format_instructions()
        )
        
        self.classification_chain = self.classification_prompt | self.llm | self.output_parser
        
        logger.info("QueryRouter initialized with LLM-based classification")
    
    def route_query(
        self,
        query: str
    ) -> Tuple[Literal["weather", "document", "unknown"], Optional[str]]:
        """
        Classify query and extract location using LLM-based classification.
        
        Args:
            query: User's input query
            
        Returns:
            Tuple of (query_type, location)
            - query_type: "weather", "document", or "unknown"
            - location: Extracted location for weather queries, None otherwise
        """
        logger.info(f"Routing query: {query}")
        
        try:
            # Use LLM-based classification with structured output
            classification = self._classify_with_llm(query)
            
            # Extract results
            query_type = classification.query_type
            location = classification.location
            
            # Log detailed classification results
            logger.info(
                f"Query classified as: {query_type} "
                f"(confidence: {classification.confidence:.2f}, "
                f"location: {location}, "
                f"reasoning: {classification.reasoning})"
            )
            
            # If confidence is very low, treat as unknown
            if classification.confidence < 0.3:
                logger.warning(f"Low confidence classification ({classification.confidence:.2f}), treating as unknown")
                query_type = "unknown"
                location = None
            
            return query_type, location
            
        except Exception as e:
            logger.error(f"Error in LLM classification: {e}", exc_info=True)
            # Fallback to unknown classification
            logger.warning("Falling back to unknown classification due to error")
            return "unknown", None
    
    def _classify_with_llm(self, query: str) -> QueryClassification:
        """
        Classify query using LLM with structured output.
        
        Args:
            query: User's input query
            
        Returns:
            QueryClassification object with structured results
        """
        try:
            classification = self.classification_chain.invoke({"query": query})
            return classification
                
        except Exception as e:
            logger.error(f"Error in LLM classification: {e}", exc_info=True)
            # Return a default classification on error
            return QueryClassification(
                query_type="unknown",
                location=None,
                confidence=0.0,
                reasoning=f"Error during classification: {str(e)}"
            )
    
    def get_classification_details(self, query: str) -> QueryClassification:
        """
        Get detailed classification information for a query.
        
        This method provides access to the full classification results
        including confidence scores and reasoning.
        
        Args:
            query: User's input query
            
        Returns:
            QueryClassification object with detailed results
        """
        return self._classify_with_llm(query)
    
    def route_for_langgraph(self, state: dict) -> dict:
        """
        LangGraph-compatible routing method that works with state dictionaries.
        
        This method is designed to be used directly as a LangGraph node
        and follows the state machine pattern.
        
        Args:
            state: LangGraph state dictionary containing 'query' key
            
        Returns:
            Updated state dictionary with routing information
        """
        query = state.get("query", "")
        if not query:
            logger.warning("No query found in state, defaulting to unknown")
            state["query_type"] = "unknown"
            state["location"] = None
            state["routing_confidence"] = 0.0
            state["routing_reasoning"] = "No query provided"
            return state
        
        try:
            # Get detailed classification
            classification = self._classify_with_llm(query)
            
            # Update state with routing information
            state["query_type"] = classification.query_type
            state["location"] = classification.location
            state["routing_confidence"] = classification.confidence
            state["routing_reasoning"] = classification.reasoning
            
            # Log routing decision
            logger.info(
                f"[ROUTER] Query '{query}' classified as: {classification.query_type} "
                f"(confidence: {classification.confidence:.2f}, location: {classification.location})"
            )
            
            return state
            
        except Exception as e:
            logger.error(f"Error in LangGraph routing: {e}", exc_info=True)
            # Set fallback values
            state["query_type"] = "unknown"
            state["location"] = None
            state["routing_confidence"] = 0.0
            state["routing_reasoning"] = f"Routing error: {str(e)}"
            return state
