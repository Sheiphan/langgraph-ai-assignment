"""
Query Router for intelligent query classification.
Routes queries to either weather API or document RAG based on intent.
"""

import re
from typing import Literal, Optional, Tuple

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config import settings
from src.exceptions import RouterError
from src.logging_config import get_logger

logger = get_logger("router")


class QueryRouter:
    """
    Classifies user queries to determine routing to weather or document handlers.
    Uses keyword-based classification with LLM fallback for ambiguous cases.
    """
    
    # Weather-related keywords
    WEATHER_KEYWORDS = {
        "weather", "temperature", "forecast", "rain", "sunny", "cloudy",
        "snow", "storm", "wind", "humidity", "hot", "cold", "warm", "cool",
        "degrees", "celsius", "fahrenheit", "climate", "precipitation"
    }
    
    # Document-related keywords
    DOCUMENT_KEYWORDS = {
        "document", "pdf", "file", "text", "explain", "summarize", "summary",
        "what does", "according to", "in the document", "from the file",
        "tell me about", "describe", "definition", "meaning"
    }
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None
    ):
        """
        Initialize query router with optional LLM for ambiguous cases.
        
        Args:
            model_name: OpenAI model name for LLM classification
            api_key: OpenAI API key
        """
        self.model_name = model_name or settings.llm_model
        self.api_key = api_key or settings.openai_api_key
        
        # Initialize LLM for fallback classification
        self.llm = ChatOpenAI(
            model=self.model_name,
            temperature=0.0,  # Use low temperature for consistent classification
            api_key=self.api_key
        )
        
        # Classification prompt template
        self.classification_prompt = PromptTemplate(
            input_variables=["query"],
            template="""Classify the following user query into one of these categories:
- "weather": if the query is asking about weather, temperature, or climate conditions
- "document": if the query is asking about document content, explanations, or summaries
- "unknown": if the query doesn't clearly fit either category

Query: {query}

Respond with ONLY one word: weather, document, or unknown.

Classification:"""
        )
        
        self.classification_chain = self.classification_prompt | self.llm | StrOutputParser()
        
        logger.info("QueryRouter initialized")
    
    def route_query(
        self,
        query: str
    ) -> Tuple[Literal["weather", "document", "unknown"], Optional[str]]:
        """
        Classify query and extract location if weather-related.
        
        Args:
            query: User's input query
            
        Returns:
            Tuple of (query_type, location)
            - query_type: "weather", "document", or "unknown"
            - location: Extracted location for weather queries, None otherwise
        """
        logger.info(f"Routing query: {query}")
        
        # First try keyword-based classification
        query_type = self._classify_by_keywords(query)
        
        # If unclear, use LLM classification
        if query_type == "unknown":
            logger.info("Keyword classification unclear, using LLM fallback")
            query_type = self._classify_by_llm(query)
        
        # Extract location if weather query
        location = None
        if query_type == "weather":
            location = self.extract_location(query)
            logger.info(f"Extracted location: {location}")
        
        logger.info(f"Query classified as: {query_type}")
        return query_type, location
    
    def _classify_by_keywords(self, query: str) -> Literal["weather", "document", "unknown"]:
        """
        Classify query using keyword matching.
        
        Args:
            query: User's input query
            
        Returns:
            Query type based on keyword presence
        """
        query_lower = query.lower()
        
        # Check for weather keywords
        weather_matches = sum(1 for keyword in self.WEATHER_KEYWORDS if keyword in query_lower)
        
        # Check for document keywords
        document_matches = sum(1 for keyword in self.DOCUMENT_KEYWORDS if keyword in query_lower)
        
        # Determine classification based on matches
        if weather_matches > document_matches and weather_matches > 0:
            return "weather"
        elif document_matches > weather_matches and document_matches > 0:
            return "document"
        else:
            return "unknown"
    
    def _classify_by_llm(self, query: str) -> Literal["weather", "document", "unknown"]:
        """
        Classify query using LLM when keywords are ambiguous.
        
        Args:
            query: User's input query
            
        Returns:
            Query type determined by LLM
        """
        try:
            response = self.classification_chain.invoke({"query": query})
            classification = response.strip().lower()
            
            # Validate response
            if classification in ["weather", "document", "unknown"]:
                return classification  # type: ignore
            else:
                logger.warning(f"LLM returned invalid classification: {classification}")
                return "unknown"
                
        except Exception as e:
            logger.error(f"Error in LLM classification: {e}", exc_info=True)
            return "unknown"
    
    def extract_location(self, query: str) -> str:
        """
        Extract location from weather query.
        
        Uses pattern matching to identify location mentions in the query.
        Falls back to common patterns if no explicit location found.
        
        Args:
            query: User's weather query
            
        Returns:
            Extracted location string or "current location" as fallback
        """
        # Pattern 1: "weather in [location]"
        pattern1 = r"(?:weather|temperature|forecast|climate)\s+(?:in|at|for)\s+([A-Za-z\s,]+?)(?:\?|$|\.)"
        match = re.search(pattern1, query, re.IGNORECASE)
        if match:
            location = match.group(1).strip()
            return self._clean_location(location)
        
        # Pattern 2: "[location] weather" - but filter out question words first
        # Split query into words and remove common question words
        words = query.split()
        filtered_words = []
        skip_words = {"what", "what's", "whats", "how", "how's", "hows", "is", "the", "it", "a", "an"}
        
        for word in words:
            clean_word = word.strip("'?!.,;:")
            if clean_word.lower() not in skip_words:
                filtered_words.append(word)
        
        filtered_query = " ".join(filtered_words)
        
        pattern2 = r"([A-Za-z\s,]+?)\s+(?:weather|temperature|forecast|climate)"
        match = re.search(pattern2, filtered_query, re.IGNORECASE)
        if match:
            location = match.group(1).strip()
            if location and len(location) > 1:
                return self._clean_location(location)
        
        # Pattern 3: Look for capitalized words (likely place names)
        # Remove punctuation and filter out question words
        capitalized = []
        for w in words:
            clean_word = w.strip("'?!.,;:")
            if (clean_word and len(clean_word) > 1 and clean_word[0].isupper() and 
                clean_word.lower() not in ["what", "what's", "whats", "how", "how's", "hows", 
                                           "is", "the", "weather", "temperature", "forecast"]):
                capitalized.append(clean_word)
        
        if capitalized:
            return " ".join(capitalized)
        
        # Fallback
        logger.warning(f"Could not extract location from query: {query}")
        return "current location"
    
    def _clean_location(self, location: str) -> str:
        """
        Clean and normalize extracted location string.
        
        Args:
            location: Raw extracted location
            
        Returns:
            Cleaned location string
        """
        # Remove trailing punctuation
        location = location.rstrip(".,!?;:")
        
        # Remove extra whitespace
        location = " ".join(location.split())
        
        return location
