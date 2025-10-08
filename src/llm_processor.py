"""
LLM Processing Layer using LangChain.
Handles natural language generation for weather and document queries.
"""

from typing import Dict, Any, Optional
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config import settings
from src.exceptions import LLMError
from src.logging_config import get_logger

logger = get_logger("llm_processor")


class LLMProcessor:
    """
    Processes queries using LangChain and OpenAI LLM.
    Provides specialized methods for weather and document queries.
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        api_key: Optional[str] = None
    ):
        """
        Initialize LLM processor with configurable parameters.
        
        Args:
            model_name: OpenAI model name (defaults to config)
            temperature: LLM temperature (defaults to config)
            api_key: OpenAI API key (defaults to config)
        """
        self.model_name = model_name or settings.llm_model
        self.temperature = temperature if temperature is not None else settings.temperature
        self.api_key = api_key or settings.openai_api_key
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            model=self.model_name,
            temperature=self.temperature,
            api_key=self.api_key
        )
        
        # Define prompt templates
        self.weather_prompt = PromptTemplate(
            input_variables=["query", "weather_data"],
            template="""You are a helpful weather assistant. Based on the following weather data, provide a natural, conversational response to the user's query.

                Query: {query}
                Weather Data: {weather_data}

                Response:"""
        )
        
        self.document_prompt = PromptTemplate(
            input_variables=["query", "context"],
            template="""You are a helpful assistant that answers questions based on provided context. Use only the information in the context to answer the question. If the answer is not in the context, say so.

                Context:
                {context}

                Question: {query}

                Answer:"""
        )
        
        # Create chains with output parser
        self.weather_chain = self.weather_prompt | self.llm | StrOutputParser()
        self.document_chain = self.document_prompt | self.llm | StrOutputParser()
        
        logger.info(f"LLMProcessor initialized with model={self.model_name}, temperature={self.temperature}")
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((Exception,)),
        reraise=True
    )
    def process_weather(self, query: str, weather_data: Dict[str, Any]) -> str:
        """
        Generate natural language response for weather query.
        
        Args:
            query: User's original weather query
            weather_data: Weather information from API
            
        Returns:
            Natural language response about the weather
            
        Raises:
            Exception: If LLM call fails after retries
        """
        try:
            logger.info(f"[LLM_PROCESSOR] Processing weather query: {query}")
            
            # Format weather data for prompt
            formatted_weather = self._format_weather_data(weather_data)
            logger.info(f"[LLM_PROCESSOR] Formatted weather data:\n{formatted_weather}")
            
            # Invoke chain
            logger.info(f"[LLM_PROCESSOR] Invoking LLM chain (model: {self.model_name}, temp: {self.temperature})")
            response = self.weather_chain.invoke({
                "query": query,
                "weather_data": formatted_weather
            })
            
            logger.info(f"[LLM_PROCESSOR] Weather response generated: {response[:100]}...")
            return response.strip()
            
        except Exception as e:
            logger.error(f"[LLM_PROCESSOR] Error processing weather query: {e}", exc_info=True)
            raise
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((Exception,)),
        reraise=True
    )
    def process_document(self, query: str, context: str) -> str:
        """
        Generate answer to document query using RAG context.
        
        Args:
            query: User's question about the document
            context: Retrieved document chunks as context
            
        Returns:
            Answer based on the provided context
            
        Raises:
            Exception: If LLM call fails after retries
        """
        try:
            logger.info(f"[LLM_PROCESSOR] Processing document query: {query}")
            logger.info(f"[LLM_PROCESSOR] Context length: {len(context)} chars")
            logger.info(f"[LLM_PROCESSOR] Context preview: {context[:200]}...")
            
            # Invoke chain
            logger.info(f"[LLM_PROCESSOR] Invoking LLM chain (model: {self.model_name}, temp: {self.temperature})")
            response = self.document_chain.invoke({
                "query": query,
                "context": context
            })
            
            logger.info(f"[LLM_PROCESSOR] Document response generated: {response[:100]}...")
            return response.strip()
            
        except Exception as e:
            logger.error(f"[LLM_PROCESSOR] Error processing document query: {e}", exc_info=True)
            raise
    
    def _format_weather_data(self, weather_data: Dict[str, Any]) -> str:
        """
        Format weather data dictionary into readable string.
        
        Args:
            weather_data: Raw weather data from API
            
        Returns:
            Formatted weather information string
        """
        if not weather_data:
            return "No weather data available"
        
        parts = []
        
        if "location" in weather_data:
            parts.append(f"Location: {weather_data['location']}")
        
        if "temperature" in weather_data:
            parts.append(f"Temperature: {weather_data['temperature']}°F")
        
        if "feels_like" in weather_data:
            parts.append(f"Feels like: {weather_data['feels_like']}°F")
        
        if "description" in weather_data:
            parts.append(f"Conditions: {weather_data['description']}")
        
        if "humidity" in weather_data:
            parts.append(f"Humidity: {weather_data['humidity']}%")
        
        if "wind_speed" in weather_data:
            parts.append(f"Wind speed: {weather_data['wind_speed']} mph")
        
        return "\n".join(parts)
