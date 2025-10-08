#!/usr/bin/env python3
"""
Simple test script for debugging the pipeline.
Set breakpoints in this file or in pipeline.py to debug step by step.
"""

import os
import sys

# Add the project root to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.core.pipeline import create_pipeline, run_pipeline
from src.rag.vector_store import QdrantVectorStore
from src.config.settings import settings


def test_weather_query():
    """Test a weather query - good for debugging the weather flow."""
    print("Testing weather query...")
    
    query = "What's the weather like in San Francisco?"
    
    # Set breakpoint here to debug
    result = run_pipeline(query)
    
    print(f"Query: {query}")
    print(f"Query Type: {result.query_type}")
    print(f"Response: {result.response}")
    print(f"Processing Time: {result.processing_time:.2f}s")
    print(f"Error: {result.error}")


def test_document_query():
    """Test a document query - good for debugging the RAG flow."""
    print("Testing document query...")
    
    query = "What does the document say about artificial intelligence?"
    
    try:
        # Initialize vector store
        vector_store = QdrantVectorStore(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            collection_name="documents"
        )
        
        # Set breakpoint here to debug
        result = run_pipeline(query, vector_store=vector_store)
        
        print(f"Query: {query}")
        print(f"Query Type: {result.query_type}")
        print(f"Response: {result.response}")
        print(f"Processing Time: {result.processing_time:.2f}s")
        print(f"Error: {result.error}")
        if result.context_used:
            print(f"Context: {result.context_used[:200]}...")
            
    except Exception as e:
        print(f"Error setting up vector store: {e}")
        print("Skipping document query test")


def test_unknown_query():
    """Test an unknown query - good for debugging the LLM fallback."""
    print("Testing unknown query...")
    
    query = "Hello, how are you today?"
    
    # Set breakpoint here to debug
    result = run_pipeline(query)
    
    print(f"Query: {query}")
    print(f"Query Type: {result.query_type}")
    print(f"Response: {result.response}")
    print(f"Processing Time: {result.processing_time:.2f}s")
    print(f"Error: {result.error}")


def debug_pipeline_creation():
    """Debug the pipeline creation process."""
    print("Debugging pipeline creation...")
    
    try:
        # Set breakpoint here to debug pipeline creation
        pipeline = create_pipeline()
        print("✓ Pipeline created successfully")
        
        # Test a simple query
        result = pipeline.run("What's the weather in London?")
        print(f"✓ Test query executed: {result.query_type}")
        
    except Exception as e:
        print(f"❌ Error creating pipeline: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    print("=" * 80)
    print("Pipeline Debug Test Script")
    print("=" * 80)
    print("Set breakpoints in this file or in pipeline.py to debug step by step")
    print()
    
    # Uncomment the test you want to debug:
    
    # Debug pipeline creation
    debug_pipeline_creation()
    
    # Test weather query
    # test_weather_query()
    
    # Test document query (requires vector store)
    # test_document_query()
    
    # Test unknown query
    # test_unknown_query()
    
    print("\nDebug test completed!")
