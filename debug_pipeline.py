#!/usr/bin/env python3
"""
Debug script for the LangGraph pipeline.
This script provides an interactive way to test the pipeline with different queries.
"""

import os
import sys
from typing import Optional

# Add the project root to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.pipeline import create_pipeline, run_pipeline
from src.vector_store import QdrantVectorStore
from config import settings


def debug_pipeline():
    """Debug the pipeline with various test queries."""
    
    print("=" * 80)
    print("LangGraph Pipeline Debug Script")
    print("=" * 80)
    
    # Test queries for different scenarios
    test_queries = [
        # Weather queries
        "What's the weather like in New York?",
        "How's the temperature in London today?",
        "Is it raining in Tokyo?",
        
        # Document queries (if you have documents loaded)
        "What does the document say about machine learning?",
        "Summarize the main points from the PDF",
        "Explain the key concepts in the document",
        
        # Unknown/ambiguous queries
        "Hello, how are you?",
        "What time is it?",
        "Tell me a joke"
    ]
    
    print(f"Testing {len(test_queries)} different queries...")
    print()
    
    try:
        # Initialize vector store (optional - only needed for document queries)
        vector_store = None
        try:
            vector_store = QdrantVectorStore(
                host=settings.qdrant_host,
                port=settings.qdrant_port,
                collection_name="documents"
            )
            print("✓ Vector store connected successfully")
        except Exception as e:
            print(f"⚠ Vector store not available: {e}")
            print("  (Document queries will not work, but weather queries will)")
        
        # Test each query
        for i, query in enumerate(test_queries, 1):
            print(f"\n{'='*60}")
            print(f"Test {i}/{len(test_queries)}: {query}")
            print('='*60)
            
            try:
                # Run the pipeline
                result = run_pipeline(query, vector_store=vector_store)
                
                # Display results
                print(f"Query Type: {result.query_type}")
                print(f"Processing Time: {result.processing_time:.2f}s")
                print(f"Error: {result.error or 'None'}")
                print(f"Response: {result.response}")
                
                if result.context_used:
                    print(f"Context Used: {result.context_used[:200]}...")
                
            except Exception as e:
                print(f"❌ Error processing query: {e}")
                import traceback
                traceback.print_exc()
    
    except Exception as e:
        print(f"❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()


def interactive_debug():
    """Interactive debugging mode where you can input custom queries."""
    
    print("=" * 80)
    print("Interactive Pipeline Debug Mode")
    print("=" * 80)
    print("Enter queries to test (type 'quit' to exit)")
    print()
    
    try:
        # Initialize vector store
        vector_store = None
        try:
            vector_store = QdrantVectorStore(
                host=settings.qdrant_host,
                port=settings.qdrant_port,
                collection_name="documents"
            )
            print("✓ Vector store connected successfully")
        except Exception as e:
            print(f"⚠ Vector store not available: {e}")
        
        while True:
            try:
                query = input("\nEnter your query: ").strip()
                
                if query.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                if not query:
                    continue
                
                print(f"\nProcessing: {query}")
                print("-" * 40)
                
                # Run the pipeline
                result = run_pipeline(query, vector_store=vector_store)
                
                # Display results
                print(f"Query Type: {result.query_type}")
                print(f"Processing Time: {result.processing_time:.2f}s")
                print(f"Error: {result.error or 'None'}")
                print(f"Response: {result.response}")
                
                if result.context_used:
                    print(f"Context Used: {result.context_used[:200]}...")
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
                import traceback
                traceback.print_exc()
    
    except Exception as e:
        print(f"❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Debug the LangGraph pipeline")
    parser.add_argument(
        "--interactive", "-i", 
        action="store_true", 
        help="Run in interactive mode"
    )
    parser.add_argument(
        "--query", "-q", 
        type=str, 
        help="Test a specific query"
    )
    
    args = parser.parse_args()
    
    if args.query:
        # Test a specific query
        print(f"Testing query: {args.query}")
        try:
            vector_store = QdrantVectorStore(
                host=settings.qdrant_host,
                port=settings.qdrant_port,
                collection_name="documents"
            )
        except:
            vector_store = None
        
        result = run_pipeline(args.query, vector_store=vector_store)
        print(f"Result: {result}")
    
    elif args.interactive:
        interactive_debug()
    
    else:
        debug_pipeline()
