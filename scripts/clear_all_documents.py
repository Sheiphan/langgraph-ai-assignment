"""
Script to clear all documents from Qdrant database.
USE WITH CAUTION - This will delete all documents!
"""

import sys
from src.vector_store import QdrantVectorStore
from config import settings


def main():
    try:
        vector_store = QdrantVectorStore(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            collection_name=settings.qdrant_collection_name if hasattr(settings, 'qdrant_collection_name') else "documents"
        )
        
        print(f"Connected to Qdrant at {settings.qdrant_host}:{settings.qdrant_port}")
        
        if not vector_store.collection_exists():
            print(f"Collection '{vector_store.collection_name}' does not exist")
            return
        
        # Show what will be deleted
        sources = vector_store.get_unique_sources()
        info = vector_store.get_collection_info()
        
        if not sources:
            print("No documents to clear")
            return
        
        print(f"\nWARNING: This will delete {len(sources)} document(s) with {info['points_count']} total chunks:")
        for i, source in enumerate(sources, 1):
            print(f"  {i}. {source}")
        
        # Confirm
        if len(sys.argv) > 1 and sys.argv[1] == "--force":
            confirm = "yes"
        else:
            print("\nType 'yes' to confirm deletion: ", end="")
            confirm = input().strip()
        
        if confirm.lower() != "yes":
            print("Operation cancelled")
            return
        
        # Clear all documents
        print("\nClearing all documents...")
        success = vector_store.clear_all_documents()
        
        if success:
            print("✅ Successfully cleared all documents")
        else:
            print("❌ Failed to clear documents")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
