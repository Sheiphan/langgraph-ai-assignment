"""
Quick script to list all documents in Qdrant database.
"""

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
        
        sources = vector_store.get_unique_sources()
        
        if not sources:
            print("No documents in database")
            return
        
        print(f"\nDocuments in database ({len(sources)}):")
        for i, source in enumerate(sources, 1):
            print(f"  {i}. {source}")
        
        # Get collection info
        info = vector_store.get_collection_info()
        if info:
            print(f"\nTotal chunks: {info['points_count']}")
        
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
