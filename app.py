"""
Streamlit user interface for the AI Pipeline.

This module provides a chat-based interface for interacting with the LangGraph pipeline,
supporting both weather queries and document-based Q&A with PDF upload functionality.
"""

import streamlit as st
import tempfile
import os

from src.pipeline import create_pipeline
from src.vector_store import QdrantVectorStore
from src.document_processor import DocumentProcessor
from config import settings


# Page configuration
st.set_page_config(
    page_title="AI Pipeline Chat",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = None
    
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    
    if "collection_name" not in st.session_state:
        st.session_state.collection_name = "documents"
    
    if "documents_uploaded" not in st.session_state:
        st.session_state.documents_uploaded = False
    
    if "current_document" not in st.session_state:
        st.session_state.current_document = None


def get_or_create_pipeline():
    """Get existing pipeline or create a new one."""
    if st.session_state.pipeline is None:
        with st.spinner("Initializing AI pipeline..."):
            try:
                # Initialize vector store
                if st.session_state.vector_store is None:
                    st.session_state.vector_store = QdrantVectorStore(
                        host=settings.qdrant_host,
                        port=settings.qdrant_port,
                        collection_name=st.session_state.collection_name
                    )
                
                # Create pipeline
                st.session_state.pipeline = create_pipeline(
                    vector_store=st.session_state.vector_store,
                    collection_name=st.session_state.collection_name
                )
                
            except Exception as e:
                st.error(f"Failed to initialize pipeline: {str(e)}")
                return None
    
    return st.session_state.pipeline


def delete_current_document():
    """Delete the currently loaded document from the vector database."""
    # Ensure vector store is initialized
    if st.session_state.vector_store is None:
        try:
            st.session_state.vector_store = QdrantVectorStore(
                host=settings.qdrant_host,
                port=settings.qdrant_port,
                collection_name=st.session_state.collection_name
            )
        except Exception as e:
            st.error(f"Error connecting to vector store: {str(e)}")
            return False
    
    if st.session_state.current_document and st.session_state.vector_store:
        try:
            with st.spinner(f"Deleting {st.session_state.current_document}..."):
                success = st.session_state.vector_store.delete_documents_by_source(
                    st.session_state.current_document
                )
                
                if success:
                    st.success(f"✅ Deleted {st.session_state.current_document}")
                    st.session_state.current_document = None
                    st.session_state.documents_uploaded = False
                    return True
                else:
                    st.error("Failed to delete document")
                    return False
                    
        except Exception as e:
            st.error(f"Error deleting document: {str(e)}")
            return False
    return False


def clear_all_documents():
    """Clear all documents from the vector database."""
    # Ensure vector store is initialized
    if st.session_state.vector_store is None:
        try:
            st.session_state.vector_store = QdrantVectorStore(
                host=settings.qdrant_host,
                port=settings.qdrant_port,
                collection_name=st.session_state.collection_name
            )
        except Exception as e:
            st.error(f"Error connecting to vector store: {str(e)}")
            return False
    
    if st.session_state.vector_store:
        try:
            with st.spinner("Clearing all documents..."):
                # Get initial count for verification
                initial_info = st.session_state.vector_store.get_collection_info()
                initial_count = initial_info['points_count'] if initial_info else 0
                
                # Clear documents
                success = st.session_state.vector_store.clear_all_documents()
                
                if success:
                    # Verify clearing worked
                    final_sources = st.session_state.vector_store.get_unique_sources()
                    final_info = st.session_state.vector_store.get_collection_info()
                    final_count = final_info['points_count'] if final_info else 0
                    
                    if len(final_sources) == 0 and final_count == 0:
                        st.success(f"✅ All documents cleared from database (removed {initial_count} chunks)")
                        st.session_state.current_document = None
                        st.session_state.documents_uploaded = False
                        # Force UI refresh
                        st.rerun()
                        return True
                    else:
                        st.error(f"❌ Clear operation completed but documents still exist. Found {len(final_sources)} documents with {final_count} chunks.")
                        return False
                else:
                    st.error("❌ Failed to clear documents")
                    return False
                    
        except Exception as e:
            st.error(f"❌ Error clearing documents: {str(e)}")
            import traceback
            st.error(f"Traceback: {traceback.format_exc()}")
            return False
    else:
        st.error("❌ Vector store not initialized")
        return False


def get_all_documents():
    """Get list of all documents in the database."""
    # Ensure vector store is initialized
    if st.session_state.vector_store is None:
        try:
            st.session_state.vector_store = QdrantVectorStore(
                host=settings.qdrant_host,
                port=settings.qdrant_port,
                collection_name=st.session_state.collection_name
            )
        except Exception as e:
            st.error(f"Error connecting to vector store: {str(e)}")
            return []
    
    if st.session_state.vector_store:
        try:
            return st.session_state.vector_store.get_unique_sources()
        except Exception as e:
            st.error(f"Error fetching documents: {str(e)}")
            return []
    return []


def process_pdf_upload(uploaded_file, replace_existing: bool = False):
    """
    Process uploaded PDF file and store in vector database.
    
    Args:
        uploaded_file: Streamlit UploadedFile object
        replace_existing: If True, delete existing document before uploading new one
    """
    try:
        # If replacing and there's a current document, delete it first
        if replace_existing and st.session_state.current_document:
            delete_current_document()
        
        # Save uploaded file to temporary location
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        # Initialize document processor
        doc_processor = DocumentProcessor(
            embedding_model=settings.embedding_model
        )
        
        # Process PDF
        with st.spinner(f"Processing {uploaded_file.name}..."):
            # Process PDF to get document chunks
            document_chunks = doc_processor.process_pdf(
                pdf_path=tmp_path,
                source_name=uploaded_file.name
            )
            
            # Ensure collection exists
            if not st.session_state.vector_store.collection_exists():
                # Get vector size from first embedding
                vector_size = len(document_chunks[0].embedding) if document_chunks else 1536
                st.session_state.vector_store.create_collection(vector_size=vector_size)
            
            # Extract data for vector store
            embeddings = [chunk.embedding for chunk in document_chunks]
            texts = [chunk.text for chunk in document_chunks]
            metadata = [
                {
                    "source_file": chunk.metadata.source_file,
                    "page_number": chunk.metadata.page_number,
                    "chunk_index": chunk.metadata.chunk_index,
                    "total_chunks": chunk.metadata.total_chunks
                }
                for chunk in document_chunks
            ]
            
            # Add documents to vector store
            doc_ids = st.session_state.vector_store.add_documents(
                embeddings=embeddings,
                texts=texts,
                metadata=metadata
            )
        
        # Clean up temporary file
        os.unlink(tmp_path)
        
        st.success(f"✅ Successfully processed {uploaded_file.name} ({len(doc_ids)} chunks)")
        st.session_state.documents_uploaded = True
        st.session_state.current_document = uploaded_file.name
        
        return True
        
    except Exception as e:
        st.error(f"Failed to process PDF: {str(e)}")
        return False


def display_chat_message(role: str, content: str):
    """
    Display a chat message with appropriate styling.
    
    Args:
        role: Message role ("user" or "assistant")
        content: Message content
    """
    with st.chat_message(role):
        st.markdown(content)


def process_query(query: str):
    """
    Process user query through the pipeline and display response.
    
    Args:
        query: User's input query
    """
    # Get or create pipeline
    pipeline = get_or_create_pipeline()
    
    if pipeline is None:
        st.error("Pipeline not initialized. Please check your configuration.")
        return
    
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": query})
    display_chat_message("user", query)
    
    # Process query with loading indicator
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Run pipeline
                result = pipeline.run(query)
                
                # Display response
                st.markdown(result.response)
                
                # Add assistant message to chat history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result.response
                })
                
                # Display metadata in expander
                with st.expander("📊 Query Details"):
                    st.write(f"**Query Type:** {result.query_type}")
                    st.write(f"**Processing Time:** {result.processing_time:.2f}s")
                    
                    if result.error:
                        st.warning(f"**Error:** {result.error}")
                    
                    if result.context_used:
                        st.write("**Context Used:**")
                        # Display full context with better formatting
                        st.text_area(
                            "Retrieved document chunks:",
                            value=result.context_used,
                            height=300,
                            disabled=True,
                            help="This shows all the document chunks that were retrieved and used to generate the response"
                        )
                
            except Exception as e:
                error_msg = f"An error occurred: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })


def render_sidebar():
    """Render sidebar with PDF upload and settings."""
    with st.sidebar:
        st.title("📄 Document Upload")
        
        # Display current document status
        if st.session_state.current_document:
            st.info(f"📄 Current: {st.session_state.current_document}")
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button("🗑️ Delete", use_container_width=True):
                    delete_current_document()
                    st.rerun()
            with col2:
                if st.button("🔄 Replace", use_container_width=True):
                    st.session_state.replace_mode = True
        else:
            st.info("ℹ️ No document loaded")
        
        st.divider()
        
        # PDF upload widget
        uploaded_file = st.file_uploader(
            "Upload PDF Document",
            type=["pdf"],
            help="Upload a PDF document to ask questions about its content"
        )
        
        if uploaded_file is not None:
            # Check if we're in replace mode or if there's already a document
            replace_existing = getattr(st.session_state, 'replace_mode', False)
            
            if st.session_state.current_document and not replace_existing:
                st.warning("⚠️ A document is already loaded. Click 'Replace' to upload a new one.")
            else:
                if st.button("Process PDF", type="primary"):
                    process_pdf_upload(uploaded_file, replace_existing=replace_existing)
                    # Reset replace mode
                    if hasattr(st.session_state, 'replace_mode'):
                        del st.session_state.replace_mode
                    st.rerun()
        
        st.divider()
        
        # Database management section
        st.title("🗄️ Database")
        
        # Show all documents in database
        with st.expander("View All Documents", expanded=True):
            all_docs = get_all_documents()
            if all_docs:
                st.write(f"**Total documents: {len(all_docs)}**")
                for i, doc in enumerate(all_docs, 1):
                    st.write(f"{i}. {doc}")
                
                # Show additional info
                if st.session_state.vector_store:
                    try:
                        info = st.session_state.vector_store.get_collection_info()
                        if info:
                            st.write(f"**Total chunks: {info['points_count']}**")
                    except Exception as e:
                        st.write(f"*Could not get chunk count: {str(e)}*")
            else:
                st.info("No documents in database")
        
        # Clear all documents button
        col1, col2 = st.columns([3, 1])
        
        with col1:
            if st.button("🗑️ Clear All Documents", use_container_width=True, type="primary"):
                if st.session_state.get('confirm_clear_all'):
                    # Actually clear the documents
                    success = clear_all_documents()
                    st.session_state.confirm_clear_all = False
                    if success:
                        st.balloons()  # Celebration animation
                else:
                    st.session_state.confirm_clear_all = True
                    st.warning("⚠️ Click again to confirm deletion of ALL documents")
        
        with col2:
            if st.session_state.get('confirm_clear_all'):
                if st.button("❌ Cancel", use_container_width=True):
                    st.session_state.confirm_clear_all = False
                    st.rerun()
        
        # Show confirmation status
        if st.session_state.get('confirm_clear_all'):
            st.error("⚠️ **CONFIRMATION REQUIRED**: Click 'Clear All Documents' again to permanently delete all documents!")
        
        st.divider()
        
        # Settings section
        st.title("⚙️ Settings")
        
        with st.expander("Configuration"):
            st.write(f"**LLM Model:** {settings.llm_model}")
            st.write(f"**Embedding Model:** {settings.embedding_model}")
            st.write(f"**Temperature:** {settings.temperature}")
            st.write(f"**Top-K Results:** {settings.top_k_results}")
            st.write(f"**Qdrant Host:** {settings.qdrant_host}:{settings.qdrant_port}")
        
        st.divider()
        
        # Clear chat button
        if st.button("🗑️ Clear Chat History"):
            st.session_state.messages = []
            st.rerun()
        
        st.divider()
        
        # Help section
        with st.expander("ℹ️ How to Use"):
            st.markdown("""
            **Weather Queries:**
            - "What's the weather in New York?"
            - "Tell me the temperature in London"
            - "Is it raining in Seattle?"
            
            **Document Queries:**
            1. Upload a PDF document using the uploader above
            2. Click "Process PDF" to index the document
            3. Ask questions about the document content
            
            **Examples:**
            - "Summarize the main points"
            - "What does the document say about X?"
            - "Explain the concept of Y from the document"
            """)


def render_main_content():
    """Render main chat interface."""
    st.title("🤖 AI Pipeline Chat Interface")
    st.caption("Ask about weather or upload documents to ask questions")
    
    # Display chat history
    for message in st.session_state.messages:
        display_chat_message(message["role"], message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask about weather or documents..."):
        process_query(prompt)


def main():
    """Main application entry point."""
    # Initialize session state
    initialize_session_state()
    
    # Render sidebar
    render_sidebar()
    
    # Render main content
    render_main_content()


if __name__ == "__main__":
    main()
