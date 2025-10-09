# AI Pipeline with LangGraph

An intelligent AI pipeline built with LangChain, LangGraph, and LangSmith that processes queries through an intelligent routing system.

## Features

- 🤖 **Intelligent Query Routing** - Routes queries to specialized services
- 🌤️ **Weather Information** - Get current weather for any location
- 📄 **Document Q&A** - Ask questions about uploaded PDF documents using RAG
- 🔍 **Vector Search** - Store and search document embeddings using Qdrant
- 🔄 **State Machine Architecture** - Built with LangGraph for workflow control
- 📊 **LangSmith Integration** - Optional monitoring and tracing

## Architecture

![AI Pipeline Architecture](output.png)


## Prerequisites

- Python 3.11+
- Docker (for Qdrant)
- API keys for:
  - OpenAI
  - OpenWeatherMap
  - LangSmith (optional)

## Environment Setup

Copy `.env.example` to `.env` and add your API keys:

```
OPENAI_API_KEY=your-key
OPENWEATHER_API_KEY=your-key
LANGCHAIN_API_KEY=your-key  # Optional
```


## Quick Start

```bash
# Clone and navigate to the project
git clone <repository-url>
cd langgraph-ai-assignment

# Setup virtual environment
uv venv

# Install dependencies
uv sync

# Start Qdrant
make qdrant-start

# Run the application
make run
```

## Running Qdrant

```bash
# Start Qdrant
make qdrant-start

# Initialize collection
make qdrant-init

# Load sample data
make qdrant-init-sample
```

## Using the Application

Start the application:

```bash
make run
```

### Weather Queries
- "What's the weather in New York?"
- "Is it raining in Tokyo?"

### Document Q&A
1. Upload a PDF in the sidebar
2. Process the document
3. Ask questions like:
   - "Summarize the main points"
   - "What does the document say about X?"

## Development Commands

The project uses `uv` package manager and includes a comprehensive Makefile:

```bash
# View all available commands
make help

# Common commands:
make install         # Install dependencies
make test            # Run tests with coverage
make lint            # Check code style
make format          # Format code
make quality         # Run all quality checks
make pre-commit      # Install pre-commit hooks
make dev-setup       # Setup complete dev environment
```

## Project Structure

- `app.py` - Streamlit UI
- `src/` - Source code:
  - `core/` - Pipeline and state machine
  - `rag/` - Document processing and vector store
  - `services/` - Weather API and LLM processing
  - `config/` - Application settings
  - `utils/` - Shared utilities
- `scripts/` - Utility scripts
- `tests/` - Test suite
- `docs/` - Documentation

## Testing and Debugging

Run tests:
```bash
make test
```

Debug the pipeline:
```bash
python debug_pipeline.py                # Run test queries
python debug_pipeline.py -i             # Interactive mode
python debug_pipeline.py -q "your query"  # Test specific query
```