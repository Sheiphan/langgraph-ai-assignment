# AI Pipeline with LangGraph

An intelligent AI pipeline built with LangChain, LangGraph, and LangSmith that demonstrates modern AI engineering practices. The system provides two core functionalities:

1. **Real-time Weather Queries** - Fetch current weather data for any location
2. **Document Q&A with RAG** - Upload PDF documents and ask questions using Retrieval-Augmented Generation

The pipeline uses an intelligent routing mechanism to automatically determine query intent, processes data through a Large Language Model, stores embeddings in a vector database, and provides a user-friendly Streamlit interface.

## Features

- 🤖 **Intelligent Query Routing** - Automatically classifies queries as weather or document-related
- 🌤️ **Real-time Weather Data** - Fetches current weather from OpenWeatherMap API
- 📄 **PDF Document Processing** - Extract, chunk, and embed document content
- 🔍 **RAG-based Q&A** - Semantic search and context-aware answers
- 🗄️ **Vector Database** - Persistent storage with Qdrant
- 📊 **LangSmith Monitoring** - Track and evaluate LLM interactions
- 💬 **Chat Interface** - Clean Streamlit UI with conversation history
- 🔄 **State Machine Architecture** - Built with LangGraph for explicit workflow control

## Architecture

![AI Pipeline Architecture](output.png)


## Prerequisites

- Python 3.10 or higher
- Docker (for running Qdrant locally)
- API keys for:
  - OpenAI
  - OpenWeatherMap
  - LangSmith (optional, for monitoring)

## Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd ai-pipeline-langgraph
```

### 2. Create Virtual Environment

```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On macOS/Linux:
source .venv/bin/activate

# On Windows:
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
# Using uv (recommended)
uv venv
uv pip install -e .

# Or using pip (alternative)
pip install -e .
```

### 4. Set Up Environment Variables

Copy the example environment file and fill in your API keys:

```bash
cp .env.example .env
```

Edit `.env` and add your API keys:

```bash
# API Keys
OPENAI_API_KEY=sk-your-openai-api-key-here
OPENWEATHER_API_KEY=your-openweather-api-key-here
LANGCHAIN_API_KEY=your-langsmith-api-key-here

# LangSmith Configuration (optional)
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=ai-pipeline-langgraph

# Qdrant Configuration
QDRANT_HOST=localhost
QDRANT_PORT=6333

# Model Configuration
LLM_MODEL=gpt-4-turbo-preview
EMBEDDING_MODEL=text-embedding-ada-002
TEMPERATURE=0.7

# RAG Configuration
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K_RESULTS=5

# Logging Configuration
LOG_LEVEL=INFO
```

## API Key Setup

### OpenAI API Key

1. Go to [OpenAI Platform](https://platform.openai.com/)
2. Sign up or log in to your account
3. Navigate to **API Keys** section
4. Click **Create new secret key**
5. Copy the key and add it to your `.env` file as `OPENAI_API_KEY`

**Note:** OpenAI API usage is paid. Make sure you have credits in your account.

### OpenWeatherMap API Key

1. Go to [OpenWeatherMap](https://openweathermap.org/)
2. Sign up for a free account
3. Navigate to **API Keys** section in your profile
4. Copy your default API key or create a new one
5. Add it to your `.env` file as `OPENWEATHER_API_KEY`

**Note:** The free tier allows 60 calls/minute and 1,000,000 calls/month.

### LangSmith API Key (Optional)

LangSmith provides monitoring and evaluation for LLM applications.

1. Go to [LangSmith](https://smith.langchain.com/)
2. Sign up or log in with your LangChain account
3. Navigate to **Settings** → **API Keys**
4. Create a new API key
5. Add it to your `.env` file as `LANGCHAIN_API_KEY`

**Note:** LangSmith has a free tier. If you don't want to use it, set `LANGCHAIN_TRACING_V2=false` in your `.env` file.

## Running Qdrant Vector Database

Qdrant is used to store document embeddings for RAG functionality. You can run it locally using Docker.

### Option 1: Docker (Recommended)

```bash
# Pull and run Qdrant container
docker run -d \
  --name qdrant \
  -p 6333:6333 \
  -p 6334:6334 \
  -v $(pwd)/qdrant_storage:/qdrant/storage \
  qdrant/qdrant
```

This command:
- Runs Qdrant in detached mode (`-d`)
- Names the container `qdrant`
- Exposes ports 6333 (HTTP API) and 6334 (gRPC)
- Mounts a local volume for persistent storage
- Uses the official Qdrant image

### Option 2: Docker Compose

Create a `docker-compose.yml` file:

```yaml
version: '3.8'

services:
  qdrant:
    image: qdrant/qdrant
    container_name: qdrant
    ports:
      - "6333:6333"
      - "6334:6334"
    volumes:
      - ./qdrant_storage:/qdrant/storage
    restart: unless-stopped
```

Then run:

```bash
docker-compose up -d
```

### Verify Qdrant is Running

Open your browser and navigate to:
```
http://localhost:6333/dashboard
```

You should see the Qdrant dashboard.

### Managing Qdrant

```bash
# Stop Qdrant
docker stop qdrant

# Start Qdrant
docker start qdrant

# View logs
docker logs qdrant

# Remove Qdrant container
docker rm -f qdrant
```

## Running the Application

### Start the Streamlit App

```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`.

### Using the Application

#### Weather Queries

Simply type weather-related questions in the chat:

- "What's the weather in New York?"
- "Tell me the temperature in London"
- "Is it raining in Seattle?"
- "How's the weather in Tokyo?"

#### Document Q&A

1. Click **Browse files** in the sidebar
2. Select a PDF document to upload
3. Click **Process PDF** to index the document
4. Wait for the success message
5. Ask questions about the document:
   - "Summarize the main points"
   - "What does the document say about X?"
   - "Explain the concept of Y"

## Demo Setup with Sample Data

The project includes a sample PDF document about AI and Machine Learning that you can use to test the RAG functionality.

### Quick Start with Sample Data

1. **Create the sample PDF** (if not already created):
   ```bash
   python scripts/create_sample_pdf.py
   ```

2. **Initialize Qdrant and load sample data**:
   ```bash
   python scripts/init_qdrant.py --load-sample
   ```

3. **Start the application**:
   ```bash
   streamlit run app.py
   ```

### Example Queries for Sample Document

Once the sample document is loaded, try these queries:

#### General Questions
- "What is this document about?"
- "Summarize the main topics covered in the document"
- "What are the key takeaways from this document?"

#### Specific Topic Questions
- "What is Retrieval-Augmented Generation?"
- "Explain how RAG works"
- "What are the benefits of using RAG?"
- "What is the difference between supervised and unsupervised learning?"
- "What are Large Language Models?"
- "How do vector databases work?"

#### Technical Details
- "What are the three types of machine learning?"
- "What is deep learning and how is it different from machine learning?"
- "What are some applications of deep learning?"
- "What vector databases are mentioned in the document?"
- "What indexing techniques are used in vector databases?"

#### Ethics and Future
- "What are the ethical considerations for AI development?"
- "What are the future trends in AI?"
- "What is multimodal AI?"
- "What is explainable AI?"

#### Comparison Questions
- "Compare supervised and reinforcement learning"
- "What's the difference between machine learning and deep learning?"
- "How does RAG differ from traditional LLM approaches?"

### Manual Initialization (Without Sample Data)

If you prefer to set up Qdrant without loading the sample document:

```bash
# Just create the collection
python scripts/init_qdrant.py

# Then upload your own PDF through the Streamlit UI
```

## Project Structure

```
langgraph-ai-assignment/
├── .env                          # Environment variables (not in git)
├── .env.example                  # Example environment file
├── app.py                        # Streamlit UI application
├── build.sh                      # Build script (shell)
├── pyproject.toml                # Project configuration and dependencies
├── README.md                     # This file
│
├── src/                          # Source code (organized by domain)
│   ├── __init__.py               # Main package exports
│   ├── core/                     # Core pipeline and orchestration
│   │   ├── __init__.py
│   │   ├── pipeline.py           # LangGraph pipeline definition
│   │   ├── models.py             # Data models and state schema
│   │   └── exceptions.py         # Custom exceptions
│   ├── services/                 # External service integrations
│   │   ├── __init__.py
│   │   ├── weather/              # Weather service
│   │   │   ├── __init__.py
│   │   │   ├── client.py         # Weather API client
│   │   │   └── models.py         # Weather data models
│   │   └── llm/                  # LLM service
│   │       ├── __init__.py
│   │       ├── processor.py      # LLM processing layer
│   │       └── router.py         # Query classification logic
│   ├── rag/                      # RAG functionality
│   │   ├── __init__.py
│   │   ├── document_processor.py # PDF processing and chunking
│   │   ├── vector_store.py       # Qdrant integration
│   │   └── retriever.py          # RAG retrieval system
│   ├── utils/                    # Utilities and shared code
│   │   ├── __init__.py
│   │   └── logging_config.py     # Logging configuration
│   └── config/                   # Configuration management
│       ├── __init__.py
│       └── settings.py           # Pydantic settings
│
├── scripts/                      # Utility scripts
│   ├── build.py                  # Python build script
│   ├── create_sample_pdf.py      # Generate sample PDF document
│   ├── init_qdrant.py            # Initialize Qdrant collection
│   ├── check_qdrant.py           # Check Qdrant connection
│   ├── clear_all_documents.py    # Clear all documents
│   ├── list_documents.py         # List all documents
│   └── manage_qdrant.py          # Qdrant management utilities
│
├── data/                         # Data directory
│   ├── sample_document.txt       # Sample document text
│   └── sample_document.pdf       # Sample PDF for testing
│
├── tests/                        # Test suite
│   ├── unit/                     # Unit tests
│   │   ├── test_weather_service.py
│   │   ├── test_document_processor.py
│   │   ├── test_vector_store.py
│   │   ├── test_rag_retriever.py
│   │   ├── test_llm_processor.py
│   │   └── test_router.py
│   ├── integration/              # Integration tests
│   │   └── test_pipeline_flow.py
│   └── fixtures/                 # Test fixtures
│       └── sample.pdf
│
└── docs/                         # Documentation
    ├── DEMO_GUIDE.md
    ├── ERROR_HANDLING_SUMMARY.md
    ├── FILE_LIFECYCLE_MANAGEMENT.md
    └── LANGSMITH_INTEGRATION_SUMMARY.md
```

## Building the Project

This project uses `uv` as the package manager and provides multiple ways to build and test the project.

### Quick Build (Recommended)

```bash
# Make the build script executable (if not already)
chmod +x build.sh

# Run full build process
./build.sh

# Clean and build
./build.sh --clean

# Run only quality checks
./build.sh --quality-only

# Run only tests
./build.sh --test-only
```

### Advanced Build Options

```bash
# Skip certain steps
./build.sh --skip-tests          # Skip running tests
./build.sh --skip-quality        # Skip code quality checks
./build.sh --no-coverage         # Skip coverage reporting

# Python build script (more options)
python scripts/build.py --help   # See all available options
python scripts/build.py --clean  # Clean and build
python scripts/build.py --quality-only  # Quality checks only
```

### Manual Build Steps

If you prefer to build manually:

```bash
# 1. Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Create virtual environment
uv venv

# 3. Install dependencies
uv pip install -e .

# 4. Install development dependencies
uv pip install pytest pytest-cov black flake8 mypy isort

# 5. Run quality checks
uv run black src/ tests/ scripts/ --check
uv run isort src/ tests/ scripts/ --check-only
uv run flake8 src/ tests/ scripts/
uv run mypy src/ --ignore-missing-imports

# 6. Run tests
uv run pytest tests/ -v --cov=src --cov-report=html
```

## Running Tests

```bash
# Using the build script
./build.sh --test-only

# Using uv directly
uv run pytest tests/ -v

# Run with coverage
uv run pytest tests/ -v --cov=src --cov-report=html

# Run specific test file
uv run pytest tests/unit/test_weather_service.py -v

# Run with verbose output
uv run pytest tests/ -v
```

## Code Quality and Linting

This project uses [ruff](https://docs.astral.sh/ruff/) for both linting and formatting to maintain code quality and consistency.

### Running Linting

Check your code for linting issues:

```bash
uv run ruff check .
```

Auto-fix linting issues where possible:

```bash
uv run ruff check . --fix
```

### Running Formatting

Format your code according to project standards:

```bash
uv run ruff format .
```

Check if files would be reformatted without making changes:

```bash
uv run ruff format . --check
```

### Pre-commit Hooks

The project uses pre-commit hooks to automatically run linting and formatting checks before each commit.

#### Installing Pre-commit Hooks

After cloning the repository and installing dependencies, install the pre-commit hooks:

```bash
uv run pre-commit install
```

#### How Pre-commit Works

Once installed, the hooks will automatically:
1. Run ruff linting on staged Python files
2. Auto-format code with ruff
3. Block commits if there are unfixable linting issues

#### Running Pre-commit Manually

Test pre-commit hooks on all files:

```bash
uv run pre-commit run --all-files
```

Run pre-commit on specific files:

```bash
uv run pre-commit run --files src/core/pipeline.py
```

#### Bypassing Pre-commit (Not Recommended)

If you need to commit without running hooks (use sparingly):

```bash
git commit --no-verify -m "your message"
```

### Ruff Configuration

Ruff is configured in `pyproject.toml` with the following settings:
- Line length: 88 characters
- Target Python version: 3.11
- Enabled rule sets: pycodestyle (E), pyflakes (F), isort (I), pep8-naming (N)
- Excluded directories: `.venv`, `__pycache__`, `.git`, `qdrant_storage`, `.pytest_cache`

## Configuration Options

All configuration is managed through environment variables in the `.env` file:

| Variable | Description | Default | Required |
|----------|-------------|---------|----------|
| `OPENAI_API_KEY` | OpenAI API key | - | Yes |
| `OPENWEATHER_API_KEY` | OpenWeatherMap API key | - | Yes |
| `LANGCHAIN_API_KEY` | LangSmith API key | - | No* |
| `LANGCHAIN_TRACING_V2` | Enable LangSmith tracing | `true` | No |
| `LANGCHAIN_PROJECT` | LangSmith project name | `ai-pipeline-langgraph` | No |
| `QDRANT_HOST` | Qdrant server host | `localhost` | No |
| `QDRANT_PORT` | Qdrant server port | `6333` | No |
| `LLM_MODEL` | OpenAI model to use | `gpt-4-turbo-preview` | No |
| `EMBEDDING_MODEL` | Embedding model | `text-embedding-ada-002` | No |
| `TEMPERATURE` | LLM temperature (0-2) | `0.7` | No |
| `CHUNK_SIZE` | Document chunk size | `1000` | No |
| `CHUNK_OVERLAP` | Chunk overlap size | `200` | No |
| `TOP_K_RESULTS` | Number of RAG results | `5` | No |
| `LOG_LEVEL` | Logging level | `INFO` | No |

*Required if `LANGCHAIN_TRACING_V2=true`

## Troubleshooting

### Qdrant Connection Error

**Error:** `Cannot connect to Qdrant at localhost:6333`

**Solution:**
1. Ensure Qdrant is running: `docker ps | grep qdrant`
2. If not running, start it: `docker start qdrant`
3. Check if port 6333 is available: `lsof -i :6333`

### OpenAI API Error

**Error:** `AuthenticationError: Invalid API key`

**Solution:**
1. Verify your API key in `.env` file
2. Ensure there are no extra spaces or quotes
3. Check your OpenAI account has credits

### PDF Processing Error

**Error:** `Failed to process PDF`

**Solution:**
1. Ensure the PDF is not password-protected
2. Check the PDF is not corrupted
3. Verify the file size is reasonable (< 50MB)

### Import Errors

**Error:** `ModuleNotFoundError: No module named 'langchain'`

**Solution:**
1. Ensure virtual environment is activated
2. Reinstall dependencies: `pip install -r requirements.txt`

## Development

### Adding New Features

1. Create feature branch: `git checkout -b feature/your-feature`
2. Implement changes in `src/` directory
3. Add tests in `tests/` directory
4. Run tests: `pytest`
5. Update documentation if needed
6. Submit pull request

### Code Style

This project follows PEP 8 style guidelines. Use tools like `black` and `flake8`:

```bash
# Format code
black src/ tests/

# Check style
flake8 src/ tests/
```

## LangSmith Monitoring

If LangSmith is enabled, you can monitor your pipeline:

1. Go to [LangSmith Dashboard](https://smith.langchain.com/)
2. Select your project (`ai-pipeline-langgraph`)
3. View traces for each query
4. Analyze performance metrics
5. Debug errors and issues

## Performance Considerations

- **Caching**: Weather data is cached for 10 minutes per location
- **Batch Processing**: Documents are processed in chunks for memory efficiency
- **Connection Pooling**: Qdrant connections are reused
- **Async Operations**: API calls use async where possible

## Security Notes

- Never commit `.env` file to version control
- Rotate API keys regularly
- Use environment-specific configurations
- Implement rate limiting for production use
- Add authentication for public deployments

## License

[Your License Here]

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## Support

For issues and questions:
- Open an issue on GitHub
- Check existing documentation
- Review LangChain/LangGraph documentation

## Acknowledgments

- Built with [LangChain](https://langchain.com/)
- Orchestrated with [LangGraph](https://langchain-ai.github.io/langgraph/)
- Monitored with [LangSmith](https://smith.langchain.com/)
- Vector storage by [Qdrant](https://qdrant.tech/)
- UI powered by [Streamlit](https://streamlit.io/)
