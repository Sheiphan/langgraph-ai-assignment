.PHONY: help install test lint format quality clean build run pre-commit docs

# Default target
help:
	@echo "Available commands:"
	@echo "  make install       - Install dependencies and setup environment"
	@echo "  make test          - Run tests with coverage"
	@echo "  make test-quick    - Run tests without coverage"
	@echo "  make lint          - Run linting checks (ruff)"
	@echo "  make lint-fix      - Run linting and auto-fix issues"
	@echo "  make format        - Format code with ruff"
	@echo "  make format-check  - Check code formatting without changes"
	@echo "  make quality       - Run all code quality checks"
	@echo "  make pre-commit    - Install pre-commit hooks"
	@echo "  make pre-commit-run - Run pre-commit on all files"
	@echo "  make clean         - Clean build artifacts and cache files"
	@echo "  make run           - Start the Streamlit application"
	@echo "  make qdrant-start  - Start Qdrant vector database"
	@echo "  make qdrant-stop   - Stop Qdrant vector database"
	@echo "  make qdrant-init   - Initialize Qdrant collection"

# Installation and setup
install:
	uv venv
	uv pip install -e .
	@echo "✓ Dependencies installed"

# Testing
test:
	uv run pytest tests/ -v --cov=src --cov-report=html --cov-report=term

test-quick:
	uv run pytest tests/ -v

# Linting
lint:
	uv run ruff check .

lint-fix:
	uv run ruff check . --fix

# Formatting
format:
	uv run ruff format .

format-check:
	uv run ruff format . --check

# Code quality (combined)
quality: lint format-check
	@echo "✓ All quality checks passed"

# Pre-commit hooks
pre-commit:
	uv run pre-commit install
	@echo "✓ Pre-commit hooks installed"

pre-commit-run:
	uv run pre-commit run --all-files

# Clean
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	rm -rf build dist .pytest_cache .coverage htmlcov .mypy_cache .ruff_cache
	@echo "✓ Cleaned build artifacts"

# Run application
run:
	streamlit run app.py

# Qdrant management
qdrant-start:
	docker run -d --name qdrant -p 6333:6333 -p 6334:6334 -v $$(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant
	@echo "✓ Qdrant started at http://localhost:6333"

qdrant-stop:
	docker stop qdrant
	@echo "✓ Qdrant stopped"

qdrant-init:
	python scripts/init_qdrant.py
	@echo "✓ Qdrant collection initialized"

qdrant-init-sample:
	python scripts/init_qdrant.py --load-sample
	@echo "✓ Qdrant initialized with sample data"

# Development workflow shortcuts
dev-setup: install pre-commit qdrant-start
	@echo "✓ Development environment ready"

dev-check: quality test
	@echo "✓ All checks passed - ready to commit"
