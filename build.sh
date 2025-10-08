#!/bin/bash
# Build script for LangGraph AI Pipeline project
# This script provides a simple interface to build the project using uv

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to check if command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Function to check Python version
check_python_version() {
    print_status "Checking Python version..."
    python_version=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
    required_version="3.11"
    
    if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
        print_error "Python 3.11+ is required. Found: $python_version"
        exit 1
    fi
    print_success "Python version check passed: $python_version"
}

# Function to check if uv is installed
check_uv() {
    if command_exists uv; then
        print_success "uv is already installed"
        uv --version
    else
        print_status "Installing uv package manager..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.cargo/bin:$PATH"
        print_success "uv installed successfully"
    fi
}

# Function to setup environment
setup_environment() {
    print_status "Setting up Python environment..."
    
    # Create virtual environment if it doesn't exist
    if [ ! -d ".venv" ]; then
        print_status "Creating virtual environment..."
        uv venv
    fi
    
    # Install dependencies
    print_status "Installing dependencies..."
    uv pip install -e .
    
    # Install development dependencies
    print_status "Installing development dependencies..."
    uv pip install pytest pytest-cov black flake8 mypy isort
    
    print_success "Environment setup completed"
}

# Function to run code quality checks
run_quality_checks() {
    print_status "Running code quality checks..."
    
    # Format code with black
    print_status "Formatting code with black..."
    uv run black src/ tests/ scripts/ --check
    
    # Sort imports with isort
    print_status "Sorting imports with isort..."
    uv run isort src/ tests/ scripts/ --check-only
    
    # Lint with flake8
    print_status "Linting with flake8..."
    uv run flake8 src/ tests/ scripts/
    
    # Type checking with mypy
    print_status "Type checking with mypy..."
    uv run mypy src/ --ignore-missing-imports
    
    print_success "Code quality checks passed"
}

# Function to run tests
run_tests() {
    print_status "Running tests..."
    uv run pytest tests/ -v --cov=src --cov-report=html --cov-report=term
    print_success "Tests completed"
}

# Function to clean build artifacts
clean() {
    print_status "Cleaning build artifacts..."
    
    # Remove Python cache files
    find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
    find . -name "*.pyc" -delete 2>/dev/null || true
    find . -name "*.pyo" -delete 2>/dev/null || true
    
    # Remove build directories
    rm -rf build/ dist/ .pytest_cache/ .coverage htmlcov/ 2>/dev/null || true
    
    print_success "Clean completed"
}

# Function to show help
show_help() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --help, -h          Show this help message"
    echo "  --clean             Clean build artifacts before building"
    echo "  --quality-only      Run only code quality checks"
    echo "  --test-only         Run only tests"
    echo "  --skip-quality      Skip code quality checks"
    echo "  --skip-tests        Skip running tests"
    echo "  --no-coverage       Skip coverage reporting"
    echo ""
    echo "Examples:"
    echo "  $0                  # Full build process"
    echo "  $0 --clean          # Clean and build"
    echo "  $0 --quality-only   # Run only quality checks"
    echo "  $0 --test-only      # Run only tests"
}

# Main function
main() {
    echo "============================================================"
    echo "LangGraph AI Pipeline Build Script"
    echo "============================================================"
    
    # Parse arguments
    SKIP_QUALITY=false
    SKIP_TESTS=false
    NO_COVERAGE=false
    CLEAN_FIRST=false
    QUALITY_ONLY=false
    TEST_ONLY=false
    
    while [[ $# -gt 0 ]]; do
        case $1 in
            --help|-h)
                show_help
                exit 0
                ;;
            --clean)
                CLEAN_FIRST=true
                shift
                ;;
            --quality-only)
                QUALITY_ONLY=true
                shift
                ;;
            --test-only)
                TEST_ONLY=true
                shift
                ;;
            --skip-quality)
                SKIP_QUALITY=true
                shift
                ;;
            --skip-tests)
                SKIP_TESTS=true
                shift
                ;;
            --no-coverage)
                NO_COVERAGE=true
                shift
                ;;
            *)
                print_error "Unknown option: $1"
                show_help
                exit 1
                ;;
        esac
    done
    
    # Run build process
    if [ "$CLEAN_FIRST" = true ]; then
        clean
    fi
    
    check_python_version
    check_uv
    
    if [ "$QUALITY_ONLY" = true ]; then
        setup_environment
        run_quality_checks
    elif [ "$TEST_ONLY" = true ]; then
        setup_environment
        if [ "$NO_COVERAGE" = true ]; then
            uv run pytest tests/ -v
        else
            run_tests
        fi
    else
        setup_environment
        
        if [ "$SKIP_QUALITY" = false ]; then
            run_quality_checks
        fi
        
        if [ "$SKIP_TESTS" = false ]; then
            if [ "$NO_COVERAGE" = true ]; then
                uv run pytest tests/ -v
            else
                run_tests
            fi
        fi
        
        print_success "Build completed successfully!"
    fi
}

# Run main function with all arguments
main "$@"
