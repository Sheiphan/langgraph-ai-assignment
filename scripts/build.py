#!/usr/bin/env python3
"""
Build script for the LangGraph AI Pipeline project.

This script handles the complete build process including:
- Environment setup and validation
- Dependency installation
- Code quality checks
- Testing
- Documentation generation
- Package building
"""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Optional


class BuildError(Exception):
    """Raised when build process fails."""

    pass


class ProjectBuilder:
    """Handles the complete build process for the project."""

    def __init__(self, project_root: Path):
        self.project_root = project_root
        self.venv_path = project_root / ".venv"
        self.python_executable = self._get_python_executable()

    def _get_python_executable(self) -> str:
        """Get the Python executable path."""
        if self.venv_path.exists():
            if sys.platform == "win32":
                return str(self.venv_path / "Scripts" / "python.exe")
            else:
                return str(self.venv_path / "bin" / "python")
        return sys.executable

    def run_command(self, command: List[str], cwd: Optional[Path] = None) -> subprocess.CompletedProcess:
        """Run a command and return the result."""
        cwd = cwd or self.project_root
        print(f"Running: {' '.join(command)}")

        try:
            result = subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True)
            if result.stdout:
                print(result.stdout)
            return result
        except subprocess.CalledProcessError as e:
            print(f"Command failed with return code {e.returncode}")
            if e.stdout:
                print("STDOUT:", e.stdout)
            if e.stderr:
                print("STDERR:", e.stderr)
            raise BuildError(f"Command failed: {' '.join(command)}")

    def check_uv_installed(self) -> bool:
        """Check if uv is installed."""
        try:
            self.run_command(["uv", "--version"])
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            return False

    def install_uv(self):
        """Install uv package manager."""
        print("Installing uv package manager...")
        try:
            if sys.platform == "win32":
                self.run_command(["powershell", "-c", "irm https://astral.sh/uv/install.ps1 | iex"])
            else:
                self.run_command(["curl", "-LsSf", "https://astral.sh/uv/install.sh", "|", "sh"])
        except Exception as e:
            raise BuildError(f"Failed to install uv: {e}")

    def setup_environment(self):
        """Set up the Python environment using uv."""
        print("Setting up Python environment...")

        if not self.check_uv_installed():
            print("uv not found, installing...")
            self.install_uv()

        # Create virtual environment if it doesn't exist
        if not self.venv_path.exists():
            print("Creating virtual environment...")
            self.run_command(["uv", "venv"])

        # Install dependencies
        print("Installing dependencies...")
        self.run_command(["uv", "pip", "install", "-e", "."])

        # Install development dependencies
        print("Installing development dependencies...")
        dev_deps = [
            "pytest>=8.4.2",
            "pytest-cov>=4.0.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.0.0",
            "isort>=5.12.0",
        ]
        for dep in dev_deps:
            self.run_command(["uv", "pip", "install", dep])

    def check_code_quality(self):
        """Run code quality checks."""
        print("Running code quality checks...")

        # Format code with black
        print("Formatting code with black...")
        self.run_command(
            [
                self.python_executable,
                "-m",
                "black",
                "src/",
                "tests/",
                "scripts/",
                "--check",
            ]
        )

        # Sort imports with isort
        print("Sorting imports with isort...")
        self.run_command(
            [
                self.python_executable,
                "-m",
                "isort",
                "src/",
                "tests/",
                "scripts/",
                "--check-only",
            ]
        )

        # Lint with flake8
        print("Linting with flake8...")
        self.run_command([self.python_executable, "-m", "flake8", "src/", "tests/", "scripts/"])

        # Type checking with mypy
        print("Type checking with mypy...")
        self.run_command([self.python_executable, "-m", "mypy", "src/", "--ignore-missing-imports"])

    def run_tests(self, coverage: bool = True):
        """Run the test suite."""
        print("Running tests...")

        cmd = [self.python_executable, "-m", "pytest", "tests/", "-v"]

        if coverage:
            cmd.extend(["--cov=src", "--cov-report=html", "--cov-report=term"])

        self.run_command(cmd)

    def generate_docs(self):
        """Generate documentation."""
        print("Generating documentation...")

        # Check if sphinx is available
        try:
            self.run_command([self.python_executable, "-c", "import sphinx"])
        except subprocess.CalledProcessError:
            print("Installing sphinx for documentation...")
            self.run_command(
                [
                    self.python_executable,
                    "-m",
                    "pip",
                    "install",
                    "sphinx",
                    "sphinx-rtd-theme",
                ]
            )

        # Create docs directory if it doesn't exist
        docs_dir = self.project_root / "docs"
        docs_dir.mkdir(exist_ok=True)

        # Generate API documentation
        print("Generating API documentation...")
        self.run_command(
            [
                self.python_executable,
                "-m",
                "sphinx.apidoc",
                "-o",
                str(docs_dir),
                "-f",
                "-e",
                "src/",
            ]
        )

    def build_package(self):
        """Build the package for distribution."""
        print("Building package...")

        # Clean previous builds
        dist_dir = self.project_root / "dist"
        if dist_dir.exists():
            import shutil

            shutil.rmtree(dist_dir)

        # Build the package
        self.run_command([self.python_executable, "-m", "build"])

    def clean(self):
        """Clean build artifacts."""
        print("Cleaning build artifacts...")

        # Remove Python cache files
        for pattern in ["**/__pycache__", "**/*.pyc", "**/*.pyo"]:
            for path in self.project_root.glob(pattern):
                if path.is_dir():
                    import shutil

                    shutil.rmtree(path)
                else:
                    path.unlink()

        # Remove build directories
        for dir_name in ["build", "dist", ".pytest_cache", ".coverage", "htmlcov"]:
            dir_path = self.project_root / dir_name
            if dir_path.exists():
                import shutil

                shutil.rmtree(dir_path)

    def validate_environment(self):
        """Validate the environment and configuration."""
        print("Validating environment...")

        # Check if .env file exists
        env_file = self.project_root / ".env"
        if not env_file.exists():
            print("Warning: .env file not found. Please create one from .env.example")

        # Check Python version
        python_version = sys.version_info
        if python_version < (3, 11):
            raise BuildError(f"Python 3.11+ required, found {python_version.major}.{python_version.minor}")

        print(f"Python version: {python_version.major}.{python_version.minor}.{python_version.micro}")

    def build(
        self,
        skip_tests: bool = False,
        skip_quality: bool = False,
        skip_docs: bool = False,
        coverage: bool = True,
        clean_first: bool = False,
    ):
        """Run the complete build process."""
        try:
            print("=" * 60)
            print("Starting LangGraph AI Pipeline Build Process")
            print("=" * 60)

            if clean_first:
                self.clean()

            self.validate_environment()
            self.setup_environment()

            if not skip_quality:
                self.check_code_quality()

            if not skip_tests:
                self.run_tests(coverage=coverage)

            if not skip_docs:
                self.generate_docs()

            print("=" * 60)
            print("Build completed successfully!")
            print("=" * 60)

        except Exception as e:
            print(f"Build failed: {e}")
            sys.exit(1)


def main():
    """Main entry point for the build script."""
    parser = argparse.ArgumentParser(description="Build script for LangGraph AI Pipeline")

    parser.add_argument("--skip-tests", action="store_true", help="Skip running tests")
    parser.add_argument("--skip-quality", action="store_true", help="Skip code quality checks")
    parser.add_argument("--skip-docs", action="store_true", help="Skip documentation generation")
    parser.add_argument("--no-coverage", action="store_true", help="Skip coverage reporting")
    parser.add_argument("--clean", action="store_true", help="Clean before building")
    parser.add_argument("--quality-only", action="store_true", help="Run only quality checks")
    parser.add_argument("--test-only", action="store_true", help="Run only tests")
    parser.add_argument("--docs-only", action="store_true", help="Run only documentation generation")

    args = parser.parse_args()

    project_root = Path(__file__).parent.parent
    builder = ProjectBuilder(project_root)

    if args.quality_only:
        builder.validate_environment()
        builder.setup_environment()
        builder.check_code_quality()
    elif args.test_only:
        builder.validate_environment()
        builder.setup_environment()
        builder.run_tests(coverage=not args.no_coverage)
    elif args.docs_only:
        builder.validate_environment()
        builder.setup_environment()
        builder.generate_docs()
    else:
        builder.build(
            skip_tests=args.skip_tests,
            skip_quality=args.skip_quality,
            skip_docs=args.skip_docs,
            coverage=not args.no_coverage,
            clean_first=args.clean,
        )


if __name__ == "__main__":
    main()
