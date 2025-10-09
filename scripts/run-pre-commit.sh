#!/bin/bash
# Script to run pre-commit hooks

echo "Running pre-commit hooks..."
uv run pre-commit run --all-files

if [ $? -eq 0 ]; then
    echo "✅ All pre-commit hooks passed!"
else
    echo "❌ Some pre-commit hooks failed. Please fix the issues and try again."
    exit 1
fi
