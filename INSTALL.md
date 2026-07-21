This document consolidates installation instructions for ezpz-evals.

## Local Development
For active feature work:

```bash
pip install -e ".[dev]"
pip install -e ".[gemini,anthropic,extend,llamaindex,gdrive]"
```

## Contributing Setup
For development contributions:

```bash
pip install -e ".[dev]"
```

## Adapter Installation
Install adapter-specific dependencies as needed:

```bash
pip install -e ".[gemini]"
pip install -e ".[openai]"
pip install -e ".[anthropic]"
pip install -e ".[extend]"
pip install -e ".[llamaindex]"
```

## Quick Local Testing
For basic local testing without API keys:

```bash
pip install -e "."
```

This installs the core functionality and can run experiments using the `fake` adapter for local, no-cost testing.

## Testing Setup
To run the full test suite:

```bash
pytest
ruff check
mypy src
```

## Updating Dependencies
When dependencies change, reinstall with:

```bash
pip install -e ".[dev]"
pip install -e ".[gemini,anthropic,extend,llamaindex,gdrive]"
```

## Development Environment
The recommended Python version is 3.10+.

For a fresh environment setup:

```bash
# Create virtual environment  
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```