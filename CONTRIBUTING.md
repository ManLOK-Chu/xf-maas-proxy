# Contributing to xf-maas-proxy

First off, thanks for taking the time to contribute! All types of contributions are encouraged and valued.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [How Can I Contribute?](#how-can-i-contribute)
  - [Reporting Bugs](#reporting-bugs)
  - [Suggesting Enhancements](#suggesting-enhancements)
  - [Pull Requests](#pull-requests)
- [Development Setup](#development-setup)
- [Style Guidelines](#style-guidelines)
- [Commit Messages](#commit-messages)

## Code of Conduct

This project and everyone participating in it is governed by our [Code of Conduct](CODE-OF-CONDUCT.md). By participating, you are expected to uphold this code.

## How Can I Contribute?

### Reporting Bugs

Before creating a bug report, please check the existing issues to see if the problem has already been reported. When you are creating a bug report, please include as many details as possible:

- **Use a clear and descriptive title** for the issue.
- **Describe the exact steps to reproduce the problem**.
- **Provide specific examples** to demonstrate the steps.
- **Describe the behavior you observed** and why it is a problem.
- **Explain which behavior you expected to see instead**.
- **Include code samples and logs** if applicable.

### Suggesting Enhancements

Enhancement suggestions are tracked as GitHub issues. When creating an enhancement suggestion, please include:

- **Use a clear and descriptive title**.
- **Provide a step-by-step description of the suggested enhancement**.
- **Provide specific examples** to demonstrate the enhancement.
- **Explain why this enhancement would be useful**.

### Pull Requests

1. Fork the repository and create your branch from `main`.
2. Set up the [development environment](#development-setup).
3. Make your changes.
4. Ensure the test suite passes and code style checks are clean.
5. Update documentation if needed.
6. Submit a pull request with a clear description of the changes.

## Development Setup

This project uses [uv](https://github.com/astral-sh/uv) for dependency management and [Task](https://taskfile.dev/) for common commands.

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- [Task](https://taskfile.dev/installation/) (optional but recommended)

### Install Dependencies

```bash
uv pip install -r requirements.txt
```

### Run the Development Server

```bash
task dev
```

Or directly with uvicorn:

```bash
uv run uvicorn app.main:app --reload
```

### Running Tests

```bash
task test
```

With coverage:

```bash
task test:cov
```

To run a single test:

```bash
uv run pytest -v tests/test_proxy.py::TestProxyChatCompletion::test_non_streaming_success
```

### Code Formatting and Linting

```bash
task fmt       # Format code
task lint      # Check linting
task lint:fix  # Fix linting issues
```

## Style Guidelines

- Follow [PEP 8](https://peps.python.org/pep-0008/) style conventions.
- Code is formatted and linted with [ruff](https://docs.astral.sh/ruff/).
- Use type hints where appropriate.
- Write docstrings for public functions and classes.
- Keep functions focused and modular.

## Commit Messages

We follow [Conventional Commits](https://www.conventionalcommits.org/) for commit messages:

- `feat:` — A new feature
- `fix:` — A bug fix
- `docs:` — Documentation only changes
- `style:` — Code style changes (formatting, missing semi colons, etc)
- `refactor:` — Code changes that neither fix a bug nor add a feature
- `perf:` — Performance improvements
- `test:` — Adding or correcting tests
- `chore:` — Changes to the build process or auxiliary tools

Example:

```
feat: add support for embedding proxy endpoint

- Add /v1/embeddings route
- Implement request/response adapter for MaaS embedding format
```

## License

By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).
