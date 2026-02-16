.PHONY: install fmt lint check clean

install:
	uv sync

fmt:
	uv run ruff format .

lint:
	uv run ruff check . --fix

check:
	uv run ruff format --check .
	uv run ruff check .

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -type d -name .ruff_cache -exec rm -rf {} +
	rm -rf dist/ build/ *.egg-info
