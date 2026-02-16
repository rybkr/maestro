.PHONY: install fmt lint check clean

help: # @help Show available targets
	@awk 'BEGIN {FS=":.*?# @help "} \
	/^[a-zA-Z0-9_.-]+:.*?# @help / {printf "  %-18s %s\n", $$1, $$2}' \
	$(firstword $(MAKEFILE_LIST))

install: venv # @help Install developer dependencies
	uv sync

format: # @help Autoformat source code
	ruff format .

lint: # @help Run format and lint checks
	ruff format --check .
	ruff check . --fix

clean: # @help Remove build artifacts and caches
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -type d -name .ruff_cache -exec rm -rf {} +
	rm -rf dist/ build/ *.egg-info
