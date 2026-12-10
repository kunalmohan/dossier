.PHONY: install test lint format demo eval check

install:
	uv venv --python 3.12 -q
	VIRTUAL_ENV=.venv uv pip install -q -e ".[dev]"

test:
	.venv/bin/pytest -q

lint:
	.venv/bin/ruff check .
	.venv/bin/ruff format --check .

format:
	.venv/bin/ruff format .
	.venv/bin/ruff check --fix .

demo:
	.venv/bin/dossier demo

eval:
	.venv/bin/dossier eval --out evals/results/baseline.json

check: lint test
