# BELONG — the model, and nothing else.
#
# `core.paths.Paths` finds the repo root by looking for this file next to
# pyproject.toml, so keep it here.

.PHONY: test syntax lint

# The offline suite: no weights, no dataset, no cluster.
test:
	PYTHONPATH=. python3 -m pytest -q -m "not needs_data"

# Compile-check every module.
syntax:
	python3 -m compileall -q core tests

lint:
	ruff check core tests
