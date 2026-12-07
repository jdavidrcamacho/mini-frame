.PHONY: install check-format fix-format check-lint check-type check-docstring \
	check-static fix-static run-tests run-examples build-package check-package \
	check-all clean

PYTHON_FILES := miniframe tests examples

install:
	poetry install --all-extras

check-format:
	poetry run ruff format --check $(PYTHON_FILES)

fix-format:
	poetry run ruff format $(PYTHON_FILES)

check-lint:
	poetry run ruff check $(PYTHON_FILES)

check-type:
	poetry run mypy miniframe

check-docstring:
	poetry run pydocstyle --select=D100,D104 miniframe

check-static: check-format check-lint check-type check-docstring

fix-static:
	poetry run ruff check --fix $(PYTHON_FILES)
	$(MAKE) fix-format

run-tests:
	poetry run pytest --cov=miniframe --cov-report=term-missing

run-examples:
	MPLBACKEND=Agg poetry run python examples/biggp_plot.py
	MPLBACKEND=Agg poetry run python examples/smallgp_plot.py
	poetry run python examples/smallgp_likelihood.py

build-package:
	poetry build

check-package: build-package
	poetry run twine check dist/*

check-all: check-static run-tests check-package

clean:
	rm -rf build dist .coverage .mypy_cache .pytest_cache .ruff_cache
