.PHONY: check lint lint-python lint-markdown lint-bash test coverage paper lint-tex

check: lint test

lint: lint-python lint-markdown lint-bash

lint-python:
	poetry run ruff check .
	poetry run ruff format --check .
	poetry run mypy

lint-markdown:
	poetry run pymarkdown scan README.md CONTRIBUTING.md docs/

lint-bash:
	poetry run shellcheck -x configure.sh experiments/*.sh paper/scripts/*.sh
	poetry run shfmt -d -i 2 -ci configure.sh experiments/*.sh paper/scripts/*.sh

test:
	poetry run pytest --pyargs tests

coverage:
	poetry run pytest --cov --cov-report=term --pyargs tests

paper:
	bash paper/scripts/paper.sh build

lint-tex:
	bash paper/scripts/paper.sh lint
