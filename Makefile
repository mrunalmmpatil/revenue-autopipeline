PY := .venv/bin/python

.PHONY: venv install test lint synth demo demo-llm notebooks

venv:
	uv venv --python 3.12 .venv || python3 -m venv .venv

install:
	uv pip install --python .venv/bin/python -e ".[dev,llm]" || .venv/bin/pip install -e ".[dev,llm]"

test:
	$(PY) -m pytest

lint:
	.venv/bin/ruff check src tests

synth:
	$(PY) -m autopipeline.cli synth -o data/demo.csv -n 1000 --seed 42

demo: synth
	AUTOPIPELINE_LLM__ENABLED=false $(PY) -m autopipeline.cli run data/demo.csv --target total_spa_revenue

demo-llm: synth
	$(PY) -m autopipeline.cli run data/demo.csv --target total_spa_revenue

notebooks:
	for nb in notebooks/0*.ipynb; do .venv/bin/papermill --cwd notebooks "$$nb" "$$nb"; done
