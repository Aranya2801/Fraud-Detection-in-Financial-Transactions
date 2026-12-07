.PHONY: install data test lint experiments report scorer serve docker clean

install:
	pip install -e ".[dev,serve]"

data:
	bash scripts/get_data.sh

test:
	pytest -q

lint:
	ruff check fraudlab tests

experiments:
	bash scripts/run_all.sh

report:
	python -m fraudlab.analyze_creditcard
	python -m fraudlab.analyze_elliptic

scorer:
	python -m fraudlab.scorer

serve:
	uvicorn fraudlab.serve:app --port 8000

docker:
	docker build -t fraudlab .
	docker run --rm -p 8000:8000 fraudlab

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
