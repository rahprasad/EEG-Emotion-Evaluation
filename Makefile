.PHONY: install test lint report ui

install:        ## everything, including EEGNet and the Hugging Face loaders
	pip install -e ".[dev,deep,hf]"

test:           ## python and UI unit tests
	pytest -q
	cd ui && npm test

lint:
	ruff check src scripts tests

report:         ## the synthetic benchmark end to end, about 15 s, no download
	python scripts/run_eval.py --dataset synthetic

ui:             ## re-export the results and serve the report page on 127.0.0.1:4173
	python scripts/export_ui.py
	python scripts/serve_ui.py
