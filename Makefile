PYTHON ?= python
export PYTHONPATH := src
export HF_HOME ?= $(HOME)/.cache/huggingface

.PHONY: install test benchmark tables app clean
install:
	$(PYTHON) -m pip install -r requirements-dev.txt

test:
	$(PYTHON) -m pytest -q

## headline result: DeBERTa on the official release, reddit-only, matched protocol
benchmark: test
	$(PYTHON) scripts/run_experiment.py deberta --task Sarcasm --dataset official --subset reddit

tables:
	$(PYTHON) scripts/generate_tables.py

app:
	$(PYTHON) -m streamlit run app/streamlit_app.py

clean:
	rm -rf .pytest_cache **/__pycache__
