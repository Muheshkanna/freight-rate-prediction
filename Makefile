.PHONY: install run analysis test clean
install:
	python -m pip install -r requirements.txt
run:
	bash scripts/run_all.sh
analysis:
	bash scripts/run_analysis.sh
test:
	python -m pytest -q
clean:
	rm -rf outputs/* models/*.joblib
