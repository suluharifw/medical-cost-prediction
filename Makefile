.PHONY: install test lint eda preprocess train evaluate pipeline serve docker

install:        ## Install the package + dev extras (editable)
	pip install -e ".[dev,notebooks]"

test:           ## Run the test suite
	pytest

lint:           ## Lint with ruff
	ruff check src tests app pipeline

eda:            ## Stage 01 - exploratory analysis
	python pipeline/stage_01_exploratory_analysis.py

preprocess:     ## Stage 02 - encoding
	python pipeline/stage_02_preprocessing.py

train:          ## Stage 03 - model training
	python pipeline/stage_03_model_training.py

evaluate:       ## Stage 04 - evaluation
	python pipeline/stage_04_evaluation.py

pipeline: eda preprocess train evaluate  ## Run all stages end to end

serve:          ## Run the Flask app on :5000
	python app/app.py

docker:         ## Build and run the container
	docker build -t medical-cost-prediction . && docker run -p 5000:5000 medical-cost-prediction
