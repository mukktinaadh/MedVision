#Makefile for MedVision

.PHONY: install setup data train demo test clean

# Install dependencies
install:
	pip install --upgrade pip
	pip install -r requirements.txt
	pip install -e .

# Complete setup
setup: install
	python scripts/download_models.py
	python scripts/generate_synthetic_data.py --samples 100

# Generate data only
data:
	python scripts/generate_synthetic_data.py --samples 100

# Train model
train:
	python medvision/training/train.py --data_dir data/synthetic --epochs 5

# Run demo
demo:
	streamlit run ui/streamlit_app.py

# Run tests
test:
	pytest tests/ -v --cov=medvision

# Clean generated files
clean:
	rm -rf outputs/ mlruns/ logs/
	rm -rf **/__pycache__ **/*.pyc
	find . -type d -name "*.egg-info" -exec rm -rf {} +
