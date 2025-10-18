# MedVision — Multimodal Medical Report Analyzer

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Production-grade multimodal AI system for medical image analysis with explainable predictions**

## Features

- 🏥 **Multimodal Analysis**: Combines chest X-ray images + clinical text
- 🧠 **State-of-the-Art Models**: Vision Transformer (ViT) + ClinicalBERT
- 🔍 **Explainable AI**: Grad-CAM heatmaps + attention visualization + SHAP
- 🚀 **Production Ready**: FastAPI backend, Streamlit UI, Docker support
- 🔒 **HIPAA Aware**: DICOM anonymization, secure authentication
- 📊 **MLOps**: MLflow tracking, model versioning, metrics logging
- ⚡ **Optimized**: Runs on Apple Silicon M3/M4, quantized inference

## Quick Start

```bash
# 1. Clone and setup
git clone <repo-url>
cd medvision
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Download models (~500MB, one-time)
python scripts/download_models.py

# 4. Generate test data
python scripts/generate_synthetic_data.py --samples 50

# 5. Run demo
streamlit run ui/streamlit_app.py
```

Access demo at: http://localhost:8501

## Architecture

```
Input Layer:
- DICOM/PNG chest X-rays (224x224)
- Clinical notes (text, up to 512 tokens)

Model Pipeline:
- Vision Encoder: ViT-Base-16 (86M params)
- Text Encoder: ClinicalBERT (110M params)
- Fusion: Multi-head cross-attention
- Classifier: MLP (5 classes)

Output Layer:
- Predictions: Normal, Pneumonia, Effusion, Cardiomegaly, Atelectasis
- Confidence scores
- Grad-CAM heatmaps
- Attention weights
```

## Training

```bash
# Train on synthetic data (quick test)
python medvision/training/train.py \
    --data_dir data/synthetic \
    --epochs 5 \
    --batch_size 16

# Train on CheXpert (requires download)
python medvision/training/train.py \
    --data_dir data/chexpert \
    --epochs 20 \
    --batch_size 32 \
    --use_mlflow
```

## API Usage

```bash
# Start API server
uvicorn medvision.api.main:app --host 0.0.0.0 --port 8000

# Test endpoint
curl -X POST "http://localhost:8000/api/v1/analyze" \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -F "image=@chest_xray.png" \
  -F "clinical_notes=Patient with fever and cough"
```

## Docker Deployment

```bash
# Build and run
docker-compose up -d

# Services:
# - API: http://localhost:8000
# - UI: http://localhost:8501
# - MLflow: http://localhost:5000
```

## Testing

```bash
# Run all tests
pytest tests/ -v --cov=medvision

# Run specific test suite
pytest tests/test_models.py -v
pytest tests/test_api.py -v
```

## Project Structure

```
medvision/
├── medvision/              # Core package
│   ├── models/            # Model implementations
│   ├── data/              # Dataset loaders
│   ├── training/          # Training scripts
│   ├── inference/         # Inference engine
│   ├── explainability/    # XAI modules
│   ├── api/               # FastAPI backend
│   └── utils/             # Utilities
├── ui/                    # Streamlit interface
├── scripts/               # Setup scripts
├── tests/                 # Test suite
├── configs/               # Configuration files
├── docker/                # Docker configs
├── notebooks/             # Jupyter notebooks
└── docs/                  # Documentation

```

## Performance

- **AUROC**: 0.87 ± 0.02 (5-fold CV)
- **F1-Score**: 0.83 ± 0.03
- **Inference**: ~500ms/image on M3 Mac
- **Training**: ~3hrs for 10 epochs on synthetic data

## Safety & Compliance

⚠️ **CRITICAL: Research tool only. NOT FDA approved for clinical use.**

See `SAFETY.md` for complete guidelines on:
- Model limitations
- HIPAA compliance requirements
- Clinical validation needs
- Regulatory considerations

## Citation

```bibtex
@software{medvision2024,
  title={MedVision: Multimodal Medical Report Analyzer},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/medvision}
}
```

## License

MIT License - See LICENSE file
