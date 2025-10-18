from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="medvision",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Multimodal Medical Report Analyzer with Explainable AI",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/medvision",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Healthcare Industry",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
    ],
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1.0",
        "transformers>=4.35.0",
        "fastapi>=0.104.0",
        "streamlit>=1.28.0",
        "numpy>=1.24.0",
        "pandas>=2.1.0",
        "pillow>=10.1.0",
        "pydicom>=2.4.0",
    ],
    entry_points={
        "console_scripts": [
            "medvision-train=medvision.training.train:main",
            "medvision-infer=medvision.inference.predict:main",
            "medvision-api=medvision.api.main:start_server",
        ],
    },
)
