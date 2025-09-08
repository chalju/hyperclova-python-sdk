"""Setup script for HyperClovaX SDK."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="hyperclovax",
    version="0.1.0",
    author="chalju",
    author_email="chalju91@gmail.com",
    description="Python SDK for NAVER Cloud Platform HyperClovaX LLM API",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/chalju/hyperclovax-sdk",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    python_requires=">=3.9",
    install_requires=[
        "httpx>=0.28.1",
        "pydantic>=2.11.7", 
        "python-dotenv>=1.1.1",
        "typing-extensions>=4.15.0",
    ],
    extras_require={
        "dev": [
            "pytest>=8.0.0",
            "numpy>=1.24.0",
        ],
    },
)