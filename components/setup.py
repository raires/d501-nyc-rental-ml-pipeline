from setuptools import setup


setup(
    name="pipeline-utils",
    version="0.1",
    description="Local artifact utilities for the MLflow pipeline",
    zip_safe=False,  # avoid eggs, which make the handling of package data cumbersome
    packages=["pipeline_utils"],
    python_requires='>=3.13',
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.13",
        "Development Status :: 4 - Beta",
    ],
    install_requires=[
        "mlflow"
    ]
)
