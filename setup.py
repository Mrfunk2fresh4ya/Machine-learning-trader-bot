from setuptools import setup, find_packages

setup(
    name="ml-trading-bot",
    version="1.0.0",
    description="Machine Learning Trading Bot for MetaTrader 5",
    author="ML Trading Bot Team",
    author_email="example@example.com",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.19.5",
        "pandas>=1.3.0",
        "matplotlib>=3.4.2",
        "MetaTrader5>=5.0.34",
        "scikit-learn>=0.24.2",
        "tensorflow>=2.6.0",
        "keras>=2.6.0",
        "joblib>=1.0.1",
    ],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Financial and Insurance Industry",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Topic :: Office/Business :: Financial :: Investment",
    ],
    python_requires=">=3.7",
) 