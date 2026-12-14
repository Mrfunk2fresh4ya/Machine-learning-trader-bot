from setuptools import find_packages, setup

setup(
    name="ml-trading-bot",
    version="2.0.0",
    description="Machine-learning trading bot for MetaTrader 5",
    packages=find_packages(exclude=["tests"]),
    py_modules=["main"],
    install_requires=[
        "numpy>=1.24",
        "pandas>=2.0",
        "matplotlib>=3.7",
        "scikit-learn>=1.3",
        "joblib>=1.3",
        'MetaTrader5>=5.0.45; platform_system == "Windows"',
    ],
    extras_require={"dev": ["pytest>=7"]},
    entry_points={"console_scripts": ["ml-trading-bot=main:main"]},
    classifiers=[
        "Development Status :: 4 - Beta",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Operating System :: Microsoft :: Windows",
    ],
    python_requires=">=3.9",
)
