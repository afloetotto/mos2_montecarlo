from setuptools import setup, find_packages


setup(
    name="mos2_montecarlo",
    version="0.1",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=[
        "matplotlib",
        "numpy",
        # "numba",
    ],
)
