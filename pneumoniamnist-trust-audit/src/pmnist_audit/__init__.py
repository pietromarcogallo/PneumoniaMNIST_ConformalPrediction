"""Trust audit of a pediatric chest X-ray classifier (PneumoniaMNIST).

The analysis modules (`conformal`, `stats`, `mia`) depend on NumPy/SciPy/scikit-learn only,
so every number in the notebooks can be reproduced from the files in `results/` without
PyTorch. The modules that touch the network (`data`, `model`, `cams`, `backdoor`) import
PyTorch when they are used.
"""

__version__ = "1.0.0"

CLASSES = ("normal", "pneumonia")
