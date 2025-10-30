from typing import Callable, Dict, Tuple
import numpy as np

def f1(x: np.ndarray) -> float:
    return float(np.sum(x**2))

def f3(x: np.ndarray) -> float:
    return float(np.sum(np.cumsum(x)**2))

def f4(x: np.ndarray) -> float:
    return float(np.max(np.abs(x)))

def f6(x: np.ndarray) -> float:
    return float(np.sum(np.floor(x + 0.5)**2))

def f7(x: np.ndarray) -> float:
    indices = np.arange(1, x.size + 1, dtype=float)
    return float(np.sum(indices * x**4) + np.random.rand())

FUNCTIONS: Dict[str, Tuple[Callable[[np.ndarray], float], Tuple[float, float]]] = {
    "F1": (f1, (-100.0, 100.0)),
    "F3": (f3, (-100.0, 100.0)),
    "F4": (f4, (-100.0, 100.0)),
    "F6": (f6, (-100.0, 100.0)),
    "F7": (f7, (-128.0, 128.0)),
}
