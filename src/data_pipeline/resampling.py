# src/data_pipeline/resampling.py

from fractions import Fraction
from typing import Any, Callable
import warnings
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import resample_poly


def _compute_rational_ratio(fs_orig: float, fs_target: float, max_denominator: int = 1000) -> tuple[int, int]:
    """Calcula la razón entera irreducible"""
    ratio = Fraction(fs_target / fs_orig).limit_denominator(max_denominator)
    return ratio.numerator, ratio.denominator


def resample_poly_signal(signal: np.ndarray, fs_orig: float, fs_target: float) -> np.ndarray:
    """Remuestreo polifásico con filtro antialiasing"""
    if np.isclose(fs_orig, fs_target):
        return signal.copy()

    up, down = _compute_rational_ratio(fs_orig, fs_target)
    resampled = resample_poly(signal, up=up, down=down, axis=0, padtype="line")
    return np.ascontiguousarray(resampled, dtype=np.float32)


def resample_spline_signal(signal: np.ndarray, fs_orig: float, fs_target: float) -> np.ndarray:
    """Remuestreo por spline cúbica sin extrapolación"""
    if np.isclose(fs_orig, fs_target):
        return signal.copy()

    n_orig = signal.shape[0]
    t_orig = np.arange(n_orig, dtype=np.float64) / fs_orig
    # Garantiza t_target[-1] <= t_orig[-1] para evitar extrapolación en los extremos
    n_target = int(np.floor((n_orig - 1) * fs_target / fs_orig)) + 1
    t_target = np.arange(n_target, dtype=np.float64) / fs_target

    spline = CubicSpline(t_orig, signal, axis=0)
    resampled = spline(t_target)
    return np.ascontiguousarray(resampled, dtype=np.float32)


RESAMPLE_METHODS: dict[str, Callable[[np.ndarray, float, float], np.ndarray]] = {
    "poly": resample_poly_signal,
    "spline": resample_spline_signal,
}


def resample_modality(
    signal: np.ndarray,
    fs_orig: float,
    fs_target: float,
    method: str,
) -> np.ndarray:
    """Aplica el remuestreo configurado a una sola modalidad con forma (N, C)."""
    if signal.ndim != 2:
        raise ValueError(f"Se esperaba un arreglo 2D (N, C), pero se recibió forma {signal.shape}.")
    if method not in RESAMPLE_METHODS:
        raise ValueError(
            f"Método de remuestreo '{method}' no soportado. Opciones: {list(RESAMPLE_METHODS.keys())}."
        )
    return RESAMPLE_METHODS[method](signal, fs_orig, fs_target)


def align_signals_length(
    signals: dict[str, np.ndarray],
    max_diff_samples: int = 5,
) -> dict[str, np.ndarray]:
    """
    Recorta todas las modalidades a la longitud mínima común tras remuestrear.
    Emite una advertencia si hay una diferencia grande de duración entre archivos/sensores.
    """
    lengths = {name: arr.shape[0] for name, arr in signals.items()}
    min_len = min(lengths.values())
    max_len = max(lengths.values())

    if (max_len - min_len) > max_diff_samples:
        warnings.warn(
            f"Diferencia de longitud notable entre modalidades tras remuestrear: {lengths}. "
            f"Se recortarán todas a {min_len} muestras; verifica sincronización de inicio/fin.",
            UserWarning,
            stacklevel=2,
        )

    return {
        name: np.ascontiguousarray(arr[:min_len], dtype=np.float32)
        for name, arr in signals.items()
    }


def resample_all_modalities(
    signals: dict[str, np.ndarray],
    config: dict[str, Any],
) -> dict[str, np.ndarray]:
    """remuestrea cada modalidad a fs_target y sincroniza longitudes."""
    fs_target = float(config["data"]["fs_target"])
    resampled: dict[str, np.ndarray] = {}

    for mod_name, arr in signals.items():
        mod_cfg = config["modalities"][mod_name]
        fs_orig = float(mod_cfg["fs_orig"])
        method = mod_cfg.get("resample_method", "poly")
        resampled[mod_name] = resample_modality(arr, fs_orig, fs_target, method)

    return align_signals_length(resampled)


if __name__ == "__main__":
    from src.data_pipeline.loader import load_train_test_data

    raw_train, raw_test, cfg = load_train_test_data("config/input_config.yaml")
    fs_target = cfg["data"]["fs_target"]

    for label, raw_signals in (("train", raw_train), ("test", raw_test)):
        synced_signals = resample_all_modalities(raw_signals, cfg)
        print(f"=== VERIFICACIÓN DE REMUESTREO [{label.upper()}] (@{fs_target} Hz) ===")
        for name, arr in synced_signals.items():
            orig_shape = raw_signals[name].shape
            print(f"  - {name}: {orig_shape} -> {arr.shape} | duración={arr.shape[0] / fs_target:.2f} s")
        print()