# src/data_pipeline/windowing.py

from typing import Any
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def segment_array(
    signal: np.ndarray,
    window_length: int,
    stride: int,
) -> np.ndarray:
    """ Segmenta una señal continua (N, C) en ventanas deslizantes (N_win, L, C). """
    if signal.ndim != 2:
        raise ValueError(f"Se esperaba señal 2D (N, C), recibido: {signal.shape}")
    if window_length <= 0 or stride <= 0:
        raise ValueError(
            f"window_length ({window_length}) y stride ({stride}) deben ser > 0."
        )

    n_samples, n_channels = signal.shape
    if n_samples == 0:
        return np.empty((0, window_length, n_channels), dtype=np.float32)

    if n_samples < window_length:
        raise ValueError(
            f"La señal tiene {n_samples} muestras, menor que window_length={window_length}."
        )

    # sliding_window_view coloca la dimensión de la ventana al final: (N - L + 1, C, L)
    views = sliding_window_view(signal, window_shape=window_length, axis=0)[::stride]
    windows = np.transpose(views, (0, 2, 1))
    return np.ascontiguousarray(windows, dtype=np.float32)


def segment_split(
    signals: dict[str, np.ndarray],
    window_length: int,
    stride: int,
    split_name: str = "",
) -> dict[str, np.ndarray]:
    """Segmenta todas las modalidades de un split y verifica sincronía de ventanas."""
    windowed: dict[str, np.ndarray] = {}
    for mod_name, arr in signals.items():
        windowed[mod_name] = segment_array(arr, window_length=window_length, stride=stride)

    counts = {name: arr.shape[0] for name, arr in windowed.items()}
    if len(set(counts.values())) != 1:
        raise ValueError(
            f"Número desigual de ventanas en '{split_name}': {counts}"
        )

    return windowed


def segment_all_splits(
    norm_splits: dict[str, dict[str, np.ndarray]],
    config: dict[str, Any],
) -> dict[str, dict[str, np.ndarray]]:
    """Aplica la ventana deslizante a train, val y test por separado."""
    win_cfg = config["windowing"]
    window_length = int(win_cfg["length"])
    stride = int(win_cfg["stride"])

    return {
        split_name: segment_split(
            signals=mod_dict,
            window_length=window_length,
            stride=stride,
            split_name=split_name,
        )
        for split_name, mod_dict in norm_splits.items()
    }