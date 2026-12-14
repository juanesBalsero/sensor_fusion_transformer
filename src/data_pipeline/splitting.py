# src/data_pipeline/splitting.py

from typing import Any
import numpy as np


def _validate_synchronized_lengths(signals: dict[str, np.ndarray], split_label: str) -> int:
    """Comprueba que todas las modalidades de un split compartan la misma longitud."""
    lengths = {name: arr.shape[0] for name, arr in signals.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(
            f"Las modalidades en '{split_label}' no tienen la misma longitud: {lengths}"
        )
    return next(iter(lengths.values()))


def split_train_val(
    train_signals: dict[str, np.ndarray],
    test_signals: dict[str, np.ndarray],
    config: dict[str, Any],
) -> dict[str, dict[str, np.ndarray]]:
    """
    Orquestador del paso 3 para datasets con archivos train y test separados:
    - Toma el tramo final `val_ratio` del conjunto train como validación.
    - Conserva el conjunto test externo intacto.
    """
    val_ratio = float(config["splitting"]["val_ratio"])
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio debe estar en [0.0, 1.0), recibido: {val_ratio}")

    n_train_total = _validate_synchronized_lengths(train_signals, "train")
    _validate_synchronized_lengths(test_signals, "test")

    end_train = n_train_total - int(round(n_train_total * val_ratio))

    splits: dict[str, dict[str, np.ndarray]] = {"train": {}, "val": {}, "test": {}}
    for mod_name, arr in train_signals.items():
        splits["train"][mod_name] = np.ascontiguousarray(arr[:end_train], dtype=np.float32)
        splits["val"][mod_name] = np.ascontiguousarray(arr[end_train:], dtype=np.float32)
        splits["test"][mod_name] = np.ascontiguousarray(test_signals[mod_name], dtype=np.float32)

    return splits


if __name__ == "__main__":
    from src.data_pipeline.loader import load_train_test_data
    from src.data_pipeline.resampling import resample_all_modalities

    raw_train, raw_test, cfg = load_train_test_data("config/input_config.yaml")
    synced_train = resample_all_modalities(raw_train, cfg)
    synced_test = resample_all_modalities(raw_test, cfg)

    splits = split_train_val(synced_train, synced_test, cfg)

    print("=== VERIFICACIÓN DE PARTICIÓN (Pasos 1 a 3) ===")
    for split_name, mod_dict in splits.items():
        shapes = {k: v.shape for k, v in mod_dict.items()}
        print(f"  - {split_name:5s}: {shapes}")