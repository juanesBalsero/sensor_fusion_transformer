# src/data_pipeline/loader.py

from pathlib import Path
from typing import Any
import numpy as np
import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Carga el archivo YAML de configuración del pipeline."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de configuración: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_raw_txt(
    file_path: str | Path,
    delimiter: str | None = None,
    expected_columns: int | None = None,
) -> np.ndarray:
    """Lee un archivo .txt numérico sin encabezados como arreglo 2D float32."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de datos: {path}")

    try:
        raw_data = np.loadtxt(path, delimiter=delimiter, dtype=np.float32)
    except ValueError as exc:
        raise ValueError(
            f"Error leyendo '{path}'. Revisa el delimitador en input_config.yaml."
        ) from exc

    if raw_data.ndim == 1:
        raw_data = raw_data[:, np.newaxis]

    if expected_columns is not None and raw_data.shape[1] != expected_columns:
        raise ValueError(
            f"En '{path}' se esperaban {expected_columns} columnas, pero tiene {raw_data.shape[1]}."
        )

    return raw_data


def extract_modality_columns(
    raw_data: np.ndarray,
    columns: list[int],
    mod_name: str,
) -> np.ndarray:
    """Extrae columnas de una modalidad garantizando forma 2D: (N_muestras, C_mod)."""
    n_cols = raw_data.shape[1]
    if any(c < 0 or c >= n_cols for c in columns):
        raise IndexError(
            f"Índices {columns} fuera de rango para '{mod_name}' (archivo con {n_cols} columnas)."
        )
    return np.ascontiguousarray(raw_data[:, columns], dtype=np.float32)


def _resolve_file_path(mod_cfg: dict[str, Any], data_cfg: dict[str, Any], split_name: str) -> Path:
    """Resuelve la ruta de archivo para una modalidad y un split ('train' o 'test')."""
    if "file_paths" in mod_cfg and split_name in mod_cfg["file_paths"]:
        return Path(mod_cfg["file_paths"][split_name])
    if split_name not in data_cfg.get("splits", {}):
        raise KeyError(f"Split '{split_name}' no definido en data.splits de input_config.yaml.")
    return Path(data_cfg["splits"][split_name]["default_file_path"])


def load_sensor_data(
    config_path: str | Path,
    split_name: str = "train",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Carga todas las modalidades activas correspondientes a un split ('train' o 'test')."""
    config = load_config(config_path)
    data_cfg = config["data"]
    file_cache: dict[tuple[Path, str | None], np.ndarray] = {}
    signals: dict[str, np.ndarray] = {}

    for mod_name, mod_cfg in config["modalities"].items():
        file_path = _resolve_file_path(mod_cfg, data_cfg, split_name)
        delimiter = mod_cfg.get("delimiter", data_cfg.get("default_delimiter"))
        expected_cols = mod_cfg.get("expected_columns", data_cfg.get("default_expected_columns"))

        cache_key = (file_path.resolve(), delimiter)
        if cache_key not in file_cache:
            file_cache[cache_key] = read_raw_txt(
                file_path=file_path,
                delimiter=delimiter,
                expected_columns=expected_cols,
            )

        signals[mod_name] = extract_modality_columns(
            raw_data=file_cache[cache_key],
            columns=mod_cfg["columns"],
            mod_name=mod_name,
        )

    return signals, config


def load_train_test_data(
    config_path: str | Path,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Carga los archivos de entrenamiento y prueba definidos en la configuración."""
    train_signals, config = load_sensor_data(config_path, split_name="train")
    test_signals, _ = load_sensor_data(config_path, split_name="test")
    return train_signals, test_signals, config


def audit_signals(signals: dict[str, np.ndarray], config: dict[str, Any], label: str = "train") -> None:
    """Diagnóstico por modalidad usando la frecuencia original propia de cada sensor."""
    print(f"=== AUDITORÍA DE SEÑALES [{label.upper()}] ===")
    for mod_name, arr in signals.items():
        mod_cfg = config["modalities"][mod_name]
        fs_orig = mod_cfg["fs_orig"]
        n_samples, n_channels = arr.shape
        duration_s = n_samples / fs_orig
        nan_count = int(np.isnan(arr).sum())
        inf_count = int(np.isinf(arr).sum())
        names = mod_cfg.get("names", [f"ch{i}" for i in range(n_channels)])

        print(f"\nModalidad: '{mod_name}' | Forma: {arr.shape} | fs_orig={fs_orig} Hz | Duración: {duration_s:.2f} s")
        print(f"  NaNs: {nan_count} | Infs: {inf_count}")

        for idx, ch_name in enumerate(names):
            col = arr[:, idx]
            diffs = np.abs(np.diff(col))
            pct_constant = float((diffs == 0).mean() * 100.0)
            max_jump = float(diffs.max()) if diffs.size > 0 else 0.0
            print(
                f"  - {ch_name}: min={col.min():.4f}, max={col.max():.4f}, "
                f"mean={col.mean():.4f}, std={col.std():.4f} | "
                f"muestras repetidas={pct_constant:.1f}% | salto máx={max_jump:.4f}"
            )


if __name__ == "__main__":
    train_sig, test_sig, cfg = load_train_test_data("config/input_config.yaml")
    audit_signals(train_sig, cfg, label="train")
    print()
    audit_signals(test_sig, cfg, label="test")