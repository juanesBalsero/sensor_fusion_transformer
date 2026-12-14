# src/data_pipeline/normalization.py

from typing import Any, Protocol
import numpy as np


class ModalityScaler(Protocol):
    """Contrato común para cualquier estrategia de normalización."""

    def fit(self, x: np.ndarray) -> "ModalityScaler": ...
    def transform(self, x: np.ndarray) -> np.ndarray: ...
    def inverse_transform(self, x_norm: np.ndarray) -> np.ndarray: ...
    def get_params(self) -> dict[str, Any]: ...


class MinMaxSymScaler:
    """Escala cada canal independientemente al rango [-1, 1]"""

    def __init__(self, clip: bool = False) -> None:
        self.clip = clip
        self.x_min_: np.ndarray | None = None
        self.x_max_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "MinMaxSymScaler":
        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError(f"Se esperaba arreglo 2D no vacío (N, C), recibido: {x.shape}")
        self.x_min_ = x.min(axis=0).astype(np.float32)
        self.x_max_ = x.max(axis=0).astype(np.float32)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if x.shape[0] == 0:
            return x.copy()

        span = self.x_max_ - self.x_min_
        safe_span = np.where(span == 0.0, 1.0, span)
        x_norm = 2.0 * (x - self.x_min_) / safe_span - 1.0
        # Si un canal fuera constante en train, lo deja en 0.0
        x_norm = np.where(span == 0.0, 0.0, x_norm)

        if self.clip:
            x_norm = np.clip(x_norm, -1.0, 1.0)
        return np.ascontiguousarray(x_norm, dtype=np.float32)

    def inverse_transform(self, x_norm: np.ndarray) -> np.ndarray:
        span = self.x_max_ - self.x_min_
        x = ((x_norm + 1.0) / 2.0) * span + self.x_min_
        return np.ascontiguousarray(x, dtype=np.float32)

    def get_params(self) -> dict[str, Any]:
        return {"method": "minmax_sym", "x_min": self.x_min_, "x_max": self.x_max_}


class DivideConstantScaler:
    def __init__(self, constant: float) -> None:
        if constant == 0.0:
            raise ValueError("La constante de normalización no puede ser 0.")
        self.constant = float(constant)

    def fit(self, x: np.ndarray) -> "DivideConstantScaler":
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if x.shape[0] == 0:
            return x.copy()
        return np.ascontiguousarray(x / self.constant, dtype=np.float32)

    def inverse_transform(self, x_norm: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(x_norm * self.constant, dtype=np.float32)

    def get_params(self) -> dict[str, Any]:
        return {"method": "divide_constant", "constant": self.constant}

def build_scaler(norm_cfg: dict[str, Any]) -> ModalityScaler:
    """Fábrica modular de escaladores según la configuración de cada modalidad."""
    method = norm_cfg["method"]
    if method == "minmax_sym":
        return MinMaxSymScaler(clip=bool(norm_cfg.get("clip", False)))
    if method == "divide_constant":
        return DivideConstantScaler(constant=float(norm_cfg["constant"]))
    raise ValueError(f"Método de normalización '{method}' no soportado.")


class ModalityNormalizer:
    """Administra un escalador independiente por modalidad."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.scalers: dict[str, ModalityScaler] = {
            mod_name: build_scaler(mod_cfg["normalization"])
            for mod_name, mod_cfg in config["modalities"].items()
        }

    def fit(self, train_signals: dict[str, np.ndarray]) -> "ModalityNormalizer":
        for mod_name, scaler in self.scalers.items():
            scaler.fit(train_signals[mod_name])
        return self

    def transform(self, signals: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {
            mod_name: self.scalers[mod_name].transform(arr)
            for mod_name, arr in signals.items()
        }

    def inverse_transform(self, signals: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {
            mod_name: self.scalers[mod_name].inverse_transform(arr)
            for mod_name, arr in signals.items()
        }

    def fit_transform_splits(
        self,
        splits: dict[str, dict[str, np.ndarray]],
    ) -> dict[str, dict[str, np.ndarray]]:
        """Ajusta SOLO con splits['train'] y transforma train, val y test."""
        self.fit(splits["train"])
        return {
            split_name: self.transform(mod_dict)
            for split_name, mod_dict in splits.items()
        }


if __name__ == "__main__":
    from src.data_pipeline.loader import load_train_test_data
    from src.data_pipeline.resampling import resample_all_modalities
    from src.data_pipeline.splitting import split_train_val

    raw_train, raw_test, cfg = load_train_test_data("config/input_config.yaml")
    synced_train = resample_all_modalities(raw_train, cfg)
    synced_test = resample_all_modalities(raw_test, cfg)
    splits = split_train_val(synced_train, synced_test, cfg)

    normalizer = ModalityNormalizer(cfg)
    norm_splits = normalizer.fit_transform_splits(splits)

    print("=== VERIFICACIÓN DE NORMALIZACIÓN ===")
    for split_name, mod_dict in norm_splits.items():
        print(f"\nSplit: '{split_name}'")
        for mod_name, arr in mod_dict.items():
            if arr.shape[0] == 0:
                print(f"  - {mod_name}: vacío")
                continue
            print(
                f"  - {mod_name}: shape={arr.shape} | "
                f"min={arr.min(axis=0).round(4)} | max={arr.max(axis=0).round(4)}"
            )

    recovered = normalizer.inverse_transform(norm_splits["train"])
    max_err = max(
        float(np.max(np.abs(recovered[m] - splits["train"][m])))
        for m in splits["train"]
    )
    print(f"\nError máximo de reconstrucción (inverse_transform): {max_err:.2e}")