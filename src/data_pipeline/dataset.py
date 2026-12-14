# src/data_pipeline/dataset.py

from typing import Any
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class MultimodalWindowDataset(Dataset):
    """
    Dataset de PyTorch para ventanas multimodales sincronizadas.
    Cada __getitem__ devuelve un diccionario {modalidad: Tensor(L, C_mod)}.
    """

    def __init__(self, windows: dict[str, np.ndarray]) -> None:
        if not windows:
            raise ValueError("El diccionario de ventanas no puede estar vacío.")

        n_wins = {name: arr.shape[0] for name, arr in windows.items()}
        seq_lens = {name: arr.shape[1] for name, arr in windows.items()}
        if len(set(n_wins.values())) != 1 or len(set(seq_lens.values())) != 1:
            raise ValueError(
                f"Todas las modalidades deben coincidir en (N_win, L). "
                f"Recibido: {{k: v.shape for k, v in windows.items()}}"
            )

        self.tensors: dict[str, torch.Tensor] = {
            name: torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
            for name, arr in windows.items()
        }
        self._length = next(iter(n_wins.values()))

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {name: tensor[idx] for name, tensor in self.tensors.items()}


def build_dataloaders(
    windowed_splits: dict[str, dict[str, np.ndarray]],
    config: dict[str, Any],
) -> dict[str, DataLoader | None]:
    """
    construye DataLoaders para train, val y test.
    Solo mezcla (shuffle) el conjunto de entrenamiento.
    """
    dl_cfg = config.get("dataloader", {})
    batch_size = int(dl_cfg.get("batch_size", 32))
    shuffle_train = bool(dl_cfg.get("shuffle_train", True))
    drop_last = bool(dl_cfg.get("drop_last", False))
    num_workers = int(dl_cfg.get("num_workers", 0))

    loaders: dict[str, DataLoader | None] = {}
    for split_name, mod_windows in windowed_splits.items():
        dataset = MultimodalWindowDataset(mod_windows)
        if len(dataset) == 0:
            loaders[split_name] = None
            continue

        is_train = split_name == "train"
        loaders[split_name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle_train if is_train else False,
            drop_last=drop_last if is_train else False,
            num_workers=num_workers,
        )

    return loaders


def run_data_pipeline(config_path: str) -> tuple[dict[str, DataLoader | None], Any, dict[str, Any]]:
    """
    Función de conveniencia que encadena los pasos 1 a 6 del pipeline de datos.
    Retorna (dataloaders, normalizer, config).
    """
    from src.data_pipeline.loader import load_train_test_data
    from src.data_pipeline.normalization import ModalityNormalizer
    from src.data_pipeline.resampling import resample_all_modalities
    from src.data_pipeline.splitting import split_train_val
    from src.data_pipeline.windowing import segment_all_splits

    raw_train, raw_test, cfg = load_train_test_data(config_path)
    synced_train = resample_all_modalities(raw_train, cfg)
    synced_test = resample_all_modalities(raw_test, cfg)

    splits = split_train_val(synced_train, synced_test, cfg)

    normalizer = ModalityNormalizer(cfg)
    norm_splits = normalizer.fit_transform_splits(splits)

    windowed_splits = segment_all_splits(norm_splits, cfg)
    loaders = build_dataloaders(windowed_splits, cfg)
    return loaders, normalizer, cfg


if __name__ == "__main__":
    loaders, _, cfg = run_data_pipeline("config/input_config.yaml")

    print("=== VERIFICACIÓN COMPLETA DE DATA PIPELINE (Pasos 1 a 6) ===")
    for split_name, loader in loaders.items():
        if loader is None:
            print(f"  - {split_name:5s}: vacío")
            continue
        batch = next(iter(loader))
        batch_shapes = {k: tuple(v.shape) for k, v in batch.items()}
        print(
            f"  - {split_name:5s}: {len(loader.dataset)} ventanas | "
            f"{len(loader)} batches | primer batch={batch_shapes}"
        )