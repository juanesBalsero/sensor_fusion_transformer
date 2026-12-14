# src/models/input_layer/input_layer.py

from typing import Any
import torch
import torch.nn as nn

from src.models.input_layer.concat import MultimodalConcat
from src.models.input_layer.embedding import LinearEmbedding
from src.models.input_layer.positional import SinusoidalPositionalEncoding


class TransformerInputLayer(nn.Module):
    """
    Bloque de entrada completo del Improved Transformer:
        dict[mod -> (B, L, C_mod)]
          -> MultimodalConcat        -> (B, L, C_total)
          -> Embedding               -> (B, L, d_model)
          -> PositionalEncoding      -> (B, L, d_model)
          -> Dropout                 -> (B, L, d_model)
    """

    def __init__(
        self,
        concat: nn.Module,
        embedding: nn.Module,
        positional: nn.Module,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.concat = concat
        self.embedding = embedding
        self.positional = positional
        self.dropout = nn.Dropout(p=dropout)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "TransformerInputLayer":
        """Construye el InputLayer completo leyendo directamente input_config.yaml."""
        layer_cfg = config["input_layer"]
        modalities_cfg = config["modalities"]

        modality_order = list(layer_cfg["modality_order"])
        c_total = sum(len(modalities_cfg[m]["columns"]) for m in modality_order)
        d_model = int(layer_cfg["d_model"])
        dropout = float(layer_cfg.get("dropout", 0.2))
        scale_embedding = bool(layer_cfg.get("scale_embedding", False))
        max_len = int(layer_cfg.get("max_len", 512))

        return cls(
            concat=MultimodalConcat(modality_order=modality_order),
            embedding=LinearEmbedding(
                c_in=c_total,
                d_model=d_model,
                scale_embedding=scale_embedding,
            ),
            positional=SinusoidalPositionalEncoding(d_model=d_model, max_len=max_len),
            dropout=dropout,
        )

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        x = self.concat(inputs)
        x = self.embedding(x)
        x = self.positional(x)
        return self.dropout(x)


if __name__ == "__main__":
    from src.data_pipeline.dataset import run_data_pipeline

    loaders, _, cfg = run_data_pipeline("config/input_config.yaml")
    input_layer = TransformerInputLayer.from_config(cfg)
    input_layer.eval()

    batch = next(iter(loaders["train"]))
    with torch.no_grad():
        x_concat = input_layer.concat(batch)
        out = input_layer(batch)

    n_params = sum(p.numel() for p in input_layer.parameters() if p.requires_grad)
    print("=== VERIFICACIÓN END-TO-END: DATA PIPELINE -> INPUT LAYER ===")
    print(f"  Batch de entrada : { {k: tuple(v.shape) for k, v in batch.items()} }")
    print(f"  Tras concat      : {tuple(x_concat.shape)}")
    print(f"  Salida final     : {tuple(out.shape)} | dtype={out.dtype}")
    print(f"  NaNs / Infs      : {int(torch.isnan(out).sum())} / {int(torch.isinf(out).sum())}")
    print(f"  Parámetros entrenables: {n_params}")