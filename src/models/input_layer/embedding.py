# src/models/input_layer/embedding.py

import math
import torch
import torch.nn as nn


class LinearEmbedding(nn.Module):
    """
    Proyección lineal paso a paso temporal: (B, L, C_total) -> (B, L, d_model).
    """

    def __init__(
        self,
        c_in: int,
        d_model: int,
        scale_embedding: bool = False,
    ) -> None:
        super().__init__()
        if c_in <= 0 or d_model <= 0:
            raise ValueError(f"c_in ({c_in}) y d_model ({d_model}) deben ser > 0.")

        self.c_in = c_in
        self.d_model = d_model
        self.scale = math.sqrt(d_model) if scale_embedding else 1.0
        self.projection = nn.Linear(c_in, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.c_in:
            raise ValueError(
                f"Se esperaban {self.c_in} canales de entrada, recibido: {x.shape[-1]}"
            )
        return self.projection(x) * self.scale