# src/models/input_layer/positional.py

import math
import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Codificación posicional sinusoidal fija """

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        if d_model <= 0 or max_len <= 0:
            raise ValueError(f"d_model ({d_model}) y max_len ({max_len}) deben ser > 0.")

        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        # Recorte defensivo por si d_model fuera impar
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])

        # Forma (1, max_len, d_model) para broadcasting sobre el eje del batch
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            raise ValueError(
                f"La longitud de secuencia ({seq_len}) excede max_len ({self.pe.size(1)})."
            )
        return x + self.pe[:, :seq_len, :]