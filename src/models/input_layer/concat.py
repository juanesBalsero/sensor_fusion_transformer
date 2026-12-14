# src/models/input_layer/concat.py

from collections.abc import Sequence
import torch
import torch.nn as nn


class MultimodalConcat(nn.Module):
    """
    Concatena tensores de distintas modalidades a lo largo del eje de canales (dim=-1)
    respetando un orden explícito y determinista.
    Entrada:  dict[str, Tensor(B, L, C_mod)]
    Salida:   Tensor(B, L, C_total)
    """

    def __init__(self, modality_order: Sequence[str]) -> None:
        super().__init__()
        if not modality_order:
            raise ValueError("modality_order no puede estar vacío.")
        self.modality_order = tuple(modality_order)

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        missing = [m for m in self.modality_order if m not in inputs]
        if missing:
            raise KeyError(
                f"Faltan modalidades requeridas en el batch: {missing}. "
                f"Disponibles: {list(inputs.keys())}"
            )

        tensors: list[torch.Tensor] = []
        ref_shape: tuple[int, int] | None = None

        for mod_name in self.modality_order:
            tensor = inputs[mod_name]
            if tensor.ndim != 3:
                raise ValueError(
                    f"La modalidad '{mod_name}' debe tener 3 dimensiones (B, L, C), "
                    f"recibido: {tuple(tensor.shape)}"
                )
            bl_shape = (tensor.shape[0], tensor.shape[1])
            if ref_shape is None:
                ref_shape = bl_shape
            elif bl_shape != ref_shape:
                raise ValueError(
                    f"Desajuste de (B, L) en '{mod_name}': {bl_shape} vs esperado {ref_shape}"
                )
            tensors.append(tensor)

        return torch.cat(tensors, dim=-1)