# tests/inspect_input_layer.py

import torch
import torch.nn.functional as F

from src.data_pipeline.dataset import run_data_pipeline
from src.models.input_layer.input_layer import TransformerInputLayer


def inspect_input_layer(config_path: str = "config/input_config.yaml") -> None:
    torch.manual_seed(42)
    loaders, _, cfg = run_data_pipeline(config_path)
    batch = next(iter(loaders["train"]))

    model = TransformerInputLayer.from_config(cfg)
    model.eval()

    print("=== 1. INTEGRIDAD DE CANALES (concat) ===")
    with torch.no_grad():
        x_concat = model.concat(batch)
        ok_semg = torch.allclose(x_concat[:, :, :2], batch["semg"])
        ok_angle = torch.allclose(x_concat[:, :, 2:], batch["angle"])
    print(f"  semg intacto en canales [0:2] : {ok_semg}")
    print(f"  angle intacto en canal  [2:3] : {ok_angle}")

    print("\n=== 2. AISLAMIENTO TEMPORAL (perturbar solo t=10 ms) ===")
    batch_perturbed = {k: v.clone() for k, v in batch.items()}
    batch_perturbed["semg"][0, 10, 0] += 0.5  # Perturbación puntual en ventana 0, t=10

    with torch.no_grad():
        out_base = model(batch)
        out_pert = model(batch_perturbed)
        diff_per_t = (out_pert[0] - out_base[0]).abs().max(dim=-1).values  # Forma (L,)
        changed_steps = torch.where(diff_per_t > 0)[0].tolist()
        max_other_win_diff = (out_pert[1:] - out_base[1:]).abs().max().item()
    print(f"  Instantes modificados en ventana 0 (esperado [10]): {changed_steps}")
    print(f"  Cambio máx en t=10                                : {diff_per_t[10].item():.4f}")
    print(f"  Cambio máx en otras ventanas (esperado 0.0)       : {max_other_win_diff:.6f}")

    print("\n=== 3. BALANCE DE ENERGÍA: SEÑAL (embedding) vs POSICIÓN (PE) ===")
    with torch.no_grad():
        x_emb = model.embedding(x_concat)
        pe_slice = model.positional.pe[:, : x_emb.size(1), :]
        x_pos = model.positional(x_emb)

        emb_norm = x_emb.norm(dim=-1).mean().item()
        pe_norm = pe_slice.norm(dim=-1).mean().item()
        ratio = emb_norm / pe_norm

    print(f"  Embedding -> mean={x_emb.mean():.4f}, std={x_emb.std():.4f}, norma L2 media={emb_norm:.4f}")
    print(f"  PosEnc    -> mean={pe_slice.mean():.4f}, std={pe_slice.std():.4f}, norma L2 media={pe_norm:.4f}")
    print(f"  Salida    -> mean={x_pos.mean():.4f}, std={x_pos.std():.4f}")
    print(f"  Relación Señal/Posición (emb_norm / pe_norm): {ratio:.4f}")
    if ratio < 0.25:
        print("  [AVISO] El Positional Encoding domina mucho sobre el embedding al inicio.")
        print("          Considera probar scale_embedding: true en input_config.yaml.")

    print("\n=== 4. GEOMETRÍA DEL POSITIONAL ENCODING ===")
    pe_vec = pe_slice[0]  # (L, d_model)
    sim_0_1 = F.cosine_similarity(pe_vec[0:1], pe_vec[1:2]).item()
    sim_0_5 = F.cosine_similarity(pe_vec[0:1], pe_vec[5:6]).item()
    sim_0_31 = F.cosine_similarity(pe_vec[0:1], pe_vec[31:32]).item()
    print(f"  Similitud coseno t=0 vs t=1  (adyacentes) : {sim_0_1:.4f}")
    print(f"  Similitud coseno t=0 vs t=5  (cercanos)   : {sim_0_5:.4f}")
    print(f"  Similitud coseno t=0 vs t=31 (extremos)   : {sim_0_31:.4f}")

    print("\n=== 5. DROPOUT (eval vs train) Y FLUJO DE GRADIENTES ===")
    with torch.no_grad():
        model.eval()
        eval_diff = (model(batch) - model(batch)).abs().max().item()

        model.train()
        out_train_1 = model(batch)
        out_train_2 = model(batch)
        train_diff = (out_train_1 - out_train_2).abs().max().item()
        zero_frac = (out_train_1 == 0).float().mean().item()

    print(f"  Diferencia entre 2 pasadas en eval() (esperado 0.0) : {eval_diff:.6f}")
    print(f"  Diferencia entre 2 pasadas en train() (esperado >0) : {train_diff:.4f}")
    print(f"  Fracción de ceros en train() (esperado ~0.20)       : {zero_frac:.4f}")

    # Flujo de gradientes
    model.zero_grad()
    out_grad = model(batch)
    dummy_loss = out_grad.pow(2).mean()
    dummy_loss.backward()

    w_grad = model.embedding.projection.weight.grad
    b_grad = model.embedding.projection.bias.grad
    print(f"  Gradiente weight -> norma={w_grad.norm().item():.4f} | NaNs={int(torch.isnan(w_grad).sum())}")
    print(f"  Gradiente bias   -> norma={b_grad.norm().item():.4f} | NaNs={int(torch.isnan(b_grad).sum())}")
    print(f"  PE congelado (requires_grad=False)                  : {not model.positional.pe.requires_grad}")


if __name__ == "__main__":
    inspect_input_layer()