"""Entrenamiento de la fase 1: aprender el esquema de las categorías.

"""
import math
import os
import random

import torch

from minigpt.config import DataConfig, GPTConfig, TrainConfig
from minigpt.dataset import IGNORE, get_batch, split_objects
from minigpt.gpt import GPT
from minigpt.records import build_record_tokenizer
from minigpt.world import World


def get_lr(step, cfg: TrainConfig):
    """Calentamiento lineal y después decaimiento en coseno hasta min_lr."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))      # va de 1 a 0
    return cfg.min_lr + (cfg.lr - cfg.min_lr) * cosine


@torch.no_grad()
def evaluate(model, x, y):
    """Pérdida y acierto sobre las posiciones objetivo de un conjunto fijo (x, y)."""
    was_training = model.training
    model.eval()
    logits, loss = model(x, y)
    keep = y != IGNORE
    acc = (logits.argmax(dim=-1)[keep] == y[keep]).float().mean().item()
    model.train(was_training)
    return loss.item(), acc


def train(data_cfg=None, model_cfg=None, train_cfg=None, verbose=True):
    data_cfg = data_cfg or DataConfig()
    train_cfg = train_cfg or TrainConfig()
    torch.manual_seed(train_cfg.seed)
    rng = random.Random(train_cfg.seed)

    # Mundo, tokenizador y separación por objeto
    world = World(seed=data_cfg.world_seed)
    tok = build_record_tokenizer(world.cfg)
    train_objs, test_objs = split_objects(world, data_cfg)

    # Conjuntos de evaluación FIJOS (siempre los mismos ejemplos, para poder comparar)
    eval_rng = random.Random(12345)
    x_tr, y_tr = get_batch(world, train_objs, tok, data_cfg, train_cfg.n_eval, eval_rng)
    x_te, y_te = get_batch(world, test_objs, tok, data_cfg, train_cfg.n_eval, eval_rng)

    # Modelo
    model_cfg = model_cfg or GPTConfig(vocab_size=tok.vocab_size)
    assert model_cfg.vocab_size == tok.vocab_size, "el modelo y el tokenizador no coinciden"
    model = GPT(model_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr,
                                  weight_decay=train_cfg.weight_decay)
    if verbose:
        print(f"Modelo: {model.num_params():,} parámetros")

    history = []
    best = float("inf")
    os.makedirs(os.path.dirname(train_cfg.out_path) or ".", exist_ok=True)

    for step in range(train_cfg.steps + 1):
        # 1. Evaluar de vez en cuando
        if step % train_cfg.eval_every == 0 or step == train_cfg.steps:
            tr_loss, tr_acc = evaluate(model, x_tr, y_tr)
            te_loss, te_acc = evaluate(model, x_te, y_te)
            history.append(dict(step=step, train_loss=tr_loss, test_loss=te_loss,
                                train_acc=tr_acc, test_acc=te_acc))
            mark = ""
            if te_loss < best:
                best = te_loss
                model.save(train_cfg.out_path)
                mark = "  * guardado"
            if verbose:
                print(f"paso {step:5d} | lr {get_lr(step, train_cfg):.1e} | "
                      f"entrenamiento {tr_loss:.3f} ({tr_acc:.1%}) | "
                      f"prueba {te_loss:.3f} ({te_acc:.1%}){mark}")
        if step == train_cfg.steps:
            break

        # 2. Un paso de entrenamiento
        for group in optimizer.param_groups:
            group["lr"] = get_lr(step, train_cfg)
        x, y = get_batch(world, train_objs, tok, data_cfg, train_cfg.batch_size, rng)
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        optimizer.step()

    return model, history


if __name__ == "__main__":
    train()