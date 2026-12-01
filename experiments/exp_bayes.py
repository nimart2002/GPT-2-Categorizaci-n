"""Paso 13: ¿cuánto se acerca el GPT al observador bayesiano exacto?

Para cada token objetivo de un conjunto de ejemplos con objetos de PRUEBA comparamos:
  - la pérdida del GPT:       -log p_GPT(valor real)
  - la pérdida del bayesiano: -log p_Bayes(valor real)   <- la mejor posible
  - la divergencia KL(Bayes || GPT): cuánto se separan sus predicciones (0 = idénticas)
"""
import math
import random
from collections import defaultdict

import torch
import torch.nn.functional as F

from minigpt.bayes import target_probs
from minigpt.config import DataConfig
from minigpt.dataset import get_batch, split_objects
from minigpt.gpt import GPT
from minigpt.records import build_record_tokenizer
from minigpt.world import World


def bernoulli_kl(p, q):
    """KL entre dos monedas con P(1) = p y P(1) = q."""
    eps = 1e-9
    p, q = min(max(p, eps), 1 - eps), min(max(q, eps), 1 - eps)
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def compare(model, world, tok, objects, data_cfg, n=2000, seed=777):
    x, _ = get_batch(world, objects, tok, data_cfg, n, random.Random(seed))
    with torch.no_grad():
        probs = F.softmax(model(x)[0], dim=-1)               # (n, T, V)
    one, zero = tok.stoi["1"], tok.stoi["0"]

    stats = defaultdict(lambda: defaultdict(float))
    for i in range(n):
        tokens = tok.decode(x[i].tolist())
        for t, field, p_bayes in target_probs(tokens, world):
            value = int(tokens[t])
            p_vec = probs[i, t - 1]                          # predicción hecha en t-1
            p_gpt_value = p_vec[one if value == 1 else zero].item()
            p_gpt = (p_vec[one] / (p_vec[one] + p_vec[zero])).item()
            p_bayes_value = p_bayes if value == 1 else 1 - p_bayes
            for key in (field, "TOTAL"):
                s = stats[key]
                s["n"] += 1
                s["gpt"] += -math.log(p_gpt_value)
                s["bayes"] += -math.log(p_bayes_value)
                s["kl"] += bernoulli_kl(p_bayes, p_gpt)
    return stats


if __name__ == "__main__":
    data_cfg = DataConfig()
    world = World(seed=data_cfg.world_seed)
    tok = build_record_tokenizer(world.cfg)
    train_objs, test_objs = split_objects(world, data_cfg)

    model = GPT.load("checkpoints/fase1.pt")
    model.eval()

    stats = compare(model, world, tok, test_objs, data_cfg)
    print("Objetos de PRUEBA (nunca vistos en el entrenamiento)\n")
    print(f"{'campo':>6} | {'GPT':>6} | {'Bayes':>6} | {'exceso':>6} | {'KL':>7}")
    print("-" * 44)
    for field in ["F1", "F2", "F3", "F4", "F5", "F6", "Y1", "Y2", "TOTAL"]:
        s = stats[field]
        g, b, kl = s["gpt"] / s["n"], s["bayes"] / s["n"], s["kl"] / s["n"]
        print(f"{field:>6} | {g:6.3f} | {b:6.3f} | {g - b:+6.3f} | {kl:7.4f}")