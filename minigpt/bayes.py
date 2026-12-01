"""El observador bayesiano exacto: las MEJORES predicciones posibles en este mundo.

Conoce las ecuaciones del mundo (el GPT no) y razona así:
  1. Hipótesis: las 8 combinaciones posibles de variables ocultas (u, v, z).
  2. Para cada una, calcula lo verosímil que es lo observado (categoría y propiedades).
  3. Normaliza -> probabilidad a posteriori de cada hipótesis.
  4. Predice el siguiente valor promediando lo que diría cada hipótesis.

Truco que lo hace fácil: dado (u, v, z), cada propiedad es independiente de las demás.
Por ejemplo, x4 vale u⊕z con probabilidad 1-η4 y lo contrario con probabilidad η4.
"""
from itertools import product

from minigpt.config import WorldConfig
from minigpt.records import FEATURES, UNK


def rule(j, u, v, z):
    """Valor "de libro" de la propiedad j (0..4) para las variables ocultas (u, v, z)."""
    return [u, v, z, u ^ z, v ^ z][j]


def p_feature(j, value, u, v, z, cfg: WorldConfig):
    """P(x_j = value | u, v, z)."""
    if j == 5:                                    # F6: independiente de todo
        return cfg.p_x6 if value == 1 else 1 - cfg.p_x6
    eta = cfg.eta[j]
    return 1 - eta if value == rule(j, u, v, z) else eta


def posterior(cfg: WorldConfig, uv=None, features=None):
    """P(u, v, z | categoría, propiedades observadas).

    uv: (u, v) si se conoce la categoría, o None.
    features: diccionario {j: valor} con las propiedades observadas.
    """
    features = features or {}
    weights = {}
    for u, v, z in product([0, 1], repeat=3):
        if uv is not None and (u, v) != uv:
            continue
        w = 0.25 * (cfg.p_z if z == 1 else 1 - cfg.p_z)          # a priori
        for j, value in features.items():
            w *= p_feature(j, value, u, v, z, cfg)                # verosimilitud
        weights[(u, v, z)] = w
    total = sum(weights.values())
    return {h: w / total for h, w in weights.items()}


def predict_feature(j, cfg, uv=None, features=None):
    """P(x_j = 1 | lo observado)."""
    post = posterior(cfg, uv, features)
    return sum(p * p_feature(j, 1, u, v, z, cfg) for (u, v, z), p in post.items())


def predict_y1(action, cfg, uv=None, features=None):
    """P(y1 = 1 | lo observado, acción)."""
    eps = cfg.epsilon[0]
    post = posterior(cfg, uv, features)
    return sum(p * (1 - eps if (u ^ z ^ action) == 1 else eps)
               for (u, v, z), p in post.items())


def predict_y2(action, y1, cfg, uv=None, features=None):
    """P(y2 = 1 | lo observado, acción, y1).

    Ojo: y1 también es una pista sobre (u, z), así que entra en el posterior.
    """
    eps1, eps2 = cfg.epsilon
    post = posterior(cfg, uv, features)
    weights = {}
    for (u, v, z), p in post.items():
        p_y1 = 1 - eps1 if (u ^ z ^ action) == y1 else eps1
        weights[(u, v, z)] = p * p_y1
    total = sum(weights.values())
    return sum((w / total) * (1 - eps2 if (v ^ y1) == 1 else eps2)
               for (u, v, z), w in weights.items())


def target_probs(tokens, world):
    """Para un registro (lista de tokens, empezando por <bos>), devuelve una lista de
    (posición, campo, P(valor = 1)) para cada token objetivo, con la misma regla
    que target_mask: solo se usa lo que hay ANTES de cada posición."""
    cfg = world.cfg
    cat = tokens[tokens.index("CAT") + 1]
    uv = None if cat == UNK else world.uv_of[cat]
    features, action, y1 = {}, None, None
    out = []
    for t in range(1, len(tokens)):
        field, value = tokens[t - 1], tokens[t]
        if field in FEATURES:
            j = FEATURES.index(field)
            if value != UNK:
                out.append((t, field, predict_feature(j, cfg, uv, dict(features))))
                features[j] = int(value)
        elif field == "ACT":
            action = int(value)
        elif field == "Y1":
            out.append((t, field, predict_y1(action, cfg, uv, features)))
            y1 = int(value)
        elif field == "Y2":
            out.append((t, field, predict_y2(action, y1, cfg, uv, features)))
    return out


if __name__ == "__main__":
    cfg = WorldConfig()
    print("Ejemplo del documento: categoría con u = 0, se ha visto F3 = 1.")
    p = predict_feature(3, cfg, uv=(0, 1), features={2: 1})
    print(f"  P(F4 = 1) = {p:.3f}    (esperado 0.82: con u = 0, F4 tiende a copiar F3)")

    print("\nSin categoría y sin propiedades, P(F1 = 1) =",
          f"{predict_feature(0, cfg):.3f}   (esperado 0.5)")

    print("\nCategoría (u, v) = (1, 0), acción 0, F3 = 0 y F4 = 1 (sugieren z = 0):")
    print(f"  P(Y1 = 1) = {predict_y1(0, cfg, uv=(1, 0), features={2: 0, 3: 1}):.3f}"
          "   (u⊕z⊕a = 1, salvo despistes)")