"""Tests del entrenamiento."""
from minigpt.config import DataConfig, TrainConfig
from minigpt.train import get_lr, train


def test_lr_schedule():
    cfg = TrainConfig(steps=1000, warmup_steps=100, lr=1e-3, min_lr=1e-4)
    assert get_lr(0, cfg) < get_lr(50, cfg) < get_lr(99, cfg)     # sube al calentar
    assert abs(get_lr(100, cfg) - 1e-3) < 1e-9                     # máximo al terminar
    assert get_lr(500, cfg) < get_lr(200, cfg)                     # luego baja
    assert abs(get_lr(1000, cfg) - 1e-4) < 1e-9                    # y acaba en min_lr


def test_short_training_learns(tmp_path):
    data_cfg = DataConfig(n_train_objects=100, n_test_objects=50)
    train_cfg = TrainConfig(steps=200, warmup_steps=20, eval_every=100, n_eval=200,
                            out_path=str(tmp_path / "m.pt"))
    model, history = train(data_cfg, train_cfg=train_cfg, verbose=False)
    assert history[-1]["test_loss"] < history[0]["test_loss"] - 1.0
    assert (tmp_path / "m.pt").exists()