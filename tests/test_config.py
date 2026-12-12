"""Tests for ExperimentConfig: serialization and the result-identifying naming."""
from optframework.config import ExperimentConfig


def _cfg(**kw):
    base = dict(
        sam="mesa", optimizer="kl-soap", model="cnn", dataset="cifar10", seed=0,
        epochs=5, batch_size=64,
        sam_hparams={"rho": 0.1, "lookback": 1},
        optimizer_hparams={"lr": 0.003, "weight_decay": 0.01},
    )
    base.update(kw)
    return ExperimentConfig(**base)


def test_to_from_dict_roundtrip():
    cfg = _cfg()
    again = ExperimentConfig.from_dict(cfg.to_dict())
    assert again.to_dict() == cfg.to_dict()


def test_flat_dict_has_top_level_keys():
    flat = _cfg().flat_dict()
    for key in ["sam", "optimizer", "model", "dataset", "seed", "epochs", "batch_size"]:
        assert key in flat
    assert flat["sam"] == "mesa"
    assert flat["optimizer"] == "kl-soap"


def test_flat_dict_dotted_hparams():
    flat = _cfg().flat_dict()
    assert flat["optimizer.lr"] == 0.003
    assert flat["optimizer.weight_decay"] == 0.01
    assert flat["sam.rho"] == 0.1
    assert flat["sam.lookback"] == 1


def test_run_name_encodes_all_key_fields():
    name = _cfg().run_name()
    assert "sam=mesa" in name
    assert "opt=kl-soap" in name
    assert "model=cnn" in name
    assert "data=cifar10" in name
    assert "seed=0" in name


def test_run_id_contains_run_name():
    cfg = _cfg()
    assert cfg.run_name() in cfg.run_id()


def test_run_id_deterministic():
    assert _cfg().run_id() == _cfg().run_id()


def test_run_id_changes_with_sam():
    assert _cfg(sam="sam").run_id() != _cfg(sam="mesa").run_id()


def test_run_id_changes_with_hparams():
    a = _cfg(sam_hparams={"rho": 0.1})
    b = _cfg(sam_hparams={"rho": 0.2})
    assert a.run_id() != b.run_id()


def test_run_name_is_filesystem_safe():
    name = _cfg().run_id()
    assert not any(c in name for c in '/\\:*?"<>|')


def test_defaults_are_valid():
    cfg = ExperimentConfig()
    assert cfg.sam in ("erm", "sam", "asam", "looksam", "msam", "saf", "mesa")
    assert isinstance(cfg.optimizer_hparams, dict)
    assert isinstance(cfg.sam_hparams, dict)


def test_lr_convenience_property():
    cfg = _cfg(optimizer_hparams={"lr": 0.007})
    assert cfg.lr == 0.007


def test_val_fraction_and_sharpness_fields():
    cfg = ExperimentConfig()
    assert cfg.val_fraction == 0.1
    assert cfg.log_sharpness is False      # sharpness probes are opt-in
    assert cfg.hessian_sharpness is False
    assert cfg.flat_dict()["val_fraction"] == 0.1  # logged as a first-class setting
