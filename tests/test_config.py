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


# -- run ids stay stable; completed runs are recognised by experiment identity ---------------------
from optframework.config import experiment_identity, same_experiment  # noqa: E402


def test_run_id_is_unchanged_by_the_opt_in_fields():
    """Golden values computed by the code that wrote the committed records: the fields added
    since (deterministic, fp32_lm_loss) leave a run id unchanged while unused."""
    assert ExperimentConfig(out_dir="./results").run_id() == \
        "sam=erm__opt=adamw__model=cnn__data=cifar10__seed=0__0942e381"
    cfg = ExperimentConfig(sam="mesa", model="gpt2-large", dataset="wikitext103",
                           max_train_blocks=14650, out_dir="./results_llm_h100/headline")
    assert cfg.run_id() == "sam=mesa__opt=adamw__model=gpt2-large__data=wikitext103__seed=0__637a1e61"
    assert ExperimentConfig(deterministic=True).run_id() != ExperimentConfig().run_id()
    assert ExperimentConfig(fp32_lm_loss=True).run_id() != ExperimentConfig().run_id()


def test_identity_ignores_where_and_how_a_run_executes():
    a = _cfg(out_dir="./results/headline", data_root="./data", download=False, num_workers=2,
             device="cuda")
    b = _cfg(out_dir="results/headline/", data_root="/scratch/data", download=True, num_workers=8,
             device="cuda:3")
    assert a.run_id() != b.run_id()
    assert a.identity() == b.identity()
    assert same_experiment(a.to_dict(), b.to_dict())


def test_identity_keeps_what_a_run_computes():
    base = _cfg()
    for change in (dict(seed=1), dict(epochs=6), dict(device="cpu"), dict(augment=False),
                   dict(max_train_blocks=10), dict(sam_hparams={"rho": 0.2, "lookback": 1}),
                   dict(log_sharpness=True), dict(fp32_lm_loss=True)):
        assert not same_experiment(base.to_dict(), _cfg(**change).to_dict()), change


def test_identity_tolerates_float_noise_but_not_other_values():
    a = _cfg(optimizer_hparams={"lr": 0.95, "weight_decay": 1e-4, "betas": [0.9, 0.95]})
    noisy = _cfg(optimizer_hparams={"lr": 0.9500000000000001, "weight_decay": 1.0000000000001e-4,
                                    "betas": [0.9, 0.9500000000000001]})
    other = _cfg(optimizer_hparams={"lr": 0.951, "weight_decay": 1e-4, "betas": [0.9, 0.95]})
    assert same_experiment(a.to_dict(), noisy.to_dict())
    assert not same_experiment(a.to_dict(), other.to_dict())
    # Integers compare exactly, whatever their type: 3 and 3.0 agree, 1000000000 and 1000000001 don't.
    assert same_experiment(_cfg(sam_hparams={"lookback": 3}).to_dict(),
                           _cfg(sam_hparams={"lookback": 3.0}).to_dict())
    assert not same_experiment(_cfg(seed=1_000_000_000).to_dict(),
                               _cfg(seed=1_000_000_001).to_dict())


def test_identity_fills_fields_a_record_predates():
    """A record written before the language-model fields existed describes a run that used the
    defaults, so it is the same experiment as today's default config."""
    rec = _cfg().to_dict()
    for k in ("block_size", "max_train_blocks", "max_eval_blocks", "pretrained", "use_compile",
              "deterministic", "fp32_lm_loss"):
        rec.pop(k)
    assert experiment_identity(rec) == _cfg().identity()


def test_flat_dict_records_the_protocol_settings():
    flat = _cfg(max_train_blocks=14650, log_sharpness=True).flat_dict()
    assert flat["max_train_blocks"] == 14650 and flat["block_size"] == 1024
    assert flat["log_sharpness"] is True and flat["fp32_lm_loss"] is False
