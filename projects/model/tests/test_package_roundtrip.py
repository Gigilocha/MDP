import torch

from model_core.builder import build_model
from model_core.loader import load_model_package, load_model
from model_core.packager import save_model_package


def test_load_model_from_config_obj(tiny_config):
    m = load_model(tiny_config)
    assert m is not None


def test_load_model_from_dict(tmp_path):
    import model_core.loader as loader_mod
    # load_model с dict
    from .conftest import BASE_CONFIG
    m = load_model(BASE_CONFIG)
    assert m is not None


def test_load_model_from_yaml(tmp_path):
    import yaml
    from .conftest import BASE_CONFIG
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(BASE_CONFIG), encoding="utf-8")
    m = load_model(p)
    assert m is not None


def test_package_roundtrip(tmp_path, tiny_config, tiny_input):
    model = build_model(tiny_config).eval()
    with torch.no_grad():
        ref = model(tiny_input)

    path = save_model_package(model, tiny_config, tmp_path / "model.pt")
    loaded, tokenizer = load_model_package(path)

    assert tokenizer is None
    with torch.no_grad():
        assert torch.allclose(ref, loaded(tiny_input), atol=1e-6)
