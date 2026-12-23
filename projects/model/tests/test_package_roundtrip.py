import json
import torch

from model_core.builder import build_model
from model_core.loader import load_model_package, load_model
from model_core.packager import save_model_package


def test_load_model_from_config_obj(tiny_config):
    m = load_model(tiny_config)
    assert m is not None


def test_load_model_from_dict(tmp_path):
    import projects.model.src.loader as loader_mod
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

    save_model_package(model, tiny_config, tmp_path)

    cfg_json = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert cfg_json["model"]["architecture"] == "dense_type_1"
    assert (tmp_path / "model.pt").is_file()

    # без токенизатора load_model_package упадёт на transformers,
    # поэтому проверим только сборку + загрузку весов вручную
    loaded_cfg = tiny_config.model_validate(cfg_json) if hasattr(tiny_config, "model_validate") else None
    from projects.model.src.model_config import ModelConfig
    loaded_cfg = ModelConfig.model_validate(cfg_json)
    loaded = build_model(loaded_cfg).eval()
    state = torch.load(tmp_path / "model.pt", map_location="cpu")
    loaded.load_state_dict(state)
    with torch.no_grad():
        out = loaded(tiny_input)
    assert torch.allclose(ref, out, atol=1e-6)