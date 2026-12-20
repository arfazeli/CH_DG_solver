from phasefield_dg.models.ch import CHModel
from phasefield_dg.models.chns_agg import ModelAGG
from phasefield_dg.models.chns_h import ModelH

__all__ = ["CHModel", "ModelAGG", "ModelH", "get_model"]


def get_model(cfg):
    model = cfg.physics.model
    if model == "CH":
        return CHModel(cfg)
    if model == "H":
        return ModelH(cfg)
    if model == "AGG":
        return ModelAGG(cfg)
    raise ValueError(f"unknown model {model!r}")
