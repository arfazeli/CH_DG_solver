from phasefield_dg.models.ch import CHModel

__all__ = ["CHModel", "get_model"]


def get_model(cfg):
    model = cfg.physics.model
    if model == "CH":
        return CHModel(cfg)
    if model in ("H", "AGG"):
        raise NotImplementedError(f"model {model!r} is not ported to the package yet")
    raise ValueError(f"unknown model {model!r}")
