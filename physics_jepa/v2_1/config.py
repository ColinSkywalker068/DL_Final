"""Resolve the V2.1 defaults, variant overlay and command-line overrides."""

from pathlib import Path

from omegaconf import OmegaConf

from .data import validate_start_sampling


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "v2_1"
KINDS = ("full", "view-only", "view-traj", "no-control", "identity-readers", "none", "vicreg", "sigreg")


def positive_int(value):
    return type(value) is int and value > 0


def read_config(variant, overrides=()):
    if variant not in {path.stem for path in CONFIG_DIR.glob("*.yaml")}:
        raise ValueError(f"Unknown V2.1 variant: {variant}")
    base = OmegaConf.load(CONFIG_DIR / "default.yaml")
    overlay = OmegaConf.load(CONFIG_DIR / f"{variant}.yaml")
    cli = OmegaConf.from_dotlist(list(overrides))
    if "augmentation" in overlay.keys() or "augmentation" in cli.keys():
        base["augmentation"] = {"group": "shift"}
    if "observation" in overlay.keys() or "observation" in cli.keys():
        base["observation"] = {"path": None, "weight": 0.25, "future": 0.5}
    # Opt-in V2.2 hybrid: SIGReg on (a, y) added on top of the relational criterion.
    if any("hybrid_sigreg" in (source.get("criterion") or {}) for source in (overlay, cli)):
        base.criterion["hybrid_sigreg"] = 0.0
    if any("weights" in (source.get("criterion") or {}) for source in (overlay, cli)):
        base.criterion["weights"] = None
    sampling_defaults = {
        key: 0 for key in ("min_traj_gap", "min_start")
        if any(OmegaConf.is_dict(sampling) and key in sampling
               for sampling in (overlay.get("sampling"), cli.get("sampling")))
    }
    if sampling_defaults:
        base["sampling"] = sampling_defaults
    OmegaConf.set_struct(base, True)
    cfg = OmegaConf.to_container(
        OmegaConf.merge(base, overlay, cli), resolve=True,
    )
    augmentation = cfg.get("augmentation", {})
    if not isinstance(augmentation, dict) or augmentation.get("group", "shift") not in ("shift", "d4"):
        raise ValueError("augmentation.group must be shift or d4")
    if "observation" in cfg:
        observation = cfg["observation"]
        if not isinstance(observation, dict):
            raise ValueError("observation must be a mapping")
        path = observation["path"]
        if not isinstance(path, str) or not path.strip():
            raise ValueError("observation.path must be a nonempty path")
        for key in ("weight", "future"):
            value = observation[key]
            if type(value) not in (int, float) or not 0 <= value < float("inf"):
                raise ValueError(f"observation.{key} must be a nonnegative finite number")
    sampling = cfg.get("sampling", {})
    if not isinstance(sampling, dict):
        raise ValueError("sampling must be a mapping")
    validate_start_sampling(sampling.get("min_traj_gap", 0), sampling.get("min_start", 0))
    train = cfg["train"]
    criterion = cfg["criterion"]
    if criterion["kind"] not in KINDS or not 0 <= criterion["lam"] < float("inf"):
        raise ValueError("Invalid criterion kind or lambda")
    hybrid = criterion.get("hybrid_sigreg", 0.0)
    if not isinstance(hybrid, (int, float)) or not 0 <= hybrid < float("inf"):
        raise ValueError("criterion.hybrid_sigreg must be a nonnegative finite number")
    relational = criterion["kind"] not in ("none", "vicreg", "sigreg")
    if hybrid and not relational:
        raise ValueError("criterion.hybrid_sigreg applies only to relational criteria")
    if "weights" in criterion:
        if not relational:
            raise ValueError("criterion.weights applies only to relational criteria")
        weights = criterion["weights"]
        if (not isinstance(weights, list) or len(weights) != 3
                or not all(type(weight) in (int, float) and 0 <= weight < float("inf") for weight in weights)
                or not any(weights)):
            raise ValueError("criterion.weights must have three nonnegative finite numbers with a positive sum")
    for key in ("updates", "batch_size", "checkpoint_every", "validation_every", "eval_batch"):
        if not positive_int(train[key]):
            raise ValueError(f"train.{key} must be a positive integer")
    if type(train["panel"]) is not bool:
        raise ValueError("train.panel must be a boolean")
    if train["microbatch"] != "auto" and not positive_int(train["microbatch"]):
        raise ValueError("train.microbatch must be a positive integer or auto")
    if train["batch_size"] < 2 or not 0 < train["max_train_gpu_hours"] < float("inf"):
        raise ValueError("Need at least two trajectories and a positive, finite training budget")
    if train["attention"] not in ("math", "efficient"):
        raise ValueError("train.attention must be math or efficient")
    if not positive_int(cfg["model"]["latent_dim"]) or cfg["model"]["latent_dim"] > 1024:
        raise ValueError("model.latent_dim must be between 1 and 1024")
    if type(cfg["seed"]) is not int or cfg["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    train["warmup"] = round(500 * train["updates"] / 3036)
    return cfg
