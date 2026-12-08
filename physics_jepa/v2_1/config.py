"""Resolve the V2.1 defaults, variant overlay and command-line overrides."""

from pathlib import Path

from omegaconf import OmegaConf

from .data import FRAMES, TRAJECTORY_FRAMES, validate_replica_jitter, validate_start_sampling


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "v2_1"
KINDS = ("full", "view-only", "view-traj", "no-control", "identity-readers", "none", "vicreg", "sigreg")
MINING_DEFAULTS = dict(every=250, k=3, min_start=20, metric="cosine", mutual=False, fallback="top1",
                       start=500, ramp=500, control=False)


def positive_int(value):
    return type(value) is int and value > 0


def validate_relation_weights(weights, replicas, *, key="weights"):
    count = 4 if replicas else 3
    if (not isinstance(weights, list) or len(weights) != count
            or not all(type(weight) in (int, float) and 0 <= weight < float("inf") for weight in weights)
            or not any(weights)):
        raise ValueError(f"criterion.{key} must have {count} nonnegative finite numbers with a positive sum")


def validate_replica_mining(mining):
    prefix = "sampling.replica_mining"
    if not isinstance(mining, dict):
        raise ValueError(f"{prefix} must be a mapping")
    for key in ("every", "k", "ramp"):
        if not positive_int(mining[key]):
            raise ValueError(f"{prefix}.{key} must be a positive integer")
    if type(mining["start"]) is not int or mining["start"] < 0:
        raise ValueError(f"{prefix}.start must be a nonnegative integer")
    latest = TRAJECTORY_FRAMES - 2 * FRAMES
    if type(mining["min_start"]) is not int or not 0 <= mining["min_start"] <= latest:
        raise ValueError(f"{prefix}.min_start must be an integer between 0 and {latest}")
    if mining["metric"] not in ("cosine", "euclidean"):
        raise ValueError(f"{prefix}.metric must be cosine or euclidean")
    if mining["fallback"] not in ("top1", "own"):
        raise ValueError(f"{prefix}.fallback must be top1 or own")
    for key in ("mutual", "control"):
        if type(mining[key]) is not bool:
            raise ValueError(f"{prefix}.{key} must be a boolean")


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
    for key in ("weights", "weights_end"):
        if any(key in (source.get("criterion") or {}) for source in (overlay, cli)):
            base.criterion[key] = None
    sampling_defaults = {
        key: value for key, value in {"min_traj_gap": 0, "min_start": 0, "replica_jitter": 0,
                                      "replica_partners": None, "replica_mining": MINING_DEFAULTS}.items()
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
    file_mode = "replica_partners" in sampling
    online = "replica_mining" in sampling
    replicas = file_mode or online
    if file_mode and (not isinstance(sampling["replica_partners"], str) or not sampling["replica_partners"].strip()):
        raise ValueError("sampling.replica_partners must be a non-empty JSON path")
    if online:
        validate_replica_mining(sampling["replica_mining"])
        if file_mode:
            raise ValueError("sampling.replica_mining and sampling.replica_partners are mutually exclusive")
    jitter = sampling.get("replica_jitter", 0)
    validate_replica_jitter(jitter)
    if (not replicas and jitter) or (variant == "full-d4-replica" and not file_mode):
        raise ValueError("Set sampling.replica_partners to enable the replica variant or jitter")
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
    if replicas and not relational:
        raise ValueError("Replica sampling applies only to relational criteria")
    if "weights" in criterion:
        if not relational:
            raise ValueError("criterion.weights applies only to relational criteria")
        validate_relation_weights(criterion["weights"], replicas)
    if "weights_end" in criterion:
        if not online or "weights" not in criterion:
            raise ValueError("criterion.weights_end requires sampling.replica_mining and criterion.weights")
        validate_relation_weights(criterion["weights_end"], True, key="weights_end")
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
