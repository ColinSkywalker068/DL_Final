"""Resolve the V2.1 defaults, variant overlay and command-line overrides."""

from math import cos, pi
from pathlib import Path

from omegaconf import OmegaConf

from physics_jepa.v1.anchors import CATEGORIES, NAMES
from physics_jepa.v1.model import validate_amplitude_view

from .d4 import validate_d4_schedule
from .data import (
    FRAMES, TRAJECTORY_FRAMES, validate_copies, validate_early_sampling, validate_replica_jitter,
    validate_start_sampling,
)
from .replicas import resolve_lda_dims, soft_temperature


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "v2_1"
KINDS = ("full", "view-only", "view-traj", "no-control", "identity-readers", "none", "vicreg", "sigreg")
MINING_DEFAULTS = dict(every=250, k=3, min_start=20, metric="cosine", mutual=False, fallback="top1",
                       start=500, ramp=500, control=False, descriptor="mean")


def positive_int(value):
    return type(value) is int and value > 0


def validate_schedule(schedule, prefix, *, allow_zero=False):
    if not isinstance(schedule, dict) or schedule.keys() != {"start", "end", "hold", "ramp", "shape"}:
        raise ValueError(f"{prefix} must specify start, end, hold, ramp and shape")
    for key in ("start", "end"):
        value = schedule[key]
        if (type(value) not in (int, float) or not 0 <= value < float("inf")
                or (value == 0 and not allow_zero)):
            bound = "nonnegative" if allow_zero else "positive"
            raise ValueError(f"{prefix}.{key} must be a {bound} finite number")
    if not (schedule["start"] or schedule["end"]):
        raise ValueError(f"{prefix}.start and {prefix}.end cannot both be zero")
    for key in ("hold", "ramp"):
        value = schedule[key]
        if type(value) is not int or value < 0:
            raise ValueError(f"{prefix}.{key} must be a nonnegative integer")
    if schedule["shape"] not in ("cosine", "linear"):
        raise ValueError(f"{prefix}.shape must be cosine or linear")


def scheduled_value(schedule, update):
    start, end = schedule["start"], schedule["end"]
    hold, ramp = schedule["hold"], schedule["ramp"]
    if update >= hold + ramp:
        return end
    if update <= hold:
        return start
    progress = (update - hold) / ramp
    if schedule["shape"] == "cosine":
        progress = (1 - cos(pi * progress)) / 2
    return (1 - progress) * start + progress * end


def configure_lam_schedule(criterion, *, explicit_lam, relational):
    if not relational:
        raise ValueError("criterion.lam_schedule applies only to relational criteria")
    schedule = criterion["lam_schedule"]
    validate_schedule(schedule, "criterion.lam_schedule")
    if explicit_lam:
        lam = criterion["lam"]
        if type(lam) not in (int, float) or lam != schedule["end"]:
            raise ValueError("criterion.lam must equal criterion.lam_schedule.end")
    else:
        criterion["lam"] = schedule["end"]


def observation_indices(selection):
    if not isinstance(selection, list) or not selection or not all(isinstance(name, str) for name in selection):
        raise ValueError("observation.select must be a nonempty list of strings")
    if len(set(selection)) != len(selection):
        raise ValueError("observation.select must not repeat entries")
    names = set()
    for name in selection:
        if name in CATEGORIES:
            names.update(NAMES[CATEGORIES[name]])
        elif name in NAMES:
            names.add(name)
        else:
            raise ValueError(f"Unknown observation.select entry: {name}")
    return [index for index, name in enumerate(NAMES) if name in names]


def validate_auto_observation(auto):
    if not isinstance(auto, dict) or auto.keys() != {"top", "every", "until"}:
        raise ValueError("observation.auto must specify top, every and until")
    if not positive_int(auto["top"]) or auto["top"] > len(NAMES):
        raise ValueError(f"observation.auto.top must be an integer between 1 and {len(NAMES)}")
    for key in ("every", "until"):
        if not positive_int(auto[key]):
            raise ValueError(f"observation.auto.{key} must be a positive integer")


def validate_adaptive_observation(adaptive):
    if not isinstance(adaptive, dict) or adaptive.keys() != {"overlap", "ramp"}:
        raise ValueError("observation.adaptive must specify overlap and ramp")
    overlap = adaptive["overlap"]
    if type(overlap) not in (int, float) or not 0 <= overlap <= 1:
        raise ValueError("observation.adaptive.overlap must be between 0 and 1")
    if not positive_int(adaptive["ramp"]):
        raise ValueError("observation.adaptive.ramp must be a positive integer")


def factor_orth_weight(factor, *, relational):
    if not relational:
        raise ValueError("criterion.factor_orth applies only to relational criteria")
    if not isinstance(factor, dict) or factor.keys() != {"weight"}:
        raise ValueError("criterion.factor_orth must specify weight")
    weight = factor["weight"]
    if type(weight) not in (int, float) or not 0 <= weight < float("inf"):
        raise ValueError("criterion.factor_orth.weight must be a nonnegative finite number")
    return weight


def validate_relation_weights(weights, replicas, *, key="weights"):
    count = 4 if replicas else 3
    if (not isinstance(weights, list) or len(weights) != count
            or not all(type(weight) in (int, float) and 0 <= weight < float("inf") for weight in weights)
            or not any(weights)):
        raise ValueError(f"criterion.{key} must have {count} nonnegative finite numbers with a positive sum")


def validate_replica_mining(mining, latent_dim):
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
    if "soft" in mining:
        soft_temperature(mining["soft"], f"{prefix}.soft")
        if mining["k"] < 2:
            raise ValueError(f"{prefix}.soft requires k >= 2")
    if "lda_dims" in mining and mining["lda_dims"] is None:
        raise ValueError(f"{prefix}.lda_dims must be a positive integer")
    try:
        lda_dims = resolve_lda_dims(mining["descriptor"], mining.get("lda_dims"), latent_dim)
    except ValueError as exc:
        raise ValueError(f"{prefix}.{exc}") from exc
    if lda_dims is not None:
        mining["lda_dims"] = lda_dims
    else:
        # Keep the default configuration compatible with existing mean-mining checkpoints.
        del mining["descriptor"]


def read_config(variant, overrides=()):
    if variant not in {path.stem for path in CONFIG_DIR.glob("*.yaml")}:
        raise ValueError(f"Unknown V2.1 variant: {variant}")
    base = OmegaConf.load(CONFIG_DIR / "default.yaml")
    overlay = OmegaConf.load(CONFIG_DIR / f"{variant}.yaml")
    cli = OmegaConf.from_dotlist(list(overrides))
    if "augmentation" in overlay.keys() or "augmentation" in cli.keys():
        optional = {key: None for key in ("d4_start", "d4_prob")
                    if any(OmegaConf.is_dict(source.get("augmentation")) and key in source.augmentation
                           for source in (overlay, cli))}
        base["augmentation"] = {"group": "shift", **optional}
    if any("amplitude_view" in (source.get("model") or {}) for source in (overlay, cli)):
        base.model["amplitude_view"] = None
    observation_sources = (overlay.get("observation"), cli.get("observation"))
    if "observation" in overlay.keys() or "observation" in cli.keys():
        optional = {key: None for key in ("schedule", "select", "auto", "adaptive")
                    if any(OmegaConf.is_dict(source) and key in source for source in observation_sources)}
        base["observation"] = {"path": None, "weight": 0.25, "future": 0.5, **optional}
    # Opt-in V2.2 hybrid: SIGReg on (a, y) added on top of the relational criterion.
    if any("hybrid_sigreg" in (source.get("criterion") or {}) for source in (overlay, cli)):
        base.criterion["hybrid_sigreg"] = 0.0
    for key in ("weights", "weights_end", "lam_schedule", "factor_orth"):
        if any(key in (source.get("criterion") or {}) for source in (overlay, cli)):
            base.criterion[key] = None
    sampling_defaults = {
        key: value for key, value in {"copies": 1, "min_traj_gap": 0, "min_start": 0, "replica_jitter": 0,
                                      "replica_partners": None, "replica_mining": MINING_DEFAULTS, "early": None}.items()
        if any(OmegaConf.is_dict(sampling) and key in sampling
               for sampling in (overlay.get("sampling"), cli.get("sampling")))
    }
    if sampling_defaults:
        if "replica_mining" in sampling_defaults:
            sources = [OmegaConf.select(source, "sampling.replica_mining") for source in (overlay, cli)]
            optional = {key: None for key in ("lda_dims", "soft")
                        if any(OmegaConf.is_dict(source) and key in source for source in sources)}
            sampling_defaults["replica_mining"] = {**MINING_DEFAULTS, **optional}
        base["sampling"] = sampling_defaults
    OmegaConf.set_struct(base, True)
    cfg = OmegaConf.to_container(
        OmegaConf.merge(base, overlay, cli), resolve=True,
    )
    augmentation = cfg.get("augmentation", {})
    if not isinstance(augmentation, dict) or augmentation.get("group", "shift") not in ("shift", "d4"):
        raise ValueError("augmentation.group must be shift or d4")
    if {"d4_start", "d4_prob"} & augmentation.keys():
        if augmentation.get("group") != "d4":
            raise ValueError("augmentation.d4_start and augmentation.d4_prob require augmentation.group=d4")
        validate_d4_schedule(augmentation.get("d4_start", 0), augmentation.get("d4_prob", 1))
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
        if "schedule" in observation:
            schedule = observation["schedule"]
            validate_schedule(schedule, "observation.schedule", allow_zero=True)
            explicit_weight = any(OmegaConf.is_dict(source) and "weight" in source for source in observation_sources)
            if explicit_weight and observation["weight"] != schedule["start"]:
                raise ValueError("observation.weight must equal observation.schedule.start")
            observation["weight"] = schedule["start"]
        if "auto" in observation:
            validate_auto_observation(observation["auto"])
            if observation.get("select") is not None:
                raise ValueError("observation.auto and observation.select are mutually exclusive")
            observation.pop("select", None)
        elif "select" in observation:
            observation_indices(observation["select"])
        if "adaptive" in observation:
            validate_adaptive_observation(observation["adaptive"])
            if "schedule" not in observation:
                raise ValueError("observation.adaptive requires observation.schedule")
    sampling = cfg.get("sampling", {})
    if not isinstance(sampling, dict):
        raise ValueError("sampling must be a mapping")
    if "copies" in sampling:
        validate_copies(sampling["copies"])
        if sampling["copies"] == 1:
            # Explicit 1 resolves to the legacy config, including in checkpoints.
            del sampling["copies"]
            if not sampling:
                del cfg["sampling"]
    min_traj_gap, min_start = sampling.get("min_traj_gap", 0), sampling.get("min_start", 0)
    validate_start_sampling(min_traj_gap, min_start)
    if "early" in sampling:
        validate_early_sampling(sampling["early"], min_traj_gap, min_start)
    if "amplitude_view" in cfg["model"]:
        validate_amplitude_view(cfg["model"]["amplitude_view"])
    latent_dim = cfg["model"]["latent_dim"]
    if not positive_int(latent_dim) or latent_dim > 1024:
        raise ValueError("model.latent_dim must be between 1 and 1024")
    file_mode = "replica_partners" in sampling
    online = "replica_mining" in sampling
    replicas = file_mode or online
    if "adaptive" in cfg.get("observation", {}) and not online:
        raise ValueError("observation.adaptive requires sampling.replica_mining")
    if file_mode and (not isinstance(sampling["replica_partners"], str) or not sampling["replica_partners"].strip()):
        raise ValueError("sampling.replica_partners must be a non-empty JSON path")
    if online:
        validate_replica_mining(sampling["replica_mining"], latent_dim)
        if file_mode:
            raise ValueError("sampling.replica_mining and sampling.replica_partners are mutually exclusive")
    jitter = sampling.get("replica_jitter", 0)
    validate_replica_jitter(jitter)
    if (not replicas and jitter) or (variant == "full-d4-replica" and not file_mode):
        raise ValueError("Set sampling.replica_partners to enable the replica variant or jitter")
    train = cfg["train"]
    criterion = cfg["criterion"]
    relational = criterion["kind"] not in ("none", "vicreg", "sigreg")
    if "lam_schedule" in criterion:
        # The default variant has no separate overlay for an explicit lambda.
        sources = (cli,) if variant == "default" else (overlay, cli)
        explicit_lam = any("lam" in (source.get("criterion") or {}) for source in sources)
        configure_lam_schedule(criterion, explicit_lam=explicit_lam, relational=relational)
    if criterion["kind"] not in KINDS or not 0 <= criterion["lam"] < float("inf"):
        raise ValueError("Invalid criterion kind or lambda")
    hybrid = criterion.get("hybrid_sigreg", 0.0)
    if not isinstance(hybrid, (int, float)) or not 0 <= hybrid < float("inf"):
        raise ValueError("criterion.hybrid_sigreg must be a nonnegative finite number")
    if hybrid and not relational:
        raise ValueError("criterion.hybrid_sigreg applies only to relational criteria")
    if "factor_orth" in criterion:
        factor_orth_weight(criterion["factor_orth"], relational=relational)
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
    if type(cfg["seed"]) is not int or cfg["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    train["warmup"] = round(500 * train["updates"] / 3036)
    return cfg
