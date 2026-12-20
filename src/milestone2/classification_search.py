"""Plan the ViT-B/16 random search: search space, seeded sampler and the fixed plan.

Random search draws each trial's settings at random from ranges chosen in advance.
All 20 trials are drawn before any training. The plan is saved with a SHA-256 hash,
and the same hash is written in PLAN_SHA256 below, so a later change is detected.

This module needs only NumPy. It never opens an image, a label or a split file.
"""

from dataclasses import asdict, dataclass
import math
from pathlib import Path

from .experiment_protocol import AMP
from .files import read_json, write_json
from .training_config import PREPROCESSING_SHA256, TrainingConfig, fingerprint


SEARCH_CONFIG = "configs/milestone2/classification_search_v1.json"
SEARCH_PLAN = "configs/milestone2/classification_search_plan_v1.json"
SEARCH_SELECTION = "configs/milestone2/classification_search_selection_v1.json"
PLAN_SHA256 = "4cf4c203c416262ea0329595f6e81fa54d0c503322d1ff466a634c23bd9fdca7"
SELECTION_SHA256 = "254a90d4d2c25d5253753d6dbff2c13dbb478d538aa8888ff8f8f54df4dca2e5"

# The six tuned hyper-parameters, in the order the sampler draws them.
TUNED = ("learning_rate", "weight_decay", "effective_batch_size", "dropout", "unfrozen_blocks", "label_smoothing")


@dataclass(frozen=True)
class SearchTrial:
    """One row of the plan: a trial index and its six sampled settings."""

    index: int
    learning_rate: float
    weight_decay: float
    effective_batch_size: int
    dropout: float
    unfrozen_blocks: int
    label_smoothing: float

    @property
    def id(self):
        return f"search-{self.index:02d}"

    @property
    def architecture(self):
        return "vit_b_16"

    def settings(self):
        return {name: getattr(self, name) for name in TUNED}


def _base_config_matches(config):
    """The fixed protocol must repeat the settings of the six initial trials exactly."""
    base = TrainingConfig()
    fixed = config["fixed_protocol"]
    names = ("loss", "optimizer", "scheduler", "minimum_learning_rate", "max_epochs", "early_stopping_patience",
             "physical_batch_size", "precision", "allow_fp32_fallback")
    return (all(fixed[name] == getattr(base, name) for name in names) and fixed["training_seed"] == base.seed
            and fixed["head_seed"] == 42 and fixed["preprocessing_sha256"] == PREPROCESSING_SHA256
            and config["amp_grad_scaler"] == AMP)


def load_search_config(source):
    """Read the pre-registered configuration and check the rules the course and the team set."""
    config = read_json(Path(source) / SEARCH_CONFIG)
    if config["schema"] != 1 or config["model"] != "vit-b16" or config["architecture"] != "vit_b_16":
        raise ValueError("The search is defined for ViT-B/16 only")
    if not 1 <= config["trial_count"] <= config["course_trial_limit"] == 30:
        raise ValueError("The course allows at most 30 random search trials")
    if tuple(config["search_space"]) != TUNED:
        raise ValueError("The search space must contain exactly the six tuned hyper-parameters in order")
    if config["selection_split"] != "val":
        raise PermissionError("Trials are selected on VAL only")
    if not _base_config_matches(config):
        raise ValueError("The fixed protocol differs from the six initial trials")
    return config


def _round_significant(value, digits=3):
    """Keep 3 significant digits, so settings are readable and identical on every computer."""
    return float(f"{value:.{digits - 1}e}")


def _draw(generator, space):
    """Draw one value from one search range."""
    if space["kind"] == "log_uniform":
        exponent = generator.uniform(math.log(space["low"]), math.log(space["high"]))
        return _round_significant(math.exp(exponent))
    if space["kind"] == "choice":
        return space["values"][int(generator.integers(len(space["values"])))]
    raise ValueError(f"Unknown search range: {space['kind']}")


def sample_trials(config, seed=None):
    """Draw all trials up front. An exact duplicate is thrown away and drawn again."""
    import numpy as np

    generator = np.random.default_rng(config["sampler_seed"] if seed is None else seed)
    trials, seen = [], set()
    while len(trials) < config["trial_count"]:
        values = tuple(_draw(generator, config["search_space"][name]) for name in TUNED)
        if values not in seen:
            seen.add(values)
            trials.append(SearchTrial(len(trials) + 1, *values))
    return tuple(trials)


def in_range(config, trial):
    """True when every setting of the trial lies inside its declared range."""
    for name, value in trial.settings().items():
        space = config["search_space"][name]
        allowed = (space["low"] <= value <= space["high"] if space["kind"] == "log_uniform"
                   else value in space["values"])
        if not allowed:
            return False
    return True


def make_plan(config, seed=None):
    """Return the complete plan. Its hash covers the configuration and every trial value."""
    body = {"schema": 1, "sampler": "numpy.random.default_rng",
            "sampler_seed": config["sampler_seed"] if seed is None else seed,
            "config_sha256": fingerprint(config),
            "trials": [asdict(trial) for trial in sample_trials(config, seed)]}
    return {**body, "plan_sha256": fingerprint(body)}


def check_plan(plan, config, expected_sha256):
    """Recompute the plan hash and reject any change to the plan or the configuration."""
    body = {key: value for key, value in plan.items() if key != "plan_sha256"}
    if plan.get("plan_sha256") != expected_sha256 or fingerprint(body) != expected_sha256:
        raise ValueError("The search plan differs from the pre-registered plan")
    if body["config_sha256"] != fingerprint(config):
        raise ValueError("The search configuration changed after the plan was registered")
    trials = tuple(SearchTrial(**row) for row in body["trials"])
    if ([trial.index for trial in trials] != list(range(1, config["trial_count"] + 1))
            or len({tuple(trial.settings().values()) for trial in trials}) != len(trials)
            or not all(in_range(config, trial) for trial in trials)):
        raise ValueError("The search plan has missing, repeated or out-of-range trials")
    return trials


def load_plan(source):
    """Return (configuration, trials) after verifying the pre-registered plan file."""
    config = load_search_config(source)
    return config, check_plan(read_json(Path(source) / SEARCH_PLAN), config, PLAN_SHA256)


def check_selection(selection, expected_sha256):
    """Verify the registered selection rule: trial 0 plus the 20 searched trials, judged on VAL only."""
    if fingerprint(selection) != expected_sha256:
        raise ValueError("The selection configuration differs from the registered one")
    if selection["plan_sha256"] != PLAN_SHA256 or selection["selection_split"] != "val":
        raise ValueError("The selection configuration does not belong to this plan and the VAL split")
    if (selection["initial_trial"]["trial_index"] != 0 or tuple(selection["initial_trial"]["settings"]) != TUNED
            or not selection["searched_trials"] + 1 == selection["total_candidates"] <= selection["course_trial_limit"]):
        raise ValueError("The candidates must be trial 0 and the searched trials, within the course limit")
    return selection


def load_selection(source):
    """Read the registered selection configuration, which adds the initial trial as a candidate."""
    return check_selection(read_json(Path(source) / SEARCH_SELECTION), SELECTION_SHA256)


def write_plan(source):
    """Create the plan file once. An existing plan is never replaced."""
    plan = make_plan(load_search_config(source))
    write_json(Path(source) / SEARCH_PLAN, plan)
    return plan


def training_config(trial):
    """The shared training settings with this trial's three optimizer-related values."""
    return TrainingConfig(learning_rate=trial.learning_rate, weight_decay=trial.weight_decay,
                          effective_batch_size=trial.effective_batch_size)


def ranking_key(row):
    """Sort key of the selection rule: VAL accuracy, then VAL macro-F1, then lower trial index.

    Trial 0 is the initial trial. It has the lowest index, so it wins an exact tie. This is the
    conservative choice: the original setting is replaced only by a strictly better trial.
    """
    return -row["val_accuracy"], -row["val_macro_f1"], row["trial_index"]


def choose_best(rows):
    """Return the best completed candidate, or None when no candidate is completed."""
    completed = [row for row in rows if row["status"] == "completed"]
    return min(completed, key=ranking_key) if completed else None
