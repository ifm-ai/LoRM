from lorm.train.main import resolve_config
import works.attnres_feedback  # noqa: F401
from works.attnres_feedback.make_config import GPUS, SEQUENCES, SIZES, make_config, runs


def test_every_run_resolves():
    table = runs()
    assert len(table) == 149
    for row in table.values():
        config = resolve_config(make_config(row))
        assert config["train"]["batch_size"] * config["train"]["gradient_accumulation"] * GPUS[row["size"]] == SEQUENCES
        assert config["model"]["dim"] == SIZES[row["size"]][0] and config["model"]["n_layers"] == SIZES[row["size"]][1]
        instance = config["model"].get("instance") or {}
        assert (instance.get("name") == "attnres") == ("attnres" in row["arm"])
        assert (instance.get("name") == "ihc") == ("ihc" in row["arm"])
        assert (instance.get("name") == "temporal_residual") == (row["arm"] == "temporal-residual")
        assert instance.get("scaled_logits", True) == (not row["arm"].endswith("-unscaled"))
