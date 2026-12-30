"""Resuming training from a checkpoint of another Lightning version."""

import copy

import pytest

from hamgnn.models.Model import Model

CHECKPOINT = {
    "epoch": 1,
    "global_step": 16,
    "loops": {
        "fit_loop": {
            "epoch_progress": {"current": {"processed": 2}},
            "epoch_loop.state_dict": {"_batches_that_stepped": 15},
        }
    },
}


def load(version):
    """The counters after loading; Lightning adds *version* if it is not its own."""
    checkpoint = copy.deepcopy(CHECKPOINT)
    if version is not None:
        checkpoint["legacy_pytorch-lightning_version"] = version
    Model.on_load_checkpoint(None, checkpoint)
    loop = checkpoint["loops"]["fit_loop"]
    return (
        loop["epoch_progress"]["current"]["processed"],
        loop["epoch_loop.state_dict"]["_batches_that_stepped"],
    )


@pytest.mark.parametrize("version", [None, "1.6.0", "1.9.5", "2.5.6"])
def test_recorded_progress_is_kept(version):
    assert load(version) == (2, 15)


@pytest.mark.parametrize("version", ["1.5.10", "1.5.10.post0"])
def test_progress_is_restored_for_checkpoints_before_1_6(version):
    assert load(version) == (1, 16)
