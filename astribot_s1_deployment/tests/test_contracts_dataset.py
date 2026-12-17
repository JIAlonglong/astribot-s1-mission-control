import numpy as np
import pytest

from jialong_pi05.contracts import ContractError, EpisodeRef, Manifest
from jialong_pi05.dataset import EpisodeSampler, SyntheticDataset, make_demo_manifest


def test_manifest_filters_to_allowlist_and_round_trips(tmp_path):
    refs = (
        EpisodeRef("demo", "T1", "demo", 64),
        EpisodeRef("heldout", "T1", "demo", 64),
    )
    manifest = Manifest("joint25", 32, refs, ("demo",), "allowlist-test")
    path = manifest.save(tmp_path / "manifest.json")
    loaded = Manifest.load(path)

    assert [item.episode_id for item in loaded.episodes] == ["demo"]
    assert loaded.to_dict() == manifest.to_dict()


def test_manifest_rejects_unknown_episode():
    manifest = Manifest("joint25", 32, (EpisodeRef("known", "T1", "demo", 64),), ("missing",))

    with pytest.raises(ContractError, match="unknown episodes"):
        manifest.validate()


def test_sampler_emits_joint25_horizon_and_mask():
    manifest = make_demo_manifest()
    dataset = SyntheticDataset.create(manifest, seed=9)
    sampler = EpisodeSampler(dataset, seed=9)
    batch = sampler.batch(4, source_quota={"demo": 1.0, "autonomous_success": 0.0})

    assert batch["state"].shape == (4, 25)
    assert batch["actions"].shape == (4, 32, 25)
    assert batch["action_valid_mask"].shape == (4, 32, 25)
    assert np.all(batch["action_valid_mask"])
    assert set(batch["source"]) == {"demo"}
    assert sampler.stats["samples"] == 4
