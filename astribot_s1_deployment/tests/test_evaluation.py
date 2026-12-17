from jialong_pi05.evaluation import analyze_schedule, make_schedule
from jialong_pi05.rollout import RolloutResult


def test_schedule_has_shared_seed_and_randomized_group_order_per_block():
    slots = make_schedule(seed=23)

    assert len(slots) == 180
    blocks = {}
    for slot in slots:
        key = (slot.task, slot.scene, slot.repeat)
        blocks.setdefault(key, []).append(slot)
    assert len(blocks) == 60
    assert all({slot.group for slot in block} == {"B", "E", "R"} for block in blocks.values())
    assert all(len({slot.seed for slot in block}) == 1 for block in blocks.values())


def test_analysis_keeps_missing_attempts_in_denominator():
    slots = make_schedule(tasks=("T1",), scenes=1, repeats=1, seed=3)
    result = RolloutResult("B_T1_s01_r1", "T1", 3, "completed", True, 0.1, 1)

    report = analyze_schedule(slots, [result])

    assert report["planned"] == 3
    assert report["missing"]
    assert report["groups"]["B"]["success_rate_including_missing"] == 1.0
    assert report["groups"]["E"]["counts"]["missing"] == 1
