import torch

from quark_attention.benchmarks.gnn.common.train import (
    get_cosine_schedule_with_warmup,
    learning_rate_is_zero,
)


def _scheduler_lrs(
    *,
    num_warmup_steps: int,
    num_training_steps: int,
    num_extra_steps: int = 4,
) -> list[float]:
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )
    lrs = [scheduler.get_last_lr()[0]]

    for _ in range(num_training_steps + num_extra_steps):
        optimizer.step()
        scheduler.step()
        lrs.append(scheduler.get_last_lr()[0])

    return lrs


def test_cosine_scheduler_clamps_to_zero_after_total_steps_without_warmup() -> None:
    lrs = _scheduler_lrs(num_warmup_steps=0, num_training_steps=8)

    assert lrs[0] == 1.0
    assert lrs[8] == 0.0
    assert lrs[9:] == [0.0, 0.0, 0.0, 0.0]


def test_cosine_scheduler_clamps_to_zero_after_total_steps_with_warmup() -> None:
    lrs = _scheduler_lrs(num_warmup_steps=2, num_training_steps=8)

    assert lrs[0] == 0.0
    assert lrs[2] == 1.0
    assert lrs[8] == 0.0
    assert lrs[9:] == [0.0, 0.0, 0.0, 0.0]


def test_warmup_only_scheduler_clamps_to_zero_after_total_steps() -> None:
    lrs = _scheduler_lrs(num_warmup_steps=8, num_training_steps=8)

    assert lrs[0] == 0.0
    assert lrs[4] == 0.5
    assert lrs[8] == 0.0
    assert lrs[9:] == [0.0, 0.0, 0.0, 0.0]


def test_learning_rate_exhaustion_ignores_initial_warmup_zero_lr() -> None:
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=2,
        num_training_steps=4,
    )

    assert scheduler.get_last_lr()[0] == 0.0
    assert not learning_rate_is_zero(optimizer=optimizer, scheduler=scheduler)

    for _ in range(4):
        optimizer.step()
        scheduler.step()

    assert scheduler.get_last_lr()[0] == 0.0
    assert learning_rate_is_zero(optimizer=optimizer, scheduler=scheduler)
