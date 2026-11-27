from typing import Any

import pytest
import torch

from quark_attention.models.torch_modules import layers as torch_layers
from quark_attention.models.torch_modules.layers import ChunkFeedForward
from quark_attention.utils import tensorboard_logger


def test_chunk_feed_forward_applies_linear_layer_norm_and_no_dropout() -> None:
    layer = ChunkFeedForward(
        chunk_size_feed_forward=None,
        input_dim=3,
        output_dim=2,
        bias=False,
        dropout=0.0,
        layer_norm_eps=1e-5,
        chunk_dim=1,
    )
    layer.eval()
    with torch.no_grad():
        layer.linear.weight.copy_(torch.tensor([[1.0, 0.0, -1.0], [0.5, 0.5, 0.5]]))

    hidden_states = torch.tensor([[[1.0, 2.0, 3.0], [3.0, 5.0, 7.0]]])

    actual = layer(hidden_states)
    assert layer.layer_norm is not None
    expected = layer.linear(layer.layer_norm(hidden_states))

    assert actual.shape == (1, 2, 2)
    assert torch.allclose(actual, expected)


def test_chunk_feed_forward_chunked_path_matches_direct_output() -> None:
    torch.manual_seed(3)
    layer = ChunkFeedForward(
        chunk_size_feed_forward=2,
        input_dim=4,
        output_dim=3,
        bias=True,
        dropout=0.0,
        layer_norm_eps=None,
        chunk_dim=1,
    )
    layer.eval()
    hidden_states = torch.randn(2, 6, 4)

    chunked = layer(hidden_states)
    direct = layer.forward_chunk(hidden_states)

    assert torch.allclose(chunked, direct, atol=1e-6)


def test_chunk_feed_forward_skips_chunking_when_sequence_is_short(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer = ChunkFeedForward(
        chunk_size_feed_forward=8,
        input_dim=4,
        output_dim=3,
        bias=True,
        dropout=0.0,
        layer_norm_eps=None,
        chunk_dim=1,
    )
    hidden_states = torch.randn(2, 4, 4)

    def fail_if_chunking_is_used(*args: Any, **kwargs: Any) -> torch.Tensor:
        del args, kwargs
        raise AssertionError("chunking should be skipped for short inputs")

    monkeypatch.setattr(
        torch_layers.torch,
        "split",
        fail_if_chunking_is_used,
    )

    assert torch.allclose(layer(hidden_states), layer.forward_chunk(hidden_states))


def test_chunk_feed_forward_non_divisible_chunked_path_matches_direct_output() -> None:
    torch.manual_seed(13)
    layer = ChunkFeedForward(
        chunk_size_feed_forward=4,
        input_dim=5,
        output_dim=3,
        bias=True,
        dropout=0.0,
        layer_norm_eps=None,
        chunk_dim=1,
    )
    layer.eval()
    hidden_states = torch.randn(2, 10, 5)

    chunked = layer(hidden_states)
    direct = layer.forward_chunk(hidden_states)

    assert torch.allclose(chunked, direct, atol=1e-6)


@pytest.mark.parametrize(
    ("input_dim", "output_dim", "dropout", "layer_norm_eps"),
    (
        (0, 2, 0.0, None),
        (2, 0, 0.0, None),
        (2, 2, -0.1, None),
        (2, 2, 1.1, None),
        (2, 2, 0.0, 0.0),
    ),
)
def test_chunk_feed_forward_rejects_invalid_configuration(
    input_dim: int,
    output_dim: int,
    dropout: float,
    layer_norm_eps: float | None,
) -> None:
    with pytest.raises(ValueError):
        ChunkFeedForward(
            chunk_size_feed_forward=None,
            input_dim=input_dim,
            output_dim=output_dim,
            bias=True,
            dropout=dropout,
            layer_norm_eps=layer_norm_eps,
            chunk_dim=1,
        )


def test_tensorboard_summary_writer_clears_detached_tensor_logs_after_write(
    tmp_path: Any,
) -> None:
    tensorboard_logger.create_summary_writer(tmp_path)
    tensorboard_logger.tensorboard_logs.clear()
    tensorboard_logger.tensorboard_logs["global_step"] = 0
    tensorboard_logger.record_summary(
        "train/test_tensor",
        torch.tensor(1.0, requires_grad=True),
    )

    assert isinstance(
        tensorboard_logger.tensorboard_logs["train/test_tensor"],
        torch.Tensor,
    )
    assert not tensorboard_logger.tensorboard_logs["train/test_tensor"].requires_grad

    try:
        tensorboard_logger.write_summaries(global_step=0)
    finally:
        tensorboard_logger.close_and_destroy_summary_writer()

    assert tensorboard_logger.tensorboard_logs == {"global_step": 0}
