"""Test the GraphGPS attention swap, context alignment, and routing gradients."""

from dataclasses import replace
from typing import Mapping, cast

import pytest
import torch
from pytest_mock import MockerFixture
from torch import nn
from torch_geometric.data import Data

from quark_attention.benchmarks.gnn.city_networks_data import synthetic_city_graph
from quark_attention.benchmarks.gnn.common import run_city_networks as training
from quark_attention.benchmarks.gnn.models.city_networks_graphgps import CityGraphGPS
from quark_attention.benchmarks.gnn.run_scripts import run_city_networks_exp as runner
from quark_attention.models.graph_gps.model import GraphGPSLayer
from quark_attention.models.transformer.custom_reformer.isab_attention import ISABAttention
from quark_attention.models.transformer.custom_reformer.model import CustomReformerEncoder
from quark_attention.models.transformer.custom_reformer.performer_attention import PerformerAttention
from quark_attention.models.transformer.custom_reformer.quark_attention import QuarkAttention

METHODS = ("quark", "lsh", "performer", "linear_transformer", "efficient_attention", "isab")


def _model(method: str, nodes: int, *options: str) -> CityGraphGPS:
    """Build a two-layer GraphGPS model for synthetic regression tests.

    Args:
        method: Global attention operator to install.
        nodes: Number of nodes in the synthetic graph.
        *options: Additional CLI arguments for the attention configuration.

    Returns:
        A classifier configured for the synthetic graph's full context.
    """
    config = runner.get_experiment_config(["--config", f"city_networks_{method}", *options])
    encoder = config.reformer_config
    encoder.attn_layers = encoder.attn_layers[:2]
    encoder.hidden_size = 16
    encoder.feed_forward_size = 32
    assert encoder.config_attention is not None
    encoder.config_attention.attn_head_size = 16
    runner.set_context_length(config=config, nodes=nodes)
    return training._build_model(config, in_channels=37)


@pytest.mark.parametrize("method", METHODS)
def test_attention_initialization_is_deterministic_and_independent(method: str) -> None:
    """Rebuild from the same seed without reusing the backbone's random draws."""
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(52)
        model = _model(method, 67)
        torch.default_generator.manual_seed(52)
        repeated = _model(method, 67)
        torch.default_generator.manual_seed(53)
        different_seed = _model(method, 67)

    torch.testing.assert_close(model.state_dict(), repeated.state_dict(), rtol=0, atol=0, equal_nan=True)
    assert not torch.equal(model.input_projection.weight, different_seed.input_projection.weight)

    for layer in model.trunk.layers:
        feed_forward = layer.feed_forward[0].weight.detach()
        rows, width = feed_forward.shape
        for parameter in layer.attention.self_attention.parameters():
            if parameter.ndim == 2 and parameter.shape[0] >= rows and parameter.shape[1] == width:
                assert not torch.equal(parameter[:rows], feed_forward)

    router = model.trunk.routing_encoder_for_layer(0)
    if router is not None:
        projection = next(module for module in router.modules() if isinstance(module, nn.Linear))
        gcn_weights = model.trunk.layers[0].convolution.lin.weight.detach().flatten()
        router_blocks = projection.weight.detach().reshape(-1, gcn_weights.numel())
        correlations = torch.corrcoef(torch.vstack((gcn_weights, router_blocks)))[0, 1:]
        assert correlations.abs().max().item() < 0.99


@pytest.mark.parametrize("method", METHODS)
def test_attention_swap_preserves_shared_parameters_and_processes_every_node(
    method: str, mocker: MockerFixture
) -> None:
    """Check full-graph attention and common backbone initialization across methods.

    Args:
        method: Global attention operator under test.
        mocker: Pytest fixture used to inspect the first attention call.
    """
    graph = synthetic_city_graph(nodes=67)
    reformer_init = mocker.spy(CustomReformerEncoder, "__init__")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        reference_model = _model("quark", nodes=67)
        expected_rng = torch.get_rng_state()
        torch.manual_seed(19)
        model = _model(method, 67)
        assert torch.equal(torch.get_rng_state(), expected_rng)

    assert not any(isinstance(module, nn.MultiheadAttention) for module in model.modules())
    reformer_init.assert_not_called()
    torch.testing.assert_close(model.input_projection.state_dict(), reference_model.input_projection.state_dict())
    torch.testing.assert_close(model.classifier.state_dict(), reference_model.classifier.state_dict())
    for actual, expected in zip(model.trunk.layers, reference_model.trunk.layers, strict=True):
        shared = {key: value for key, value in actual.state_dict().items() if not key.startswith("attention.")}
        reference = {key: value for key, value in expected.state_dict().items() if not key.startswith("attention.")}
        torch.testing.assert_close(shared, reference, rtol=0, atol=0)
        torch.testing.assert_close(
            actual.attention.output.dense.state_dict(), expected.attention.output.dense.state_dict(), rtol=0, atol=0
        )

    data = training.model_input(graph, device=torch.device("cpu"))
    first = model.trunk.layers[0]
    if method == "performer":
        performer = first.attention.self_attention
        assert isinstance(performer, PerformerAttention)
        assert performer.fast_attention.projection_matrix_tensor.shape == (266, 16)

    attention = mocker.spy(first.attention, "forward")
    with torch.no_grad():
        logits, outputs = model.eval()(data)
    assert logits.shape == (67, 10) and torch.isfinite(logits).all()
    assert outputs.hidden_states.shape == (67, 16)
    assert outputs.quark_objective_losses == {}
    assert "y" not in data
    expected_shape = (1, 128 if method == "lsh" else 67, 16)
    assert attention.call_args.args[0].shape == expected_shape
    if method == "lsh":
        mask = attention.call_args.kwargs["attention_mask"]
        assert mask.shape == (1, 128)
        assert mask[0, :67].all() and not mask[0, 67:].any()


@pytest.mark.parametrize("points", (32, 64))
def test_graphgps_uses_requested_isab_inducing_points(points: int) -> None:
    """Check that every ISAB layer uses the requested number of inducing points.

    Args:
        points: Number of inducing points per attention layer.
    """
    model = _model("isab", 67, "--isab-num-inducing-points", str(points))
    for layer in model.trunk.layers:
        isab = layer.attention.self_attention
        assert isinstance(isab, ISABAttention)
        assert isab.inducing_points.shape == (points, 16)


@pytest.mark.parametrize("method", ("quark", "lsh"))
def test_sparse_attention_preserves_node_order(method: str) -> None:
    """Check that the logits follow a node permutation within one attention chunk.

    Args:
        method: Sparse attention operator under test.
    """
    graph = synthetic_city_graph(nodes=19)
    order = torch.randperm(19, generator=torch.Generator().manual_seed(11))
    model = _model(method, nodes=19).eval()
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        original, _ = model(Data(x=graph.features, edge_index=graph.edges))
        torch.manual_seed(9)
        relabeled, _ = model(Data(x=graph.features[order], edge_index=order.argsort()[graph.edges]))
    torch.testing.assert_close(relabeled, original[order], atol=5e-6, rtol=1e-5)


@pytest.mark.parametrize("detach", (False, True))
def test_routing_loss_gradient_reaches_requested_parameters(detach: bool) -> None:
    """Check the routing objective's gradient paths to the encoder and the attention projections.

    Args:
        detach: Whether sampled projection outputs are detached from the auxiliary objective.
    """
    graph = synthetic_city_graph()
    model = _model(
        "quark",
        67,
        "--quark-num-bits",
        "8",
        "--quark-fixed-uniformity-weight",
        "2.0",
        *(("--quark-detach-samples",) if detach else ()),
    )
    first = cast(GraphGPSLayer, model.trunk.layers[0])
    attention = cast(QuarkAttention, first.attention.self_attention)
    projection = tuple(attention.qkv_transform.parameters())
    _, output = model(training.model_input(graph, device=torch.device("cpu")))
    routing_loss = output.quark_objective_losses["loss_attention_bucket_routing"]
    assert torch.isfinite(routing_loss)
    routing_loss.backward()
    assert (
        any(parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0 for parameter in projection)
        != detach
    )
    router = model.trunk.quark_encoder
    assert router is not None
    assert any(
        parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0 for parameter in router.parameters()
    )
    assert model.trunk.quark_uniformity_current_weight.item() == 2.0


def test_graphgps_training_is_independent_of_held_out_labels() -> None:
    """A full-context optimizer step uses training labels and keeps the configured constant learning rate."""
    graph = synthetic_city_graph()
    modified = replace(graph, labels=torch.where(graph.masks[0], graph.labels, (graph.labels + 1) % 10))
    results: list[tuple[training.NodeMetrics, float, float]] = []
    model_states: list[Mapping[str, torch.Tensor]] = []
    with torch.random.fork_rng(devices=[]):
        for candidate in (graph, modified):
            torch.manual_seed(7)
            model = _model("quark", 67, "--quark-fixed-uniformity-weight", "2")
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-5)
            device = torch.device("cpu")
            train, _, _ = training.split_targets(candidate, device=device)
            results.append(
                training.train_step(
                    model=model,
                    data=training.model_input(candidate, device=device),
                    targets=train,
                    optimizer=optimizer,
                    scheduler=None,
                    record_diagnostics=False,
                    offload_saved_tensors=True,
                )
            )
            model_states.append(model.state_dict())
            assert optimizer.param_groups[0]["lr"] == 0.0005
    assert results[0] == results[1]
    torch.testing.assert_close(model_states[0], model_states[1], rtol=0, atol=0, equal_nan=True)


def test_per_layer_routing_controller_updates_only_on_training_steps() -> None:
    """Keep independent routers and apply feedback on the configured training cadence."""
    graph = synthetic_city_graph()
    model = _model(
        "quark", 67, "--quark-per-layer-router", "--quark-auto-uniformity", "--quark-controller-interval-steps", "2"
    )
    routers = model.trunk.quark_layer_encoders
    assert model.trunk.quark_encoder is None
    assert len(routers) == 2 and routers["0"] is not routers["1"]
    data = training.model_input(graph, device=torch.device("cpu"))
    for expected in (0, 0, 2):
        _, output = model.train()(data)
        assert torch.isfinite(output.quark_objective_losses["loss_attention_bucket_routing"])
        assert model.trunk.quark_uniformity_last_update_step.item() == expected
        with torch.no_grad():
            _, evaluation = model.eval()(data)
        assert evaluation.quark_objective_losses == {}
    assert model.trunk.quark_uniformity_controller_step.item() == 3
