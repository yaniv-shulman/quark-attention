import pytest
import torch
from torch_geometric.data import Data  # type: ignore[import-untyped]

from quark_attention.models.torch_modules.pe import RobustAddLaplacianEigenvectorPE


def test_laplacian_eigenvector_pe_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="k"):
        RobustAddLaplacianEigenvectorPE(k=-1)

    with pytest.raises(ValueError, match="attr_name"):
        RobustAddLaplacianEigenvectorPE(k=1, attr_name="")

    with pytest.raises(ValueError, match="eps"):
        RobustAddLaplacianEigenvectorPE(k=1, eps=-1e-6)


def test_laplacian_eigenvector_pe_zero_width_writes_empty_encoding() -> None:
    data = Data(
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        num_nodes=2,
    )

    transformed = RobustAddLaplacianEigenvectorPE(k=0)(data)

    assert transformed is not data
    assert transformed.laplacian_eigenvector_pe.shape == (2, 0)
    assert transformed.laplacian_eigenvector_pe.dtype == torch.float
    assert transformed.laplacian_eigenvector_pe.device == transformed.edge_index.device
    assert not hasattr(data, "laplacian_eigenvector_pe")


def test_laplacian_eigenvector_pe_uses_custom_attribute_name() -> None:
    data = Data(
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        num_nodes=2,
    )

    transformed = RobustAddLaplacianEigenvectorPE(k=1, attr_name="lap_pe")(data)

    assert transformed.lap_pe.shape == (2, 1)
    assert not hasattr(transformed, "laplacian_eigenvector_pe")
    assert not hasattr(data, "lap_pe")


def test_laplacian_eigenvector_pe_one_node_graph_is_zero_padded() -> None:
    data = Data(edge_index=torch.empty(2, 0, dtype=torch.long), num_nodes=1)

    transformed = RobustAddLaplacianEigenvectorPE(k=3)(data)

    assert transformed.laplacian_eigenvector_pe.shape == (1, 3)
    assert torch.equal(transformed.laplacian_eigenvector_pe[:, :1].abs(), torch.ones(1, 1))
    assert torch.equal(transformed.laplacian_eigenvector_pe[:, 1:], torch.zeros(1, 2))


def test_laplacian_eigenvector_pe_edgeless_graph_is_finite_and_padded() -> None:
    data = Data(edge_index=torch.empty(2, 0, dtype=torch.long), num_nodes=4)

    transformed = RobustAddLaplacianEigenvectorPE(k=6)(data)

    assert transformed.laplacian_eigenvector_pe.shape == (4, 6)
    assert torch.isfinite(transformed.laplacian_eigenvector_pe).all()
    assert torch.count_nonzero(transformed.laplacian_eigenvector_pe[:, :4]) == 4
    assert torch.equal(transformed.laplacian_eigenvector_pe[:, 4:], torch.zeros(4, 2))


def test_laplacian_eigenvector_pe_pads_when_no_eigenvalues_pass_threshold() -> None:
    data = Data(
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        num_nodes=2,
    )

    transformed = RobustAddLaplacianEigenvectorPE(k=2, eps=2.0)(data)

    assert transformed.laplacian_eigenvector_pe.shape == (2, 2)
    assert torch.equal(transformed.laplacian_eigenvector_pe, torch.zeros(2, 2))


def test_laplacian_eigenvector_pe_path_graph_is_finite_and_padded() -> None:
    data = Data(
        edge_index=torch.tensor(
            [
                [0, 1, 1, 2, 2, 3],
                [1, 0, 2, 1, 3, 2],
            ],
            dtype=torch.long,
        ),
        num_nodes=4,
    )

    transformed = RobustAddLaplacianEigenvectorPE(k=5)(data)

    pe = transformed.laplacian_eigenvector_pe
    assert pe.shape == (4, 5)
    assert torch.isfinite(pe).all()
    assert torch.count_nonzero(pe[:, :3]) > 0
    assert torch.equal(pe[:, 3:], torch.zeros(4, 2))


def test_laplacian_eigenvector_pe_weighted_graph_is_finite() -> None:
    data = Data(
        edge_index=torch.tensor(
            [
                [0, 1, 1, 2],
                [1, 0, 2, 1],
            ],
            dtype=torch.long,
        ),
        edge_weight=torch.tensor([0.5, 0.5, 2.0, 2.0]),
        num_nodes=3,
    )

    transformed = RobustAddLaplacianEigenvectorPE(k=2)(data)

    assert transformed.laplacian_eigenvector_pe.shape == (3, 2)
    assert torch.isfinite(transformed.laplacian_eigenvector_pe).all()


def test_laplacian_eigenvector_pe_rejects_asymmetric_laplacian() -> None:
    data = Data(
        edge_index=torch.tensor(
            [
                [0, 1],
                [1, 0],
            ],
            dtype=torch.long,
        ),
        edge_weight=torch.tensor([1.0, 2.0]),
        num_nodes=2,
    )

    with pytest.raises(ValueError, match="symmetric"):
        RobustAddLaplacianEigenvectorPE(k=1)(data)


def test_laplacian_eigenvector_pe_sign_convention_is_deterministic() -> None:
    data = Data(
        edge_index=torch.tensor(
            [
                [0, 1, 1, 2, 2, 3],
                [1, 0, 2, 1, 3, 2],
            ],
            dtype=torch.long,
        ),
        num_nodes=4,
    )

    transformed = RobustAddLaplacianEigenvectorPE(k=3)(data)

    pe = transformed.laplacian_eigenvector_pe
    max_idx = torch.argmax(pe.abs(), dim=0)
    max_values = pe[max_idx, torch.arange(pe.size(1), device=pe.device)]
    assert torch.all(max_values >= 0)


def test_laplacian_eigenvector_pe_raises_when_node_count_is_not_inferable() -> None:
    data = Data()

    with pytest.warns(UserWarning, match="num_nodes"):
        with pytest.raises(ValueError, match="num_nodes"):
            RobustAddLaplacianEigenvectorPE(k=1)(data)
