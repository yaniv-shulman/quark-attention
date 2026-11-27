"""Positional encoding transforms for graph data."""

import torch
from torch_geometric import transforms as T  # type: ignore[import-untyped]
from torch_geometric.data import Data  # type: ignore[import-untyped]
from torch_geometric.utils import get_laplacian  # type: ignore[import-untyped]


class RobustAddLaplacianEigenvectorPE(T.BaseTransform):
    """
    Add fixed-width Laplacian eigenvector positional encodings.

    This transform mirrors PyG's Laplacian eigenvector positional encoding for small dense graphs, but it avoids
    crashing on graphs with fewer non-trivial eigenvectors than requested. It keeps all eigenvectors whose eigenvalue is
    greater than `eps`, truncates to `k`, fixes each eigenvector's sign deterministically, and pads with zeros so the
    output always has shape `[num_nodes, k]`. It builds a dense Laplacian and uses `torch.linalg.eigh`, so it is
    intended for small graphs such as molecules.
    """

    def __init__(self, k: int, attr_name: str = "laplacian_eigenvector_pe", eps: float = 1e-6) -> None:
        """
        Initialize the transform.

        Args:
            k: Number of positional-encoding columns to write.
            attr_name: Attribute name written onto the returned `Data` object.
            eps: Eigenvalue threshold below which eigenvectors are treated as trivial.

        Raises:
            ValueError: If `k` is negative, `attr_name` is empty, or `eps` is negative.
        """
        super().__init__()
        if k < 0:
            raise ValueError("k must be non-negative.")

        if attr_name == "":
            raise ValueError("attr_name must be non-empty.")

        if eps < 0:
            raise ValueError("eps must be non-negative.")

        self.k: int = k
        self.attr_name: str = attr_name
        self.eps: float = eps

    def forward(self, data: Data) -> Data:
        """
        Add Laplacian eigenvector positional encodings to a graph.

        Args:
            data: PyG graph data. `edge_index` is required, `edge_weight` is optional, and `num_nodes` must be
                inferable.

        Returns:
            The `Data` object with an added positional-encoding tensor at `attr_name`.

        Raises:
            ValueError: If the graph has no inferable node count or produces an asymmetric Laplacian.
        """
        num_nodes_optional: int | None = data.num_nodes

        if num_nodes_optional is None:
            raise ValueError("data.num_nodes must be defined or inferable.")

        num_nodes: int = num_nodes_optional

        if self.k == 0:
            empty_pe: torch.Tensor = torch.empty(
                num_nodes,
                0,
                device=data.edge_index.device,
                dtype=torch.float,
            )
            setattr(data, self.attr_name, empty_pe)
            return data

        edge_index: torch.Tensor
        edge_weight: torch.Tensor

        edge_index, edge_weight = get_laplacian(
            data.edge_index,
            data.edge_weight,
            num_nodes=num_nodes,
            normalization="sym",
            dtype=torch.float,
        )

        lap: torch.Tensor = torch.sparse_coo_tensor(edge_index, edge_weight, (num_nodes, num_nodes)).to_dense()

        if not torch.allclose(lap, lap.transpose(0, 1)):
            raise ValueError("Laplacian must be symmetric; provide an undirected graph or symmetrized edge weights.")

        vals: torch.Tensor
        vecs: torch.Tensor
        vals, vecs = torch.linalg.eigh(lap)  # ascending

        # Keep non-trivial eigenpairs
        keep: torch.Tensor = vals > self.eps
        non_trivial_vecs: torch.Tensor = vecs[:, keep]
        k_eff: int = min(self.k, int(keep.sum().item()))

        pe: torch.Tensor = non_trivial_vecs[:, :k_eff]

        # Sign fix per column, simple consistent normalization scheme.
        if pe.numel() > 0:
            max_idx: torch.Tensor = torch.argmax(pe.abs(), dim=0)

            signs: torch.Tensor = torch.sign(pe[max_idx, torch.arange(pe.size(1), device=pe.device)])

            pe = pe * signs.unsqueeze(0)

        # Pad to k if needed
        if k_eff < self.k:
            pad: torch.Tensor = torch.zeros(num_nodes, self.k - k_eff, dtype=pe.dtype, device=pe.device)

            pe = torch.cat([pe, pad], dim=1)

        setattr(data, self.attr_name, pe)
        return data
