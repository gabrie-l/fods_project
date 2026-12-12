import torch
from torch import nn
import torch.nn.functional as F


# ------------------------------------------------------------
# 1. Aggregate edge factors back to their sender/receiver cells
# ------------------------------------------------------------
def mean_aggregate(z, cell_indices, n_cells):
    """
    z:            (E, K) edge-level program activations
    cell_indices: (E,) cell index for each edge
    n_cells:      number of cells

    Returns:
        (N, K) mean program activity for each cell.
        Cells without relevant edges receive zeros.
    """

    n_programs = z.shape[1]

    sums = z.new_zeros((n_cells, n_programs))
    sums.index_add_(0, cell_indices, z)

    counts = z.new_zeros((n_cells, 1))
    counts.index_add_(
        0,
        cell_indices,
        z.new_ones((cell_indices.numel(), 1)),
    )

    return sums / counts.clamp_min(1.0)


# ------------------------------------------------------------
# 2. Numerically stable ZINB negative log-likelihood
# ------------------------------------------------------------
def zinb_nll(x, mu, theta, zi_logits):
    """
    x:         (N, G) observed raw counts
    mu:        (N, G) NB-component mean
    theta:     (G,)   gene-specific inverse dispersion
    zi_logits: (N, G) zero-inflation logits

    Returns:
        Mean negative log-likelihood across cells and genes.

    Parameterization:
        pi = sigmoid(zi_logits)

        X ~ pi * delta_zero
             + (1 - pi) * NB(mu, theta)
    """
    # Compute the likelihood in float32, which is more stable
    # for lgamma and logarithm operations than low precision.
    x = x.to(device=mu.device, dtype=torch.float32)
    mu = mu.float()
    theta = theta.to(device=mu.device, dtype=torch.float32)
    zi_logits = zi_logits.to(device=mu.device, dtype=torch.float32)

    if torch.any(x < 0):
        raise ValueError("Observed counts cannot be negative")

    mu = mu.clamp_min(1e-8)
    theta = theta.clamp_min(1e-8).unsqueeze(0)  # (1, G)

    log_mu = torch.log(mu)
    log_theta = torch.log(theta)

    # log(theta + mu), computed without directly adding potentially
    # large values.
    log_theta_mu = torch.logaddexp(log_theta, log_mu)

    # Negative-binomial log probability:
    #
    # Var(X) = mu + mu^2 / theta
    #
    log_nb = (
        torch.lgamma(x + theta)
        - torch.lgamma(theta)
        - torch.lgamma(x + 1.0)
        + theta * (log_theta - log_theta_mu)
        + x * (log_mu - log_theta_mu)
    )

    # Stable log probabilities for the zero-inflation mixture.
    log_pi = F.logsigmoid(zi_logits)
    log_one_minus_pi = F.logsigmoid(-zi_logits)

    # An observed zero can come from either mixture component.
    log_prob_zero = torch.logaddexp(
        log_pi,
        log_one_minus_pi + log_nb,
    )

    # A nonzero observation must come from the NB component.
    log_prob_nonzero = log_one_minus_pi + log_nb

    log_prob = torch.where(
        x == 0,
        log_prob_zero,
        log_prob_nonzero,
    )

    return -log_prob.mean()


# ------------------------------------------------------------
# 3. Spatial edge meta-interaction model
# ------------------------------------------------------------


def get_activation(activation: str) -> nn.Module:
    """Helper to instantiate a fresh activation module per encoder."""
    if activation == "relu":
        return nn.ReLU()
    elif activation == "tanh":
        return nn.Tanh()
    elif activation == "leakyrelu":
        return nn.LeakyReLU()
    else:
        raise ValueError(f"Unknown activation function: {activation}")


class CellEncoder(nn.Module):
    def __init__(self, n_genes: int, hidden_dim: int, activation: str, out_dim: int):
        super().__init__()
        self.act = get_activation(activation)

        self.fc1 = nn.Linear(n_genes, 2 * hidden_dim)
        self.fc2 = nn.Linear(2 * hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(x))
        h = self.fc2(h)
        return h


class CellDecoder(nn.Module):
    def __init__(self, n_genes: int, in_dim: int, hidden_dim: int, activation: str):
        super().__init__()
        self.act = get_activation(activation)

        self.fc1 = nn.Linear(in_dim, 2 * hidden_dim)
        self.fc2 = nn.Linear(2 * hidden_dim, n_genes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(x))
        h = self.fc2(h)
        return h


class EdgeEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        n_programs: int,
        activation: str,
        norm: str = "none",
    ):
        super().__init__()
        in_dim = 2 * hidden_dim
        self.act = get_activation(activation)

        self.fc1 = nn.Linear(in_dim, in_dim)
        # Optional normalisation of the hidden edge representation, applied before
        # the activation that feeds the final program layer.
        #   layer: per edge, across features
        #   batch: per feature, across the edges of the mini-batch
        if norm == "layer":
            self.norm = nn.LayerNorm(in_dim)
        elif norm == "batch":
            self.norm = nn.BatchNorm1d(in_dim)
        elif norm == "none":
            self.norm = nn.Identity()
        else:
            raise ValueError(f"Unknown edge norm: {norm!r}")
        self.fc2 = nn.Linear(in_dim, n_programs)

    def forward(self, edge_h: torch.Tensor) -> torch.Tensor:
        h = self.fc1(edge_h)
        # BatchNorm1d raises on a single-row batch in train mode; skip it there.
        if not (isinstance(self.norm, nn.BatchNorm1d) and self.training and h.shape[0] < 2):
            h = self.norm(h)
        h = self.act(h)
        # Softplus instead of ReLU: programs stay non-negative but always
        # receive gradient, so they cannot permanently die (collapse fix #1).
        h = F.softplus(self.fc2(h))
        return h


class SpatialEdgeModel(nn.Module):
    def __init__(
        self,
        n_genes: int,
        n_lr_pairs: int,
        activation: str,
        input_type: str,
        decoder_input: str,
        n_programs: int = 32,
        n_intrinsic: int = 64,
        hidden_dim: int = 128,
        edge_norm: str = "none",
    ):
        super().__init__()

        self.n_genes = n_genes
        self.n_lr_pairs = n_lr_pairs
        self.n_programs = n_programs
        self.input_type = input_type
        self.decoder_input = decoder_input
        self.activation = get_activation(activation)

        if self.decoder_input == "with_intrinsic":
            decoder_in_dim = n_intrinsic + 2 * n_programs
        elif self.decoder_input == "edges_only":
            decoder_in_dim = 2 * n_programs
        else:
            raise ValueError(f"Decoder input type {self.decoder_input} not recognized")

        self.sender_encoder = CellEncoder(
            n_genes=n_genes,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            activation=activation,
        )
        self.receiver_encoder = CellEncoder(
            n_genes=n_genes,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            activation=activation,
        )
        self.edge_encoder = EdgeEncoder(
            hidden_dim=hidden_dim,
            n_programs=n_programs,
            activation=activation,
            norm=edge_norm,
        )
        self.intrinsic_encoder = CellEncoder(
            n_genes=n_genes,
            hidden_dim=hidden_dim,
            activation=activation,
            out_dim=n_intrinsic,
        )
        self.cell_decoder = CellDecoder(
            n_genes=n_genes,
            in_dim=decoder_in_dim,  # using cell_intrinsic embedding
            # in_dim=2 * n_programs,  # using only edge programs
            hidden_dim=hidden_dim,
            activation=activation,
        )

        # Loadings using ReLU for exact sparsity (matches SpiderNet)
        # self.w_out = nn.Parameter(torch.randn(n_programs, n_genes))
        # self.w_in = nn.Parameter(torch.randn(n_programs, n_genes))
        # self.w_intrinsic = nn.Parameter(torch.randn(hidden_dim, n_genes))
        # LR loadings are passed through softplus (collapse fix #2). Initialise
        # near softplus(-2) ~= 0.13 so no loading starts in a dead region.
        self.l = nn.Parameter(torch.randn(n_programs, n_lr_pairs) * 0.1 - 2.0)

        # ZINB dispersion & gene-level dropout
        # self.gene_bias = nn.Parameter(torch.zeros(n_genes))
        self.phi = nn.Parameter(torch.zeros(n_genes))
        self.pi = nn.Parameter(torch.zeros(n_genes))

    def forward(self, x, raw_counts, edge_index):
        outputs = {}
        n_cells = x.shape[0]
        sender, receiver = edge_index[0], edge_index[1]

        library_size = raw_counts.float().sum(dim=1, keepdim=True)

        if self.input_type == "log_counts":
            cell_input = x
        elif self.input_type == "raw_counts":
            cell_input = raw_counts.float()
        else:
            raise ValueError(f"Input type {self.input_type} not recognized")

        h_send = self.sender_encoder(cell_input)
        h_recv = self.receiver_encoder(cell_input)

        edge_h = torch.cat([h_send[sender], h_recv[receiver]], dim=1)
        z = self.edge_encoder(edge_h)

        z_out = mean_aggregate(z, sender, n_cells)
        z_in = mean_aggregate(z, receiver, n_cells)

        if self.decoder_input == "with_intrinsic":
            z_intrinsic = self.intrinsic_encoder(cell_input)
            cell_h = torch.cat([z_intrinsic, z_out, z_in], dim=1)
            outputs["z_intrinsic"] = z_intrinsic
        elif self.decoder_input == "edges_only":
            cell_h = torch.cat([z_out, z_in], dim=1)
        else:
            raise ValueError(f"Decoder input type {self.decoder_input} not recognized")

        gene_logits = self.cell_decoder(cell_h)
        gene_scale = F.softmax(gene_logits, dim=1)
        mu = library_size * gene_scale
        theta = torch.exp(self.phi)
        zi_logits = self.pi.unsqueeze(0).expand(n_cells, -1)

        lr_pred = z @ F.softplus(self.l)

        outputs.update(
            {
                "z": z,
                "z_out": z_out,
                "z_in": z_in,
                "gene_logits": gene_logits,
                "mu": mu,
                "theta": theta,
                "zi_logits": zi_logits,
                "lr_pred": lr_pred,
            }
        )
        return outputs
