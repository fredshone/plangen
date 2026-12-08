"""Label embeddings (pure torch), shared by every model: encoded labels
[N, n_labels] (see `TableEncoder`) -> a summed embedding [N, hidden]
(`LabelEncoder`), one token per label [N, n_labels, size] (`LabelTokens`), or
a self-attention pooled embedding (`LabelAttention`)."""

import math
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

LabelSpecs = list[dict[str, Any]]

LABEL_EMBEDDINGS = ("categorical", "ordinal", "continuous")


def label_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """A label's embedding spec {"type", "size", "unknown"} (see
    `TableEncoder.embed_specs`), validated."""
    spec = {"unknown": False, **spec}
    if spec.get("type") not in LABEL_EMBEDDINGS or set(spec) != {
        "type",
        "size",
        "unknown",
    }:
        raise ValueError(
            f"label spec {spec} should have type (one of {LABEL_EMBEDDINGS}), "
            "size and unknown"
        )
    if spec["type"] == "continuous" and spec["size"] != 1:
        raise ValueError(f"continuous label spec {spec} should have size 1")
    if spec["type"] == "ordinal" and spec["size"] - spec["unknown"] < 1:
        raise ValueError(f"ordinal label spec {spec} has no levels")
    return spec


class LabelEncoder(nn.Module):
    token_columns: Tensor
    token_offsets: Tensor
    numeric_columns: Tensor
    unknown_columns: Tensor
    chain_start: Tensor

    def __init__(
        self,
        label_specs: LabelSpecs,
        hidden_size: int,
        numeric: str = "linear",
        numeric_hidden: int = 64,
        sigma: float = 1.0,
    ) -> None:
        """Embed every label and sum the embeddings, in one lookup and one
        matmul whatever the number of labels.

        - categorical: a learned embedding per token (all token labels share
          one table, at per-label offsets);
        - ordinal: level k's embedding is level k-1's plus a learned step (the
          same capacity as categorical, but neighbouring levels share
          parameters, and weight decay pulls them together);
        - continuous, by `numeric`: "linear" (value * a learned vector), "mlp"
          (per-label 1 -> numeric_hidden -> hidden_size, GELU) or "periodic"
          (sin / cos of `numeric_hidden` learned frequencies per label, init
          N(0, sigma) cycles per unit, -> per-label linear -> ReLU); plus a
          shared bias;
        - unknown: its own token (categorical, ordinal), or a learned vector
          added in place of the value (continuous, encoded as NaN).
        """
        super().__init__()
        self.specs = [label_spec(s) for s in label_specs]
        tokens = [i for i, s in enumerate(self.specs) if s["type"] != "continuous"]
        continuous = [i for i, s in enumerate(self.specs) if s["type"] == "continuous"]
        sizes = [self.specs[i]["size"] for i in tokens]
        offsets = np.cumsum([0, *sizes[:-1]]).tolist() if sizes else []
        self.register_buffer(
            "token_columns", torch.tensor(tokens, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "token_offsets", torch.tensor(offsets, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "numeric_columns",
            torch.tensor(continuous, dtype=torch.long),
            persistent=False,
        )
        # positions (within numeric_columns) of continuous labels with unknowns
        unknown = [j for j, i in enumerate(continuous) if self.specs[i]["unknown"]]
        self.register_buffer(
            "unknown_columns", torch.tensor(unknown, dtype=torch.long), persistent=False
        )
        token_weight = torch.randn(sum(sizes), hidden_size)
        # each ordinal token's chain start (the row of its first level), or -1
        chain_start = torch.full((sum(sizes),), -1, dtype=torch.long)
        for i, offset in zip(tokens, offsets, strict=True):
            spec = self.specs[i]
            levels = spec["size"] - spec["unknown"]
            if spec["type"] == "ordinal" and levels > 1:
                chain_start[offset : offset + levels] = offset
                # steps scaled so the last level's norm is ~sqrt(2) x the first's
                token_weight[offset + 1 : offset + levels] /= (levels - 1) ** 0.5
        self.register_buffer("chain_start", chain_start, persistent=False)
        self.has_chains = bool((chain_start >= 0).any())
        self.token_weight = nn.Parameter(token_weight)
        # initialised as the per-label nn.Linear(1, hidden) layers this replaces
        self.numeric_weight = nn.Parameter(
            torch.empty(len(continuous), hidden_size).uniform_(-1, 1)
        )
        self.bias = nn.Parameter(
            torch.empty(len(continuous), hidden_size).uniform_(-1, 1).sum(0)
        )
        self.unknown_weight = nn.Parameter(torch.randn(len(unknown), hidden_size))
        size, hidden = hidden_size, numeric_hidden
        if numeric not in {"linear", "mlp", "periodic"}:
            raise ValueError(f"unknown numeric embedding {numeric!r}")
        self.numeric = numeric
        n = len(self.numeric_columns)
        if numeric == "mlp":
            del self.numeric_weight
            # the first layer as per-label nn.Linear(1, hidden)
            self.mlp_weight = nn.Parameter(torch.empty(n, hidden).uniform_(-1, 1))
            self.mlp_bias = nn.Parameter(torch.empty(n, hidden).uniform_(-1, 1))
            self.mlp_out = nn.Parameter(torch.randn(n, hidden, size) / hidden**0.5)
        elif numeric == "periodic":
            del self.numeric_weight
            self.frequencies = nn.Parameter(sigma * torch.randn(n, hidden))
            self.periodic_out = nn.Parameter(
                torch.randn(n, 2 * hidden, size) / (2 * hidden) ** 0.5
            )
            self.periodic_bias = nn.Parameter(torch.zeros(n, size))

    def numeric_tokens(self, values: Tensor) -> Tensor:
        """Continuous values [N, n] (NaN = unknown) -> [N, n, size]."""
        x = values.nan_to_num(0.0).unsqueeze(-1)
        if self.numeric == "linear":
            numeric = x * self.numeric_weight
        elif self.numeric == "mlp":
            h = F.gelu(x * self.mlp_weight + self.mlp_bias)
            numeric = torch.einsum("bnh,nhd->bnd", h, self.mlp_out)
        else:
            angles = 2 * math.pi * x * self.frequencies
            features = torch.cat((angles.sin(), angles.cos()), dim=-1)
            numeric = F.relu(
                torch.einsum("bnf,nfd->bnd", features, self.periodic_out)
                + self.periodic_bias
            )
        if len(self.unknown_columns):
            unknown = values[:, self.unknown_columns].isnan().unsqueeze(-1)
            extra = torch.zeros_like(numeric)
            extra[:, self.unknown_columns] = unknown * self.unknown_weight
            if self.numeric == "linear":  # value 0: the unknown vector alone
                numeric = numeric + extra
            else:
                known = torch.ones_like(numeric[..., :1])
                known[:, self.unknown_columns] = (~unknown).to(numeric.dtype)
                numeric = numeric * known + extra
        return numeric

    def token_table(self) -> Tensor:
        """Embeddings of every token [tokens, hidden]: ordinal levels are
        cumulative sums of their steps."""
        weight = self.token_weight
        if not self.has_chains:
            return weight
        # sums[r] = weight[:r].sum(0)
        sums = F.pad(weight.cumsum(0), (0, 0, 1, 0))
        rows = torch.arange(len(weight), device=weight.device)
        chained = sums[rows + 1] - sums[self.chain_start.clamp(min=0)]
        return torch.where((self.chain_start >= 0).unsqueeze(-1), chained, weight)

    def forward(self, labels: Tensor) -> Tensor:
        """Encoded labels [N, n_labels] (see `TableEncoder`) -> [N, hidden]."""
        embedded = self.bias.expand(len(labels), -1)
        if len(self.token_columns):
            tokens = labels[:, self.token_columns].long() + self.token_offsets
            embedded = embedded + F.embedding_bag(
                tokens, self.token_table(), mode="sum"
            )
        if len(self.numeric_columns) and self.numeric != "linear":
            embedded = embedded + self.numeric_tokens(
                labels[:, self.numeric_columns]
            ).sum(1)
        elif len(self.numeric_columns):
            values = labels[:, self.numeric_columns]
            if len(self.unknown_columns):
                unknown = values[:, self.unknown_columns].isnan()
                embedded = embedded + unknown.to(values.dtype) @ self.unknown_weight
            # unknown (NaN) values contribute only their unknown vector
            embedded = embedded + values.nan_to_num(0.0) @ self.numeric_weight
        return embedded


class LabelTokens(LabelEncoder):
    def __init__(
        self,
        label_specs: LabelSpecs,
        size: int,
        numeric: str = "linear",
        hidden: int = 64,
        sigma: float = 1.0,
    ) -> None:
        """Embed each label as its own token: [N, n_labels] -> [N, n_labels,
        size], the same embeddings as `LabelEncoder` (categorical, ordinal,
        continuous by `numeric`, unknown) plus a learned per-label identity,
        then a LayerNorm. Tokens are ordered token labels first, then
        continuous ones (order doesn't matter to attention)."""
        super().__init__(label_specs, size, numeric, hidden, sigma)
        del self.bias  # the per-label identity takes its place
        order = [*self.token_columns.tolist(), *self.numeric_columns.tolist()]
        self.identity = nn.Parameter(0.02 * torch.randn(len(order), size))
        self.norm = nn.LayerNorm(size)

    def forward(self, labels: Tensor) -> Tensor:
        parts = []
        if len(self.token_columns):
            tokens = labels[:, self.token_columns].long() + self.token_offsets
            parts.append(F.embedding(tokens, self.token_table()))
        if len(self.numeric_columns):
            parts.append(self.numeric_tokens(labels[:, self.numeric_columns]))
        if not parts:
            return labels.new_zeros(len(labels), 0, self.identity.shape[1])
        return self.norm(torch.cat(parts, dim=1) + self.identity)


class LabelAttention(nn.Module):
    def __init__(
        self,
        label_specs: LabelSpecs,
        hidden_size: int,
        size: int = 128,
        layers: int = 2,
        heads: int = 4,
        dropout: float = 0.0,
        numeric: str = "linear",
        numeric_hidden: int = 64,
        sigma: float = 1.0,
    ) -> None:
        """Labels [N, n_labels] -> [N, hidden_size] by self-attention: one
        `LabelTokens` token of width `size` per label plus a learned pooling
        token, `layers` pre-norm transformer encoder layers, then the pooling
        token's output projected to `hidden_size`. A drop-in for the summing
        `LabelEncoder` that lets labels interact."""
        super().__init__()
        self.tokens = LabelTokens(label_specs, size, numeric, numeric_hidden, sigma)
        self.pool = nn.Parameter(0.02 * torch.randn(1, 1, size))
        layer = nn.TransformerEncoderLayer(
            size,
            heads,
            4 * size,
            dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, layers, norm=nn.LayerNorm(size), enable_nested_tensor=False
        )
        self.out = nn.Linear(size, hidden_size)

    def forward(self, labels: Tensor) -> Tensor:
        tokens = self.tokens(labels)
        pool = self.pool.expand(len(labels), -1, -1).to(tokens.dtype)
        return self.out(self.encoder(torch.cat((pool, tokens), dim=1))[:, 0])


class Prior(nn.Module):
    def __init__(self, labels_size: int, latent_dim: int) -> None:
        """Conditional prior p(z|labels): (mu, log_var) from embedded labels."""
        super().__init__()
        self.hidden = nn.Linear(labels_size, labels_size)
        self.mu = nn.Linear(labels_size, latent_dim)
        self.log_var = nn.Linear(labels_size, latent_dim)

    def forward(self, embedded: Tensor) -> tuple[Tensor, Tensor]:
        hidden = torch.relu(self.hidden(embedded))
        return self.mu(hidden), self.log_var(hidden)
