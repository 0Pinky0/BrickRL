import torch
from torch import nn
from torch.nn import functional as F
from .vector import get_fc_layer


class SumMerge(nn.Module):
    def __init__(self):
        """Merge streams using a simple sum (faster than Merge, for large stream).

        Streams must have the same size.
        This module can merge any type of stream (vector, units or visual).
        """
        super().__init__()

    def forward(self, inputs) -> torch.Tensor:
        return sum(inputs)


class VectorMerge(nn.Module):
    def __init__(
            self,
            input_sizes,
            output_size,
            pointwise_gate=True,
            use_layer_norm=True,
    ):
        """Initializes VectorMerge module.

        Args:
            input_sizes: A dictionary mapping input names to their size (a single
                integer for 1d inputs, or None for 0d inputs).
                If an input size is None, we assume it's ().
            output_size: The size of the output vector.
            pointwise_gate: The type of gating mechanism to use.
            use_layer_norm: Whether to use layer normalization.
        """
        super().__init__()
        self._input_sizes = input_sizes
        self._input_num = len(input_sizes)
        self._output_size = output_size
        self._gate_size = self._output_size if pointwise_gate else 1

        self.preprocess = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(input_size) if use_layer_norm else nn.Identity(),
                    nn.SiLU(),
                )
                for input_size in input_sizes
            ]
        )
        self.output_fc = nn.ModuleList(
            [
                get_fc_layer(input_size, self._output_size, orthogonal_init=False)
                for input_size in input_sizes
            ]
        )
        self.gate_fc = nn.ModuleList(
            [
                get_fc_layer(input_size, self._input_num * self._gate_size, orthogonal_init=True)
                for input_size in input_sizes
            ]
        )

    def forward(self, inputs) -> torch.Tensor:
        features = [self.preprocess[i](inputs[i]) for i in range(self._input_num)]

        gates = sum(
            [self.gate_fc[i](features[i]) for i in range(self._input_num)]
        )
        gates = gates.reshape(-1, self._input_num, self._gate_size)
        gates = F.softmax(gates, dim=-2)

        outputs = torch.stack(
            [self.output_fc[i](features[i]) for i in range(self._input_num)],
            dim=-2,
        )
        outputs *= gates
        return outputs.sum(dim=-2)


class VectorMergeBinary(nn.Module):
    def __init__(
            self,
            input_sizes,
            output_size,
            pointwise_gate=True,
            use_layer_norm=True,
    ):
        """Initializes VectorMerge module.

        Args:
            input_sizes: A dictionary mapping input names to their size (a single
                integer for 1d inputs, or None for 0d inputs).
                If an input size is None, we assume it's ().
            output_size: The size of the output vector.
            pointwise_gate: The type of gating mechanism to use.
            use_layer_norm: Whether to use layer normalization.
        """
        super().__init__()
        self._input_sizes = input_sizes
        self._input_num = len(input_sizes)
        assert self._input_num == 2
        self._output_size = output_size
        self._gate_size = self._output_size if pointwise_gate else 1

        self.preprocess = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(input_size) if use_layer_norm else nn.Identity(),
                    nn.SiLU(),
                )
                for input_size in input_sizes
            ]
        )
        self.output_fc = nn.ModuleList(
            [
                get_fc_layer(input_size, self._output_size, orthogonal_init=False)
                for input_size in input_sizes
            ]
        )
        self.gate_fc = nn.ModuleList(
            [
                get_fc_layer(input_size, self._gate_size, orthogonal_init=True)
                for input_size in input_sizes
            ]
        )

    def forward(self, inputs) -> torch.Tensor:
        features = [self.preprocess[i](inputs[i]) for i in range(self._input_num)]

        gates = sum(
            [self.gate_fc[i](features[i]) for i in range(self._input_num)]
        )
        gates = F.sigmoid(gates)
        gates = torch.stack(
            [gates, 1. - gates],
            dim=-2,
        )

        outputs = torch.stack(
            [self.output_fc[i](features[i]) for i in range(self._input_num)],
            dim=-2,
        )
        outputs *= gates
        return outputs.sum(dim=-2)


class VectorMergeNoGate(nn.Module):
    def __init__(
            self,
            input_sizes,
            output_size,
            use_layer_norm=True,
    ):
        """Initializes VectorMerge module.

        Args:
            input_sizes: A dictionary mapping input names to their size (a single
                integer for 1d inputs, or None for 0d inputs).
                If an input size is None, we assume it's ().
            output_size: The size of the output vector.
            use_layer_norm: Whether to use layer normalization.
        """
        super().__init__()
        self._input_sizes = input_sizes
        self._input_num = len(input_sizes)
        self._output_size = output_size

        self.encoders = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(input_size) if use_layer_norm else nn.Identity(),
                    nn.SiLU(),
                    get_fc_layer(input_size, self._output_size, orthogonal_init=False),
                )
                for input_size in input_sizes
            ]
        )

    def forward(self, inputs) -> torch.Tensor:
        outputs = sum([self.encoders[i](inputs[i]) for i in range(self._input_num)])
        return outputs
