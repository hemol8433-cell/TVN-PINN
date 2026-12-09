"""SOAP optimizer from the original Beltrami case."""

from __future__ import annotations

from itertools import chain
from typing import Iterable

import torch
from torch import nn
from torch.optim import Optimizer


class SOAP(Optimizer):
    """Shampoo with Adam in the preconditioner's eigenbasis."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 3e-3,
        betas: tuple[float, float] = (0.95, 0.95),
        shampoo_beta: float = -1.0,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        precondition_frequency: int = 10,
        max_precond_dim: int = 10000,
        merge_dims: bool = False,
        precondition_1d: bool = False,
        normalize_grads: bool = False,
        data_format: str = "channels_first",
        correct_bias: bool = True,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta values: {betas}")
        if precondition_frequency < 1:
            raise ValueError("precondition_frequency must be >= 1")
        if max_precond_dim < 1:
            raise ValueError("max_precond_dim must be >= 1")
        if data_format not in {"channels_first", "channels_last"}:
            raise ValueError(f"Unsupported data_format: {data_format}")

        defaults = {
            "lr": lr,
            "betas": betas,
            "shampoo_beta": shampoo_beta,
            "eps": eps,
            "weight_decay": weight_decay,
            "precondition_frequency": precondition_frequency,
            "max_precond_dim": max_precond_dim,
            "merge_dims": merge_dims,
            "precondition_1d": precondition_1d,
            "normalize_grads": normalize_grads,
            "correct_bias": correct_bias,
        }
        super().__init__(params, defaults)
        self._data_format = data_format

    def merge_dims(self, grad: torch.Tensor, max_precond_dim: int) -> torch.Tensor:
        """Merge adjacent dimensions while their product stays bounded."""
        if self._data_format == "channels_last" and grad.dim() == 4:
            grad = grad.permute(0, 3, 1, 2)

        new_shape: list[int] = []
        curr_shape = 1
        for sh in grad.shape:
            candidate = curr_shape * int(sh)
            if candidate > max_precond_dim:
                if curr_shape > 1:
                    new_shape.append(curr_shape)
                curr_shape = int(sh)
            else:
                curr_shape = candidate

        if curr_shape > 1 or not new_shape:
            new_shape.append(curr_shape)
        return grad.reshape(new_shape)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("SOAP does not support sparse gradients")

                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(grad)
                    state["exp_avg_sq"] = torch.zeros_like(grad)

                if "Q" not in state:
                    self.init_preconditioner(
                        grad,
                        state,
                        precondition_frequency=group["precondition_frequency"],
                        precondition_1d=group["precondition_1d"],
                        shampoo_beta=(
                            group["shampoo_beta"]
                            if group["shampoo_beta"] >= 0
                            else group["betas"][1]
                        ),
                        max_precond_dim=group["max_precond_dim"],
                        merge_dims=group["merge_dims"],
                    )
                    self.update_preconditioner(
                        grad,
                        state,
                        max_precond_dim=group["max_precond_dim"],
                        merge_dims=group["merge_dims"],
                        precondition_1d=group["precondition_1d"],
                    )
                    # Match the official implementation: the first gradient
                    # initializes Shampoo's basis and does not update parameters.
                    continue

                grad_projected = self.project(
                    grad,
                    state,
                    merge_dims=group["merge_dims"],
                    max_precond_dim=group["max_precond_dim"],
                )

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                beta1, beta2 = group["betas"]
                state["step"] += 1

                exp_avg.mul_(beta1).add_(grad_projected, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(
                    grad_projected,
                    grad_projected,
                    value=1.0 - beta2,
                )

                denom = exp_avg_sq.sqrt().add_(group["eps"])
                transformed = self.project_back(
                    exp_avg / denom,
                    state,
                    merge_dims=group["merge_dims"],
                    max_precond_dim=group["max_precond_dim"],
                )

                if group["normalize_grads"]:
                    transformed = transformed / (1e-30 + torch.mean(transformed.square()).sqrt())

                step_size = group["lr"]
                if group["correct_bias"]:
                    bias_correction1 = 1.0 - beta1 ** state["step"]
                    bias_correction2 = 1.0 - beta2 ** state["step"]
                    step_size *= bias_correction2**0.5 / bias_correction1

                p.add_(transformed, alpha=-step_size)

                if group["weight_decay"] > 0.0:
                    p.add_(p, alpha=-group["lr"] * group["weight_decay"])

                # Update the basis only after the parameter update, so the
                # current gradient is not used in its own projection.
                self.update_preconditioner(
                    grad,
                    state,
                    max_precond_dim=group["max_precond_dim"],
                    merge_dims=group["merge_dims"],
                    precondition_1d=group["precondition_1d"],
                )

        return loss

    def init_preconditioner(
        self,
        grad: torch.Tensor,
        state: dict,
        precondition_frequency: int = 10,
        shampoo_beta: float = 0.95,
        max_precond_dim: int = 10000,
        precondition_1d: bool = False,
        merge_dims: bool = False,
    ) -> None:
        state["GG"] = []
        if grad.dim() == 1:
            if not precondition_1d or grad.shape[0] > max_precond_dim:
                state["GG"].append([])
            else:
                state["GG"].append(
                    torch.zeros(
                        grad.shape[0],
                        grad.shape[0],
                        device=grad.device,
                        dtype=grad.dtype,
                    )
                )
        else:
            work_grad = self.merge_dims(grad, max_precond_dim) if merge_dims else grad
            for sh in work_grad.shape:
                if sh > max_precond_dim:
                    state["GG"].append([])
                else:
                    state["GG"].append(torch.zeros(sh, sh, device=grad.device, dtype=grad.dtype))

        state["Q"] = None
        state["precondition_frequency"] = precondition_frequency
        state["shampoo_beta"] = shampoo_beta

    def project(
        self,
        grad: torch.Tensor,
        state: dict,
        merge_dims: bool = False,
        max_precond_dim: int = 10000,
    ) -> torch.Tensor:
        original_shape = grad.shape
        permuted_shape = None
        if merge_dims:
            if grad.dim() == 4 and self._data_format == "channels_last":
                permuted_shape = grad.permute(0, 3, 1, 2).shape
            grad = self.merge_dims(grad, max_precond_dim)

        for mat in state["Q"]:
            if isinstance(mat, torch.Tensor) and mat.numel() > 0:
                grad = torch.tensordot(grad, mat, dims=[[0], [0]])
            else:
                order = list(range(1, grad.dim())) + [0]
                grad = grad.permute(order)

        if merge_dims:
            if self._data_format == "channels_last" and len(original_shape) == 4:
                assert permuted_shape is not None
                grad = grad.reshape(permuted_shape).permute(0, 2, 3, 1)
            else:
                grad = grad.reshape(original_shape)
        return grad

    def project_back(
        self,
        grad: torch.Tensor,
        state: dict,
        merge_dims: bool = False,
        max_precond_dim: int = 10000,
    ) -> torch.Tensor:
        original_shape = grad.shape
        permuted_shape = None
        if merge_dims:
            if self._data_format == "channels_last" and grad.dim() == 4:
                permuted_shape = grad.permute(0, 3, 1, 2).shape
            grad = self.merge_dims(grad, max_precond_dim)

        for mat in state["Q"]:
            if isinstance(mat, torch.Tensor) and mat.numel() > 0:
                grad = torch.tensordot(grad, mat, dims=[[0], [1]])
            else:
                order = list(range(1, grad.dim())) + [0]
                grad = grad.permute(order)

        if merge_dims:
            if self._data_format == "channels_last" and len(original_shape) == 4:
                assert permuted_shape is not None
                grad = grad.reshape(permuted_shape).permute(0, 2, 3, 1)
            else:
                grad = grad.reshape(original_shape)
        return grad

    @torch.no_grad()
    def update_preconditioner(
        self,
        grad: torch.Tensor,
        state: dict,
        max_precond_dim: int = 10000,
        merge_dims: bool = False,
        precondition_1d: bool = False,
    ) -> None:
        if state["Q"] is not None:
            state["exp_avg"] = self.project_back(
                state["exp_avg"],
                state,
                merge_dims=merge_dims,
                max_precond_dim=max_precond_dim,
            )

        if grad.dim() == 1:
            if precondition_1d and grad.shape[0] <= max_precond_dim:
                outer = grad.unsqueeze(1) @ grad.unsqueeze(0)
                state["GG"][0].lerp_(outer, 1.0 - state["shampoo_beta"])
        else:
            work_grad = self.merge_dims(grad, max_precond_dim) if merge_dims else grad
            for idx, sh in enumerate(work_grad.shape):
                if sh <= max_precond_dim:
                    dims = [*chain(range(idx), range(idx + 1, work_grad.dim()))]
                    outer = torch.tensordot(work_grad, work_grad, dims=[dims, dims])
                    state["GG"][idx].lerp_(
                        outer,
                        1.0 - state["shampoo_beta"],
                    )

        if state["Q"] is None:
            state["Q"] = self.get_orthogonal_matrix(state["GG"])
        elif state["step"] > 0 and state["step"] % state["precondition_frequency"] == 0:
            state["Q"] = self.get_orthogonal_matrix_qr(
                state,
                max_precond_dim=max_precond_dim,
                merge_dims=merge_dims,
            )

        if state["step"] > 0:
            state["exp_avg"] = self.project(
                state["exp_avg"],
                state,
                merge_dims=merge_dims,
                max_precond_dim=max_precond_dim,
            )

    @staticmethod
    def get_orthogonal_matrix(matrices: list) -> list:
        result = []
        for matrix in matrices:
            if not isinstance(matrix, torch.Tensor) or matrix.numel() == 0:
                result.append([])
                continue

            original_dtype = matrix.dtype
            original_device = matrix.device
            work = matrix.float() if matrix.dtype != torch.float32 else matrix
            eye = torch.eye(work.shape[0], device=work.device, dtype=work.dtype)
            try:
                _, q = torch.linalg.eigh(work + 1e-30 * eye)
            except RuntimeError:
                work64 = work.double()
                eye64 = torch.eye(work64.shape[0], device=work64.device, dtype=work64.dtype)
                _, q = torch.linalg.eigh(work64 + 1e-30 * eye64)
                q = q.to(work.dtype)
            q = torch.flip(q, dims=[1])
            result.append(q.to(device=original_device, dtype=original_dtype))
        return result

    def get_orthogonal_matrix_qr(
        self,
        state: dict,
        max_precond_dim: int = 10000,
        merge_dims: bool = False,
    ) -> list:
        precond_list = state["GG"]
        orth_list = state["Q"]
        matrices = []
        orth_matrices = []
        dtypes = []
        devices = []

        for matrix, orth in zip(precond_list, orth_list):
            if not isinstance(matrix, torch.Tensor) or matrix.numel() == 0:
                matrices.append([])
                orth_matrices.append([])
                dtypes.append(None)
                devices.append(None)
                continue
            matrices.append(matrix.float())
            orth_matrices.append(orth.float())
            dtypes.append(matrix.dtype)
            devices.append(matrix.device)

        original_shape = state["exp_avg_sq"].shape
        permuted_shape = None
        if self._data_format == "channels_last" and len(original_shape) == 4:
            permuted_shape = state["exp_avg_sq"].permute(0, 3, 1, 2).shape
        exp_avg_sq = (
            self.merge_dims(state["exp_avg_sq"], max_precond_dim)
            if merge_dims
            else state["exp_avg_sq"]
        )

        result = []
        for idx, (matrix, orth) in enumerate(zip(matrices, orth_matrices)):
            if not isinstance(matrix, torch.Tensor):
                result.append([])
                continue

            estimated_eigenvalues = torch.diag(orth.T @ matrix @ orth)
            sort_idx = torch.argsort(estimated_eigenvalues, descending=True)
            exp_avg_sq = exp_avg_sq.index_select(idx, sort_idx.to(exp_avg_sq.device))
            orth = orth[:, sort_idx]
            power_iter = matrix @ orth
            q, _ = torch.linalg.qr(power_iter)
            result.append(q.to(device=devices[idx], dtype=dtypes[idx]))

        if merge_dims:
            if self._data_format == "channels_last" and len(original_shape) == 4:
                assert permuted_shape is not None
                exp_avg_sq = exp_avg_sq.reshape(permuted_shape).permute(0, 2, 3, 1)
            else:
                exp_avg_sq = exp_avg_sq.reshape(original_shape)
        state["exp_avg_sq"] = exp_avg_sq
        return result
