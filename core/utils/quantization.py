from importlib.metadata import metadata
from typing import List, Optional, Union
import numpy as np
import torch
from torch import distributions as dist

from core.model import Model

def lloyd_max(x, bits=8, iterations=1000):
    mu = x.mean()
    sigma = x.std(unbiased=False)

    z = (x - mu) / sigma
    normal = dist.Normal(0.0, 1.0)
    total_reconstruction_values = 2 ** bits
    u = torch.arange(0, 1, 1 / total_reconstruction_values, dtype=torch.float64)
    spacing = u[1] - u[0]
    u += 0.5 * spacing
    centers = normal.icdf(u)
    for i in range(iterations):
        initial_boundaries = (centers[:-1] + centers[1:]) * 0.5
        boundaries = torch.cat([torch.tensor([-np.inf]), initial_boundaries, torch.tensor([np.inf])], dim=0)

        cdf_values = normal.cdf(boundaries)
        pdf_values = normal.log_prob(boundaries).exp()
        diffs = pdf_values[:-1] - pdf_values[1:]
        cdf_diffs = cdf_values[1:] - cdf_values[:-1]
        old_centers = centers
        centers = diffs / cdf_diffs
        if not torch.isfinite(centers).all():
            raise ValueError("NaN encountered in centers during Lloyd-Max iterations.")
        if torch.max(torch.abs(centers - old_centers)) < 1e-6:
            break
    boundaries = (centers[:-1] + centers[1:]) * 0.5
    quantized_indices = torch.bucketize(z, boundaries)
    centers = centers * sigma + mu
    return centers, quantized_indices


def fwht(x):
    # get the shape of the input tensor
    # shape = x.shape
    m, n = x.shape
    if 2 ** int(np.log2(n)) != n:
        raise ValueError("The second dimension must be a power of 2.")

    y = x.clone().detach()
    for i in range(1, int(np.log2(n))+1):
        k = 2 ** i
        k2 = 2 ** (i - 1)

        y = torch.reshape(y, (m, -1, k))
        tmp = y[:, :,0:k2].clone()
        bot = y[:, :,k2:k].clone()
        y[:, :, 0:k2] = tmp + bot
        y[:, :, k2:k] = tmp - bot
        y = torch.reshape(y, x.shape)

    return y/n**0.5

def gaussian_compand(x: torch.Tensor, mu: torch.Tensor = 0.0, sigma: torch.Tensor = 1.0) -> torch.Tensor:
    transformed = dist.Normal(mu, sigma).cdf(x)
    return transformed

def inverse_gaussian_compand(y: torch.Tensor, mu: torch.Tensor = 0.0, sigma: torch.Tensor = 1.0) -> torch.Tensor:
    inverse_transformed = dist.Normal(mu, sigma).icdf(y)
    return inverse_transformed

def quantize_parameters(model: Model, method: str = "hadamard", bits: int = 8, block_size: Optional[int] = None,
                        seed: int = 0, quantizer: str = "uniform", repeat: int = 1, return_transformed: bool = False, variance_multiplier=1.0) -> tuple[torch.Tensor, dict]:
    assert 2 <= bits <= 8
    metadata = {}
    # want the hypernetwork parameters specifically
    parameters = torch.nn.utils.parameters_to_vector(model.network.hypernet.parameters())
    parameters = parameters.detach().to(device="cpu", dtype=torch.float32).clone()

    # pad to a multiple of two for Hadamard transform
    parameters_size = parameters.numel()
    metadata["parameters_size"] = parameters_size
    if method == "hadamard" or method == "fwht":
        padded_size = 2 ** int(np.ceil(np.log2(parameters_size)))
    else:
        padded_size = parameters_size

    padding = torch.zeros(padded_size - parameters_size, dtype=torch.float32)
    parameters = torch.cat([parameters, padding], dim=0)

    if method == "fwht":
        generator = torch.Generator().manual_seed(seed)
        # D = torch.randint(0, 2, (padded_size,), generator=generator, dtype=torch.float32) * 2 - 1
        # D_params = D * parameters
        for _ in range(repeat):
            D = torch.randint(
                0, 2, (padded_size,),
                generator=generator,
                dtype=torch.float32
            ) * 2 - 1
            parameters = fwht((D * parameters).reshape(1, -1)).flatten()
        metadata["repeat"] = repeat
        # parameters = fwht(D_params.reshape(1, -1)).flatten()
    if return_transformed:
        metadata["transformed"] = parameters.clone()

    # if companding is desired, apply the Gaussian companding function
    if quantizer == "gaussian":
        mu = parameters.mean()
        sigma = parameters.std(unbiased=False)
        sigma = sigma * variance_multiplier**0.5
        metadata["mu"] = mu.item()
        metadata["sigma"] = sigma.item()
        parameters = gaussian_compand(parameters, mu, sigma)

        parameters = torch.clamp(
            torch.floor(parameters * (2 ** bits)),
            0,
            2 ** bits - 1
        )
        parameters = parameters.to(torch.uint8)
    elif quantizer == "lloyd_max":
        centers, parameters = lloyd_max(parameters, bits)
        metadata["centers"] = centers
        parameters = parameters.to(torch.uint8)
    elif quantizer == "uniform":
        x_min = parameters.min()
        x_max = parameters.max()

        metadata["min"] = x_min.item()
        metadata["max"] = x_max.item()

        if x_max != x_min:
            parameters = torch.round(
                (parameters - x_min) / (x_max - x_min)
                * (2 ** bits - 1)
            )
        else:
            parameters = torch.zeros_like(parameters)

        parameters = parameters.to(torch.uint8)
    return parameters, metadata

def dequantize_parameters(quantized_parameters: torch.Tensor, metadata: dict, method: str = "hadamard",
                          bits: int = 8, seed: int = 0, quantizer: str = "uniform") -> torch.Tensor:
    assert 2 <= bits <= 8
    # dequantization step
    dequantized_parameters = quantized_parameters.to(torch.float32)

    # if companding was applied, apply the inverse Gaussian companding function
    if quantizer == "gaussian":
        shifted_parameters = (dequantized_parameters + 0.5) / (2 ** bits)
        dequantized_parameters = inverse_gaussian_compand(shifted_parameters, metadata.get("mu", 0.0), metadata.get("sigma", 1.0))
    elif quantizer == "lloyd_max":
        centers = metadata.get("centers", None)
        if centers is None:
            raise ValueError("Centers not found in metadata for Lloyd-Max dequantization.")
        dequantized_parameters = centers[dequantized_parameters.long()].float()
    elif quantizer == "uniform":
        x_min = metadata["min"]
        x_max = metadata["max"]

        dequantized_parameters = (
                dequantized_parameters.float() / (2 ** bits - 1)
                * (x_max - x_min) + x_min
        )


    if method == "fwht":
        padded_size = dequantized_parameters.numel()
        generator = torch.Generator().manual_seed(seed)

        D_list = []
        for _ in range(metadata.get("repeat", 1)):
            D = torch.randint(
                0, 2, (padded_size,),
                generator=generator,
                dtype=torch.float32
            ) * 2 - 1
            D_list.append(D)

        for D in reversed(D_list):
            H_params = fwht(
                dequantized_parameters.reshape(1, -1)
            ).flatten()
            dequantized_parameters = D * H_params

        # D = torch.randint(0, 2, (padded_size,), generator=generator, dtype=torch.float32) * 2 - 1
        # H_params = fwht(dequantized_parameters.reshape(1, -1)).flatten()
        # dequantized_parameters = D * H_params

    # reshape to the original size
    dequantized_parameters = dequantized_parameters[:metadata.get("parameters_size")]

    return dequantized_parameters

