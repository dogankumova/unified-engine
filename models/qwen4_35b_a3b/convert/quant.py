"""The card's weight formats and the conversion into them.

Every 64 weights along a row form a group with one BF16 scale. In 4 bit a group
is either FP4 (0, .5, 1, 1.5, 2, 3, 4, 6 with sign) or INT4 (-8..7); the sign of
the stored scale selects the format (negative = integer).
"""

import torch

GROUP = 64
FP4 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6.0])
SCALE_GRID = [0.45 + 0.025 * i for i in range(25)]  # tried scales, as a fraction of "largest weight = largest code"


def to_bf16(x):
    """Rounded to BF16, kept as FP32."""
    return x.to(torch.bfloat16).float()


def snap(group, scale, integer):
    """Nearest values the format can hold."""
    t = group / scale
    if integer:
        return t.round().clamp(-8, 7) * scale
    grid = FP4.to(group.device)
    return grid[torch.bucketize(t.abs(), (grid[1:] + grid[:-1]) / 2)] * t.sign() * scale


def snap_mixed(group, scale, is_integer):
    return torch.where(is_integer, snap(group, scale, True), snap(group, scale, False))


def best_scale(groups, weight):
    """Scale and format of every group [..., 64] with the smallest weighted squared error."""
    largest = groups.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    best_error = torch.full_like(largest, float("inf"))
    best, is_integer = torch.ones_like(largest), torch.zeros_like(largest, dtype=torch.bool)
    for integer in (False, True):
        for fraction in SCALE_GRID:
            scale = to_bf16(largest * fraction / (7.0 if integer else 6.0))
            error = ((snap(groups, scale, integer) - groups).pow(2) * weight).sum(-1, keepdim=True)
            better = error < best_error
            best_error = torch.where(better, error, best_error)
            best = torch.where(better, scale, best)
            is_integer = is_integer | better if integer else is_integer & ~better
    return best, is_integer


def convert_4bit(weights, moment, damping=0.01):
    """weights [E, N, K] -> 4 bit, for the inputs seen in calibration.

    moment [E, K, K] is the second moment of the inputs. Columns are converted one after the other, and the error made
    so far is compensated in the columns still to come, so the *product* with real inputs changes as little as possible.
    Returns (values, scales, is_integer).
    """
    columns = weights.shape[-1]
    moment = moment.clone()
    diagonal = moment.diagonal(dim1=-2, dim2=-1)
    diagonal += damping * diagonal.mean(-1, keepdim=True) + 1e-12
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(moment.cpu()))
    upper = torch.linalg.cholesky(inverse).mT.to(weights.device)
    weights, values, scales, formats = weights.clone(), torch.empty_like(weights), [], []
    for a in range(0, columns, GROUP):
        e = a + GROUP
        block = upper[:, a:e, a:e]
        diagonal = block.diagonal(dim1=-2, dim2=-1)
        group = weights[..., a:e].clone()
        scale, is_integer = best_scale(group, (1 / diagonal**2)[:, None])
        scales.append(scale)
        formats.append(is_integer)
        error = torch.empty_like(group)
        for j in range(GROUP):
            q = snap_mixed(group[..., j : j + 1], scale, is_integer)
            values[..., a + j] = q[..., 0]
            error[..., j] = (group[..., j] - q[..., 0]) / diagonal[:, j, None]
            if j < GROUP - 1:
                group[..., j + 1 :] -= error[..., j : j + 1] * block[:, j : j + 1, j + 1 :]
        if e < columns:
            weights[..., e:] -= error @ upper[:, a:e, e:]
    return values, torch.cat(scales, -1), torch.cat(formats, -1)


def pack_4bit(values, scales, is_integer):
    """-> (codes, scales) as the card stores them: two codes per byte, first weight in the low half."""
    t = values.unflatten(-1, (-1, GROUP)) / scales[..., None]
    integer_code = t.round().to(torch.int16) & 15
    fp4_code = torch.bucketize(t.abs() + 0.1, FP4.to(values.device)) - 1
    fp4_code = (fp4_code + 8 * (t < 0)).to(torch.int16)
    codes = torch.where(is_integer[..., None], integer_code, fp4_code).flatten(-2).to(torch.uint8)
    return codes[..., 0::2] | (codes[..., 1::2] << 4), torch.where(is_integer, -scales, scales).to(torch.bfloat16)


def unpack_4bit(codes, scales):
    nibbles = torch.stack((codes & 15, codes >> 4), -1).flatten(-2).long().unflatten(-1, (-1, GROUP))
    grid = FP4.to(codes.device)
    grid, scales = torch.cat((grid, -grid)), scales.float()[..., None]
    values = torch.where(scales < 0, (nibbles - 16 * (nibbles > 7)).float(), grid[nibbles])
    return (values * scales.abs()).flatten(-2)
