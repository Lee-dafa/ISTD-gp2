import numpy as np


def mask_to_edge(mask, width=3):
    """Convert a binary mask to an edge label with morphological gradient.

    Args:
        mask: 2D binary-like array. Non-zero pixels are treated as foreground.
        width: odd integer edge width. A value of 3 gives a one-pixel radius.

    Returns:
        2D float32 array with values in {0, 1}.
    """
    if width <= 0 or width % 2 == 0:
        raise ValueError("width must be a positive odd integer.")

    mask = np.asarray(mask).astype(bool)
    radius = width // 2
    dilated = _binary_dilation(mask, radius)
    eroded = _binary_erosion(mask, radius)
    edge = np.logical_and(dilated, np.logical_not(eroded))
    return edge.astype(np.float32)


def _binary_dilation(mask, radius):
    if radius == 0:
        return mask.copy()

    height, width = mask.shape
    padded = np.pad(mask, radius, mode="constant", constant_values=False)
    output = np.zeros_like(mask, dtype=bool)

    kernel_size = 2 * radius + 1
    for row_offset in range(kernel_size):
        for col_offset in range(kernel_size):
            window = padded[row_offset : row_offset + height, col_offset : col_offset + width]
            output = np.logical_or(output, window)

    return output


def _binary_erosion(mask, radius):
    if radius == 0:
        return mask.copy()

    height, width = mask.shape
    padded = np.pad(mask, radius, mode="constant", constant_values=False)
    output = np.ones_like(mask, dtype=bool)

    kernel_size = 2 * radius + 1
    for row_offset in range(kernel_size):
        for col_offset in range(kernel_size):
            window = padded[row_offset : row_offset + height, col_offset : col_offset + width]
            output = np.logical_and(output, window)

    return output
