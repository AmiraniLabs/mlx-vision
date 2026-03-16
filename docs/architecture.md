# Architecture

`mlx-vision` is organized around two layers.

## Core preprocessing

The core layer provides image loading and transform utilities that return
`mlx.core.array` values and follow HWC or BHWC layout conventions.

This layer depends on:

- `mlx`
- `numpy`
- `opencv-python`

## Apple Vision integration

The optional Vision layer bridges MLX image inputs into native Apple Vision
requests. File paths are passed through native URL loading when possible, while
in-memory tensors are converted into `CGImage` objects before request dispatch.

This layer is intentionally conservative in v0.1.0:

- shared request handler path
- path and array inputs only
- normalized bounding box outputs
- saliency extraction that respects row stride

The optional dependency boundary keeps the preprocessing API usable without
requiring PyObjC on non-macOS systems.
