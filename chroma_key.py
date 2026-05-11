import numpy as np
from PIL import Image


def auto_key_color(img_rgb: np.ndarray) -> tuple[int, int, int]:
    h, w, _ = img_rgb.shape
    pts = []
    band = max(1, min(h, w) // 50)
    pts.append(img_rgb[:band, :].reshape(-1, 3))
    pts.append(img_rgb[-band:, :].reshape(-1, 3))
    pts.append(img_rgb[:, :band].reshape(-1, 3))
    pts.append(img_rgb[:, -band:].reshape(-1, 3))
    edge = np.concatenate(pts, axis=0)

    sat = edge.max(axis=1).astype(np.int16) - edge.min(axis=1).astype(np.int16)
    vivid = edge[sat > 60]
    pool = vivid if len(vivid) > 100 else edge
    return tuple(int(v) for v in np.median(pool, axis=0))


def chroma_key(
    image: Image.Image,
    key_color: tuple[int, int, int] | None = None,
    tolerance: float = 35.0,
    softness: float = 30.0,
    despill: bool = True,
) -> Image.Image:
    rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    if key_color is None:
        key_color = auto_key_color(rgb)
    key = np.array(key_color, dtype=np.float32)

    diff = rgb.astype(np.float32) - key
    dist = np.linalg.norm(diff, axis=-1)
    alpha = np.clip((dist - tolerance) / max(softness, 1e-3), 0.0, 1.0)
    alpha_u8 = (alpha * 255).astype(np.uint8)

    out_rgb = rgb.copy()
    if despill:
        r, g, b = out_rgb[..., 0].astype(np.int16), out_rgb[..., 1].astype(np.int16), out_rgb[..., 2].astype(np.int16)
        kr, kg, kb = int(key_color[0]), int(key_color[1]), int(key_color[2])
        if kg >= kr and kg >= kb:
            limit = np.maximum(r, b)
            g_new = np.minimum(g, limit)
            out_rgb[..., 1] = g_new.astype(np.uint8)
        elif kb >= kr and kb >= kg:
            limit = np.maximum(r, g)
            b_new = np.minimum(b, limit)
            out_rgb[..., 2] = b_new.astype(np.uint8)
        elif kr >= kg and kr >= kb:
            limit = np.maximum(g, b)
            r_new = np.minimum(r, limit)
            out_rgb[..., 0] = r_new.astype(np.uint8)

    rgba = np.dstack([out_rgb, alpha_u8])
    return Image.fromarray(rgba, "RGBA")
