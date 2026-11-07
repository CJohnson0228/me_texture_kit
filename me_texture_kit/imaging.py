"""Pixel work with numpy: channel splitting, normal-map conversion, forms/detail split, packing."""
from pathlib import Path

import bpy
import numpy as np


def load(path, colorspace="sRGB", name=None):
    path = str(path)
    for img in bpy.data.images:
        if bpy.path.abspath(img.filepath) == path:
            return img
    img = bpy.data.images.load(path, check_existing=True)
    if name:
        img.name = name
    img.colorspace_settings.name = colorspace
    img.alpha_mode = "NONE"          # alpha is data in ME textures, never layer transparency
    return img


def load_packed(path, colorspace="Non-Color"):
    """Separate datablock whose Alpha output is the file's alpha (CHANNEL_PACKED), for shaders that read
    alpha as data. The shared datablock from load() ignores alpha so paint layers stay opaque."""
    path = str(path)
    for img in bpy.data.images:
        if img.get("me_tk_packed") and bpy.path.abspath(img.filepath) == path:
            return img
    img = bpy.data.images.load(path, check_existing=False)
    img.name = Path(path).stem + " (alpha)"
    img["me_tk_packed"] = True
    img.colorspace_settings.name = colorspace
    img.alpha_mode = "CHANNEL_PACKED"
    return img


def read_raw(path):
    """Stored pixel values of an image file (no colour conversion, no shared datablock)."""
    img = bpy.data.images.load(str(path), check_existing=False)
    img.colorspace_settings.name = "Non-Color"
    try:
        return pixels(img)
    finally:
        bpy.data.images.remove(img)


def pixels(img):
    w, h = img.size
    a = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(a)
    return a.reshape(h, w, 4)


def save_array(arr, path, name, colorspace="Non-Color", fmt="PNG"):
    """arr (h, w, 4) float 0..1 → image file + loaded datablock."""
    h, w = arr.shape[:2]
    img = bpy.data.images.get(name)
    if img is None or tuple(img.size) != (w, h):
        if img:
            bpy.data.images.remove(img)
        img = bpy.data.images.new(name, w, h, alpha=True, float_buffer=False, is_data=(colorspace == "Non-Color"))
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(np.ascontiguousarray(arr, np.float32).ravel())
    img.filepath_raw = str(path)
    img.file_format = fmt
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    img.save()
    img.alpha_mode = "NONE"
    return img


def gray(channel):
    """(h, w) → (h, w, 4) grey RGBA."""
    out = np.empty(channel.shape + (4,), np.float32)
    out[..., 0] = out[..., 1] = out[..., 2] = channel
    out[..., 3] = 1.0
    return out


# ------------------------------------------------------------------ normals
def game_to_tangent(px, src="rg", flip_green=True):
    """Game normal texture → unit tangent-space vectors (h, w, 3), OpenGL (+Y up) convention.

    LE2 stores BC5 (R,G only; B rebuilt). UE3 uses DirectX (-Y) green."""
    x = px[..., 0] * 2 - 1
    y = px[..., 1] * 2 - 1
    if flip_green:
        y = -y
    if "b" in src:
        z = px[..., 2] * 2 - 1
    else:
        z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
    n = np.stack([x, y, z], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8
    return n


def tangent_to_image(n):
    out = np.empty(n.shape[:2] + (4,), np.float32)
    out[..., :3] = n * 0.5 + 0.5
    out[..., 3] = 1
    return out


def tangent_to_game(n, flip_green=True):
    n = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8)
    y = -n[..., 1] if flip_green else n[..., 1]
    out = np.empty(n.shape[:2] + (3,), np.float32)
    out[..., 0] = n[..., 0] * 0.5 + 0.5
    out[..., 1] = y * 0.5 + 0.5
    out[..., 2] = n[..., 2] * 0.5 + 0.5
    return out


def _blur(a, factor):
    """Low-pass: block-average down by `factor`, small box blur, bilinear back up (wrap-free)."""
    h, w = a.shape[:2]
    f = max(1, min(factor, h // 4, w // 4))
    hs, ws = h // f, w // f
    small = a[:hs * f, :ws * f].reshape(hs, f, ws, f, -1).mean(axis=(1, 3))
    for axis in (0, 1):  # 3-tap box, twice
        for _ in range(2):
            small = (np.roll(small, 1, axis) + small + np.roll(small, -1, axis)) / 3
    yi = (np.arange(h) + 0.5) / f - 0.5
    xi = (np.arange(w) + 0.5) / f - 0.5
    y0 = np.clip(np.floor(yi).astype(int), 0, hs - 1)
    x0 = np.clip(np.floor(xi).astype(int), 0, ws - 1)
    y1 = np.clip(y0 + 1, 0, hs - 1)
    x1 = np.clip(x0 + 1, 0, ws - 1)
    fy = np.clip(yi - y0, 0, 1)[:, None, None]
    fx = np.clip(xi - x0, 0, 1)[None, :, None]
    top = small[y0][:, x0] * (1 - fx) + small[y0][:, x1] * fx
    bot = small[y1][:, x0] * (1 - fx) + small[y1][:, x1] * fx
    return top * (1 - fy) + bot * fy


def rnm(base, detail):
    """Reoriented Normal Mapping (what Ucupaint's 'Overlay' normal blend computes)."""
    t = base + np.array([0, 0, 1], np.float32)
    u = detail * np.array([-1, -1, 1], np.float32)
    r = t * (np.sum(t * u, -1, keepdims=True) / np.maximum(t[..., 2:3], 1e-4)) - u
    return r / (np.linalg.norm(r, axis=-1, keepdims=True) + 1e-8)


def split_forms_detail(n, radius_frac=1 / 128):
    """Tangent normals → (forms, detail) with rnm(forms, detail) == n.

    forms = low-pass (folds, padding, bevels — the shapes the mesh lacks)
    detail = the original expressed relative to the forms (weave, seams, scratches): RNM's inverse, i.e.
             the rotation that takes the forms normal back to +Z applied to the original."""
    h = n.shape[0]
    f = max(2, int(round(h * radius_frac)))
    forms = _blur(n, f)
    forms /= np.linalg.norm(forms, axis=-1, keepdims=True) + 1e-8
    inv = forms * np.array([-1, -1, 1], np.float32)
    detail = rnm(inv, n)
    return forms.astype(np.float32), detail.astype(np.float32)
