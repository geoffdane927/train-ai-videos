import math
import numpy as np

# A hand-authored little ruin/forest map. 0 is open floor; nonzero cells are walls.
WORLD = np.array([
    [1,1,1,1,1,1,1,1,1,1,1,1,1,1],
    [1,0,0,0,0,0,0,0,0,0,0,0,0,1],
    [1,0,2,2,0,0,0,3,3,0,0,0,0,1],
    [1,0,2,0,0,0,0,3,0,0,4,4,0,1],
    [1,0,2,0,0,0,0,0,0,0,4,0,0,1],
    [1,0,0,0,3,3,0,0,0,0,0,0,0,1],
    [1,0,0,0,3,0,0,2,2,2,0,0,0,1],
    [1,0,0,0,0,0,0,2,0,0,0,0,0,1],
    [1,0,4,0,0,0,0,0,0,0,3,0,0,1],
    [1,0,4,4,0,0,3,3,0,0,3,0,0,1],
    [1,0,0,0,0,0,0,0,0,0,0,0,0,1],
    [1,1,1,1,1,1,1,1,1,1,1,1,1,1],
], dtype=np.int32)

PALETTES = {
    1: (104, 111, 105),  # weathered stone
    2: (117, 91, 65),     # warm masonry
    3: (67, 91, 78),      # mossy stone
    4: (126, 105, 77),    # old timber
}

def is_wall(x, y):
    ix, iy = int(x), int(y)
    return iy < 0 or ix < 0 or iy >= WORLD.shape[0] or ix >= WORLD.shape[1] or WORLD[iy, ix] != 0

def render_scene(px, py, angle, width=96, height=54, quality=0, seed=0):
    """Render a deterministic first-person view. quality=1 is the aligned teacher target."""
    w, h = int(width), int(height)
    rng = np.random.default_rng(int(seed) & 0xffffffff)
    image = np.zeros((h, w, 3), dtype=np.uint8)

    # Sky and ground base gradients.
    horizon = h * 0.49
    yy = np.arange(h, dtype=np.float32)[:, None]
    sky_t = np.clip(yy / max(horizon, 1), 0, 1)
    sky = np.zeros((h, w, 3), dtype=np.float32)
    sky[:] = (36, 52, 53)
    sky += sky_t[..., None] * np.array([44, 37, 25], dtype=np.float32)
    image[:] = np.clip(sky, 0, 255).astype(np.uint8)

    # Floor casting: each row corresponds to a distance along the view ray.
    focal = (w * 0.5) / math.tan(1.05 * 0.5)
    xcoords = (np.arange(w, dtype=np.float32) - w * 0.5) / focal
    ray_angles = angle + np.arctan(xcoords)
    dirs_x, dirs_y = np.cos(ray_angles), np.sin(ray_angles)

    for y in range(max(1, int(horizon)), h):
        p = (y - horizon) / max(h * 0.52, 1)
        distance = min(18.0, 1.0 / max(p, 0.015))
        wx = px + dirs_x * distance
        wy = py + dirs_y * distance
        checker = ((np.floor(wx * 2) + np.floor(wy * 2)) % 2)
        grain = (np.sin(wx * 17.1 + wy * 8.3) + np.cos(wy * 21.7 - wx * 4.2)) * 3.0
        base = np.stack([54 + checker * 8, 62 + checker * 9, 48 + checker * 5], axis=1)
        if quality:
            detail = (np.sin(wx * 39.0) * np.cos(wy * 31.0) * 7.0 +
                      np.sin((wx + wy) * 73.0) * 3.0)
            base += detail[:, None]
        base += (grain * (0.45 if quality else 0.15))[:, None]
        fog = np.clip(distance / 17.0, 0, 0.82)
        fog_color = np.array([78, 91, 83], dtype=np.float32)
        row = base * (1 - fog[:, None]) + fog_color * fog[:, None]
        image[y] = np.clip(row, 0, 255).astype(np.uint8)

    # Wall casting using DDA for each vertical screen stripe.
    for sx, ray in enumerate(ray_angles):
        dx, dy = math.cos(ray), math.sin(ray)
        map_x, map_y = int(px), int(py)
        delta_x = abs(1.0 / dx) if abs(dx) > 1e-8 else 1e8
        delta_y = abs(1.0 / dy) if abs(dy) > 1e-8 else 1e8
        if dx < 0:
            step_x, side_x = -1, (px - map_x) * delta_x
        else:
            step_x, side_x = 1, (map_x + 1.0 - px) * delta_x
        if dy < 0:
            step_y, side_y = -1, (py - map_y) * delta_y
        else:
            step_y, side_y = 1, (map_y + 1.0 - py) * delta_y
        side = 0
        for _ in range(40):
            if side_x < side_y:
                side_x += delta_x
                map_x += step_x
                side = 0
            else:
                side_y += delta_y
                map_y += step_y
                side = 1
            if map_y < 0 or map_x < 0 or map_y >= WORLD.shape[0] or map_x >= WORLD.shape[1]:
                tile = 1
                break
            tile = int(WORLD[map_y, map_x])
            if tile:
                break
        distance = (side_x - delta_x) if side == 0 else (side_y - delta_y)
        distance = max(0.12, distance * math.cos(ray - angle))
        line_h = min(h * 3, int(h / distance))
        top = max(0, int(horizon - line_h * 0.5))
        bottom = min(h, int(horizon + line_h * 0.5))
        hit = (py + distance * dy) if side == 0 else (px + distance * dx)
        u = hit - math.floor(hit)
        base = np.array(PALETTES.get(tile, PALETTES[1]), dtype=np.float32)
        shade = (0.76 if side else 1.0) * (1.0 / (1.0 + distance * 0.075))
        rows = np.arange(top, bottom, dtype=np.float32)
        v = (rows - (horizon - line_h * 0.5)) / max(line_h, 1)
        mortar = ((np.floor(u * (7 if quality else 4)) +
                   np.floor(v * (10 if quality else 6))) % 2)
        variation = (mortar - 0.5) * (15 if quality else 7)
        if quality:
            micro = (math.sin(u * 137.0 + tile) * 4.0 +
                     math.cos(v * 89.0 + u * 31.0) * 3.0)
            variation = variation + micro
        column = base[None, :] * shade + variation[:, None]
        # A subtle warm light near the centre of the corridor.
        glow = math.exp(-((sx / max(w, 1) - 0.52) / 0.22) ** 2) * math.exp(-distance * 0.22)
        column += np.array([23, 13, 3], dtype=np.float32)[None, :] * glow
        image[top:bottom, sx] = np.clip(column, 0, 255).astype(np.uint8)

    # A restrained filmic curve and fine sensor/grain texture on teacher frames.
    if quality:
        f = image.astype(np.float32) / 255.0
        f = np.clip((f * (1.08 + 0.08 * (1 - f))) ** 0.94, 0, 1)
        noise = rng.normal(0, 1.25, size=(h, w, 1))
        image = np.clip(f * 255 + noise, 0, 255).astype(np.uint8)
    return image

def random_view(rng):
    # Start in known open floor cells and reject positions too close to walls.
    candidates = [(x + 0.5, y + 0.5) for y in range(1, WORLD.shape[0]-1)
                  for x in range(1, WORLD.shape[1]-1) if WORLD[y, x] == 0]
    for _ in range(100):
        x, y = candidates[int(rng.integers(0, len(candidates)))]
        if not any(is_wall(x + dx, y + dy) for dx, dy in
                   ((-0.28,0), (0.28,0), (0,-0.28), (0,0.28))):
            return x, y, float(rng.uniform(-math.pi, math.pi))
    return 1.5, 1.5, 0.0
