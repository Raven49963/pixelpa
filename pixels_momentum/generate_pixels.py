"""Generate distinct, four-connected 8x8 masks and a six-mask preview."""
from argparse import ArgumentParser
from collections import deque
from pathlib import Path

import numpy as np

SIZE = 8
ANCHORS = ((3, 0), (4, 0), (3, 7), (4, 7))
PREVIEW_IDS = (0, 119, 239, 359, 479, 599)
HERE = Path(__file__).resolve().parent


def neighbors(row, col):
    for r, c in ((row - 1, col), (row, col - 1), (row, col + 1), (row + 1, col)):
        if 0 <= r < SIZE and 0 <= c < SIZE:
            yield r, c


def has_checkerboard(mask):
    a, b, c, d = mask[:-1, :-1], mask[:-1, 1:], mask[1:, :-1], mask[1:, 1:]
    return bool(np.any((a == d) & (b == c) & (a != b)))


def validate_mask(mask):
    if mask.shape != (SIZE, SIZE) or not np.isin(mask, [0, 1]).all():
        raise ValueError("Expected a binary 8x8 mask")
    if any(not mask[rc] for rc in ANCHORS):
        raise ValueError("Both centered feeds must contact the pixel mask")
    if has_checkerboard(mask):
        raise ValueError("Mask contains a diagonal-only 2x2 checkerboard")
    seen = {ANCHORS[0]}
    queue = deque(seen)
    while queue:
        for rc in neighbors(*queue.popleft()):
            if mask[rc] and rc not in seen:
                seen.add(rc)
                queue.append(rc)
    if len(seen) != np.count_nonzero(mask):
        raise ValueError("Mask contains disconnected copper")


def grow_mask(rng, wanted):
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    row = int(rng.choice([3, 4]))
    for col in range(SIZE - 1):
        mask[row, col] = 1
        new_row = int(np.clip(row + rng.integers(-2, 3), 0, SIZE - 1))
        mask[min(row, new_row):max(row, new_row) + 1, col] = 1
        row = new_row
    mask[min(row, 3):max(row, 4) + 1, -1] = 1
    for rc in ANCHORS:
        mask[rc] = 1
    if has_checkerboard(mask) or np.count_nonzero(mask) > wanted:
        return None
    occupied = set(zip(*np.nonzero(mask)))
    frontier = {rc for pixel in occupied for rc in neighbors(*pixel)} - occupied
    while len(occupied) < wanted:
        eligible = sorted(frontier)
        rng.shuffle(eligible)
        for rc in eligible:
            mask[rc] = 1
            if not has_checkerboard(mask):
                occupied.add(rc)
                frontier.update(set(neighbors(*rc)) - occupied)
                frontier.remove(rc)
                break
            mask[rc] = 0
        else:
            return None
    return mask


def generate(count=600, seed=20261126):
    rng = np.random.default_rng(seed)
    masks, unique = [], set()
    while len(masks) < count:
        wanted = 24 + len(masks) % 26
        mask = grow_mask(rng, wanted)
        if mask is None or mask.tobytes() in unique:
            continue
        validate_mask(mask)
        unique.add(mask.tobytes())
        masks.append(mask)
    return np.stack(masks)


def save_preview(masks, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle

    indices = PREVIEW_IDS if len(masks) == 600 else np.linspace(0, len(masks) - 1, 6, dtype=int)
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5), layout="constrained")
    for ax, i in zip(axes.flat, indices):
        mask = masks[i]
        ax.imshow(mask, origin="lower", cmap=ListedColormap(["#f2f3f5", "#bc672d"]), vmin=0, vmax=1)
        for x in (-1.6, 7.5):
            ax.add_patch(Rectangle((x, 3.18), 1.1, .64, facecolor="#683411", edgecolor="none"))
        ax.set_xlim(-1.7, 8.7)
        ax.set_ylim(-.5, 7.5)
        ax.set_xticks(np.arange(-.5, 8, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 8, 1), minor=True)
        ax.grid(which="minor", color="#ffffff", linewidth=.7)
        ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"px_{i:04d}  |  {int(mask.sum())}/64 copper pixels", fontsize=11)
    fig.savefig(target, dpi=170, facecolor="white")
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    masks = generate(seed=args.seed)
    np.save(args.out / "pixels_plan.npy", masks, allow_pickle=False)
    save_preview(masks, args.out / "pixels_preview.png")
    print(f"{len(masks)} unique masks, shape {masks.shape}, dtype {masks.dtype}")


if __name__ == "__main__":
    main()
