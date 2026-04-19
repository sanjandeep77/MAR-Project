import numpy as np

ROWS, COLS = 22, 28
CELL_SIZE  = 34
SENSOR_RANGE = 4

# Grid: 0 = free, 1 = static wall, 2 = dynamic obstacle
GRID = np.zeros((ROWS, COLS), dtype=np.int8)

# Outer border walls
GRID[0, :]  = 1
GRID[-1, :] = 1
GRID[:, 0]  = 1
GRID[:, -1] = 1

# ── Room 1 (top-left) ─────────────────────────
GRID[2, 2:9]  = 1
GRID[2:7, 2]  = 1
GRID[2:7, 8]  = 1
GRID[6, 2:9]  = 1
GRID[6, 5]    = 0   # doorway

# ── Room 2 (top-right) ────────────────────────
GRID[2, 14:22]  = 1
GRID[2:7, 14]   = 1
GRID[2:7, 21]   = 1
GRID[6, 14:22]  = 1
GRID[6, 18]     = 0  # doorway

# ── Horizontal corridor wall ───────────────────
GRID[11, 3:25]  = 1
GRID[11, 10]    = 0  # gap 1
GRID[11, 17]    = 0  # gap 2

# ── Vertical wall (right section) ─────────────
GRID[12:19, 20] = 1
GRID[15, 20]    = 0  # doorway

# ── Extra pillars / obstacles ─────────────────
GRID[14:17, 5]  = 1
GRID[14:17, 12] = 1
GRID[8:10, 18]  = 1

# ── Speed map ─────────────────────────────────
# Values: speed multiplier 0.0–1.0
# 1.0 = full speed, 0.4 = very slow (narrow/near-wall zone)
SPEED_MAP = np.ones((ROWS, COLS), dtype=np.float32)

# Slow zone: near all static walls (1 cell padding)
from scipy.ndimage import binary_dilation
wall_mask = (GRID == 1)
near_wall  = binary_dilation(wall_mask, iterations=1) & ~wall_mask
near_wall2 = binary_dilation(wall_mask, iterations=2) & ~wall_mask & ~near_wall

SPEED_MAP[near_wall]  = 0.45
SPEED_MAP[near_wall2] = 0.70

# Extra slow zones: inside rooms (cramped)
SPEED_MAP[3:6, 3:8]   = np.minimum(SPEED_MAP[3:6, 3:8],   0.50)
SPEED_MAP[3:6, 15:21] = np.minimum(SPEED_MAP[3:6, 15:21], 0.50)

# Fast lane: open corridor below wall
SPEED_MAP[12:14, 4:10]  = np.minimum(SPEED_MAP[12:14, 4:10],  1.0)
SPEED_MAP[12:14, 18:24] = np.minimum(SPEED_MAP[12:14, 18:24], 1.0)

# Walls themselves get 0 (irrelevant but clean)
SPEED_MAP[GRID == 1] = 0.0
