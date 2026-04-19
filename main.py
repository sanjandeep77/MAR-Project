"""
AMR Navigation — Time-Optimal vs Distance-Optimal Path Planning
UE23CS343BB7 | PES University

Controls:
  Left-click  : place robot, then goal
  Right-click : toggle dynamic obstacle (triggers replan)
  T           : switch to Time-Optimal mode
  D           : switch to Distance-Optimal mode
  H           : toggle speed-zone heatmap overlay
  R           : full reset
  ESC         : quit
"""

import sys
import math
import time
import pygame
import numpy as np

from map_config import GRID, ROWS, COLS, CELL_SIZE, SENSOR_RANGE, SPEED_MAP
from astar import astar, path_length, path_time

# ── Window layout ────────────────────────────────────────────────────────────
PANEL_W   = 260          # right-side metrics panel
WIN_W     = COLS * CELL_SIZE + PANEL_W
WIN_H     = ROWS * CELL_SIZE + 54
GRID_W    = COLS * CELL_SIZE
GRID_H    = ROWS * CELL_SIZE

# ── Palette ──────────────────────────────────────────────────────────────────
C_BG         = (18,  20,  28)
C_FREE       = (30,  33,  44)
C_WALL       = (12,  13,  18)
C_DYN        = (180, 55,  55)
C_GRID       = (42,  45,  58)

# Paths
C_DIST_PATH  = (80,  170, 255)    # blue  — distance-optimal
C_TIME_PATH  = (80,  220, 130)    # green — time-optimal

# Robot
C_ROBOT      = (60,  140, 255)
C_ROBOT_RIM  = (200, 220, 255)
C_ROBOT_D    = (255, 255, 255)    # direction dot

# Goal
C_GOAL       = (255, 195, 50)

# Sensor
C_SENSOR_F   = (80,  160, 240, 25)
C_SENSOR_R   = (80,  160, 240, 100)

# Detected obstacles
C_DETECTED   = (240, 110, 50)

# Status bar
C_STATUS_BG  = (12,  13,  18)

# Panel
C_PANEL_BG   = (22,  25,  36)
C_PANEL_LINE = (45,  50,  68)
C_TXT_HEAD   = (180, 190, 210)
C_TXT_VAL    = (240, 245, 255)
C_TXT_DIM    = (100, 110, 135)
C_REPLAN_FL  = (240, 200, 40)
C_OK         = (80,  220, 130)
C_ERR        = (220, 70,  60)
C_MODE_D     = (80,  170, 255)
C_MODE_T     = (80,  220, 130)

# Heatmap (slow=red → fast=green)
HEAT_SLOW  = np.array([200, 60,  50],  dtype=np.float32)
HEAT_MID   = np.array([220, 180, 50],  dtype=np.float32)
HEAT_FAST  = np.array([60,  200, 100], dtype=np.float32)


# ── Helpers ──────────────────────────────────────────────────────────────────

def lerp_color(c1, c2, t):
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def heat_color(v):
    """Map speed 0→1 to red→yellow→green."""
    if v < 0.5:
        return lerp_color(HEAT_SLOW, HEAT_MID, v * 2)
    else:
        return lerp_color(HEAT_MID, HEAT_FAST, (v - 0.5) * 2)


def build_heatmap_surface():
    surf = pygame.Surface((GRID_W, GRID_H), pygame.SRCALPHA)
    for r in range(ROWS):
        for c in range(COLS):
            if GRID[r, c] >= 1:
                continue
            v = float(SPEED_MAP[r, c])
            col = heat_color(v) + (80,)   # alpha 80/255
            rect = pygame.Rect(c * CELL_SIZE, r * CELL_SIZE,
                               CELL_SIZE, CELL_SIZE)
            pygame.draw.rect(surf, col, rect)
    return surf


def sensor_readings(live_grid, robot_r, robot_c):
    detected = []
    cr, cc = int(round(robot_r)), int(round(robot_c))
    for angle_deg in range(0, 360, 18):
        angle = math.radians(angle_deg)
        for step in range(1, SENSOR_RANGE + 1):
            nr = cr + int(round(step * math.sin(angle)))
            nc = cc + int(round(step * math.cos(angle)))
            if 0 <= nr < ROWS and 0 <= nc < COLS:
                if live_grid[nr, nc] >= 1:
                    detected.append((nr, nc))
                    break
    return list(set(detected))


def path_blocked(path, live_grid, lookahead=6):
    for r, c in path[:lookahead]:
        if live_grid[r, c] >= 1:
            return True
    return False


def snap_free(live_grid, r, c):
    if live_grid[r, c] == 0:
        return (r, c)
    for dist in range(1, 6):
        for dr in range(-dist, dist + 1):
            for dc in range(-dist, dist + 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < ROWS and 0 <= nc < COLS and live_grid[nr, nc] == 0:
                    return (nr, nc)
    return (r, c)


def do_replan(robot, live_grid, goal, mode):
    sr, sc = snap_free(live_grid,
                       int(round(robot.r)),
                       int(round(robot.c)))
    robot.r, robot.c = float(sr), float(sc)
    path, cost = astar(live_grid, (sr, sc), goal, SPEED_MAP, mode)
    return path, cost


# ── Robot class ──────────────────────────────────────────────────────────────

class Robot:
    BASE_SPEED = 0.10

    def __init__(self, row, col):
        self.r     = float(row)
        self.c     = float(col)
        self.angle = 0.0

    def current_speed(self, live_grid):
        r = int(round(self.r))
        c = int(round(self.c))
        r = max(0, min(ROWS - 1, r))
        c = max(0, min(COLS - 1, c))
        return self.BASE_SPEED * float(SPEED_MAP[r, c])

    def move_toward(self, tr, tc, live_grid):
        dr  = tr - self.r
        dc  = tc - self.c
        dist = math.sqrt(dr * dr + dc * dc)
        spd = self.current_speed(live_grid)
        spd = max(spd, self.BASE_SPEED * 0.15)   # minimum crawl
        if dist < spd:
            self.r, self.c = float(tr), float(tc)
            return True
        self.angle = math.atan2(dc, dr)
        self.r += spd * dr / dist
        self.c += spd * dc / dist
        return False

    def grid_pos(self):
        return (int(round(self.r)), int(round(self.c)))

    def draw(self, surface):
        cx = int(self.c * CELL_SIZE + CELL_SIZE / 2)
        cy = int(self.r * CELL_SIZE + CELL_SIZE / 2)
        rad = CELL_SIZE // 2 - 3
        pygame.draw.circle(surface, C_ROBOT,     (cx, cy), rad)
        pygame.draw.circle(surface, C_ROBOT_RIM, (cx, cy), rad, 2)
        ex = cx + int((rad - 5) * math.cos(self.angle))
        ey = cy + int((rad - 5) * math.sin(self.angle))
        pygame.draw.circle(surface, C_ROBOT_D, (ex, ey), 3)

    def draw_sensor(self, surface):
        cx = int(self.c * CELL_SIZE + CELL_SIZE / 2)
        cy = int(self.r * CELL_SIZE + CELL_SIZE / 2)
        rp = SENSOR_RANGE * CELL_SIZE
        s  = pygame.Surface((rp * 2, rp * 2), pygame.SRCALPHA)
        pygame.draw.circle(s, (80, 160, 240, 22), (rp, rp), rp)
        pygame.draw.circle(s, (80, 160, 240, 90), (rp, rp), rp, 2)
        surface.blit(s, (cx - rp, cy - rp))


# ── Drawing helpers ──────────────────────────────────────────────────────────

def draw_grid(surface, live_grid, detected):
    for r in range(ROWS):
        for c in range(COLS):
            rect = pygame.Rect(c * CELL_SIZE, r * CELL_SIZE,
                               CELL_SIZE, CELL_SIZE)
            v = live_grid[r, c]
            if v == 2:      col = C_DYN
            elif v >= 1:    col = C_WALL
            else:           col = C_FREE
            pygame.draw.rect(surface, col, rect)
            if (r, c) in detected:
                pygame.draw.rect(surface, C_DETECTED, rect, 3)
            pygame.draw.rect(surface, C_GRID, rect, 1)


def draw_path(surface, path, color, wp_idx=0):
    remaining = path[wp_idx:]
    for i, (r, c) in enumerate(remaining):
        alpha = max(50, 230 - i * 7)
        s = pygame.Surface((CELL_SIZE - 12, CELL_SIZE - 12), pygame.SRCALPHA)
        s.fill(color + (alpha,))
        surface.blit(s, (c * CELL_SIZE + 6, r * CELL_SIZE + 6))


def draw_goal(surface, goal):
    r, c = goal
    gx = c * CELL_SIZE + CELL_SIZE // 2
    gy = r * CELL_SIZE + CELL_SIZE // 2
    size = CELL_SIZE // 2 - 2
    rect = pygame.Rect(c * CELL_SIZE + 3, r * CELL_SIZE + 3,
                       CELL_SIZE - 6, CELL_SIZE - 6)
    pygame.draw.rect(surface, C_GOAL, rect, border_radius=4)
    pygame.draw.line(surface, C_BG, (gx - 6, gy), (gx + 6, gy), 3)
    pygame.draw.line(surface, C_BG, (gx, gy - 6), (gx, gy + 6), 3)


def draw_status(surface, font_sm, text, color, mode):
    bar = pygame.Rect(0, GRID_H, GRID_W, 54)
    pygame.draw.rect(surface, C_STATUS_BG, bar)
    lbl = font_sm.render(text, True, color)
    surface.blit(lbl, (10, GRID_H + 8))
    mc  = C_MODE_T if mode == "time" else C_MODE_D
    mlbl = font_sm.render(f"Mode: {'TIME-OPTIMAL' if mode=='time' else 'DIST-OPTIMAL'}  [T/D]",
                           True, mc)
    surface.blit(mlbl, (10, GRID_H + 30))
    hint = font_sm.render("R=reset  H=heatmap  Right-click=obstacle", True, C_TXT_DIM)
    surface.blit(hint, (GRID_W - hint.get_width() - 10, GRID_H + 8))


def draw_panel(surface, font_h, font_b, font_sm, state):
    px = GRID_W
    rect = pygame.Rect(px, 0, PANEL_W, WIN_H)
    pygame.draw.rect(surface, C_PANEL_BG, rect)
    pygame.draw.line(surface, C_PANEL_LINE, (px, 0), (px, WIN_H), 2)

    y = 18
    def row(label, val, vc=C_TXT_VAL):
        nonlocal y
        surface.blit(font_sm.render(label, True, C_TXT_DIM), (px + 16, y))
        surface.blit(font_b.render(val,   True, vc),          (px + 16, y + 18))
        y += 46

    def divider():
        nonlocal y
        pygame.draw.line(surface, C_PANEL_LINE, (px + 10, y), (px + PANEL_W - 10, y), 1)
        y += 14

    # Title
    t = font_h.render("METRICS", True, C_TXT_HEAD)
    surface.blit(t, (px + PANEL_W // 2 - t.get_width() // 2, y))
    y += 36
    divider()

    mc = C_MODE_T if state['mode'] == 'time' else C_MODE_D
    row("PLANNING MODE", "TIME-OPT" if state['mode'] == 'time' else "DIST-OPT", mc)
    divider()

    row("PATH LENGTH", f"{state['dist_len']:.2f} cells" if state['dist_len'] else "—")
    row("EST. TIME", f"{state['dist_time']:.2f} s" if state['dist_time'] else "—")
    divider()

    row("REPLANS", str(state['replans']))
    row("ELAPSED", f"{state['elapsed']:.1f} s")
    divider()

    # Comparison block
    t2 = font_sm.render("COMPARE (same goal)", True, C_TXT_HEAD)
    surface.blit(t2, (px + 16, y)); y += 22

    def cmp_row(label, dval, tval, color):
        nonlocal y
        surface.blit(font_sm.render(label, True, C_TXT_DIM), (px + 16, y)); y += 18
        d_s = font_sm.render(f"D: {dval}", True, C_MODE_D)
        t_s = font_sm.render(f"T: {tval}", True, C_MODE_T)
        surface.blit(d_s, (px + 16,  y))
        surface.blit(t_s, (px + 140, y))
        y += 22

    dl = f"{state['cmp_d_len']:.1f}" if state['cmp_d_len'] is not None else "?"
    tl = f"{state['cmp_t_len']:.1f}" if state['cmp_t_len'] is not None else "?"
    dt = f"{state['cmp_d_time']:.1f}s" if state['cmp_d_time'] is not None else "?"
    tt = f"{state['cmp_t_time']:.1f}s" if state['cmp_t_time'] is not None else "?"

    cmp_row("Length (cells)", dl, tl, C_TXT_VAL)
    cmp_row("Travel time (s)", dt, tt, C_TXT_VAL)
    y += 6

    # Verdict
    if state['cmp_d_time'] is not None and state['cmp_t_time'] is not None:
        save = state['cmp_d_time'] - state['cmp_t_time']
        extra = state['cmp_t_len'] - state['cmp_d_len'] if state['cmp_t_len'] else 0
        divider()
        v1 = font_sm.render("Time-opt saves:", True, C_TXT_DIM)
        v2 = font_b.render(f"{save:+.2f} s", True, C_OK if save > 0 else C_ERR)
        v3 = font_sm.render("But travels:", True, C_TXT_DIM)
        v4 = font_b.render(f"{extra:+.2f} cells", True, C_ERR if extra > 0 else C_OK)
        surface.blit(v1, (px + 16, y)); y += 20
        surface.blit(v2, (px + 16, y)); y += 30
        surface.blit(v3, (px + 16, y)); y += 20
        surface.blit(v4, (px + 16, y)); y += 30

    divider()
    # Speed legend
    t3 = font_sm.render("SPEED ZONES  [H]", True, C_TXT_HEAD)
    surface.blit(t3, (px + 16, y)); y += 22
    for label, spd in [("Slow (0.4–0.5x)", 0.3), ("Medium (0.7x)", 0.65), ("Fast (1.0x)", 1.0)]:
        col = heat_color(spd)
        pygame.draw.rect(surface, col, (px + 16, y + 2, 14, 14))
        surface.blit(font_sm.render(label, True, C_TXT_DIM), (px + 36, y))
        y += 22


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("AMR Navigation — Time-Optimal vs Distance-Optimal | UE23CS343BB7")
    clock  = pygame.time.Clock()

    font_h  = pygame.font.SysFont("Consolas", 15, bold=True)
    font_b  = pygame.font.SysFont("Consolas", 14, bold=True)
    font_sm = pygame.font.SysFont("Consolas", 13)

    heat_surf   = build_heatmap_surface()
    show_heat   = False
    live_grid   = GRID.copy()

    # State
    robot        = None
    goal         = None
    path         = []
    wp_idx       = 0
    phase        = "place_start"   # place_start | place_goal | running | blocked | done
    mode         = "distance"       # "distance" | "time"
    status       = "Click a free cell to place the ROBOT"
    status_c     = C_TXT_VAL
    detected     = set()
    replan_cd    = 0
    replan_flash = 0

    # Metrics
    replans      = 0
    start_time   = None
    elapsed      = 0.0
    cur_len      = None
    cur_time_est = None
    cmp = {"d_len": None, "d_time": None, "t_len": None, "t_time": None}

    def compute_cmp(start_pos, goal_pos):
        p_d, _ = astar(live_grid, start_pos, goal_pos, SPEED_MAP, "distance")
        p_t, _ = astar(live_grid, start_pos, goal_pos, SPEED_MAP, "time")
        cmp["d_len"]  = path_length(p_d) if p_d else None
        cmp["d_time"] = path_time(p_d, SPEED_MAP) if p_d else None
        cmp["t_len"]  = path_length(p_t) if p_t else None
        cmp["t_time"] = path_time(p_t, SPEED_MAP) if p_t else None

    def replan_now():
        nonlocal path, wp_idx, replans, replan_flash, replan_cd, phase, status, status_c
        nonlocal cur_len, cur_time_est
        new_path, _ = do_replan(robot, live_grid, goal, mode)
        if new_path:
            path    = new_path
            wp_idx  = 0
            replans += 1
            replan_flash = 35
            replan_cd    = 50
            cur_len      = path_length(path)
            cur_time_est = path_time(path, SPEED_MAP)
            status   = f"Replanned #{replans} — {len(path)} steps"
            status_c = C_REPLAN_FL
        else:
            phase    = "blocked"
            status   = "No path! Right-click to remove an obstacle"
            status_c = C_ERR

    # ── Event loop ──────────────────────────────────────────────────────────
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit(); sys.exit()

                if event.key == pygame.K_r:
                    live_grid    = GRID.copy()
                    robot = goal = None
                    path  = [];  wp_idx = 0
                    phase = "place_start"
                    status = "Click a free cell to place the ROBOT"
                    status_c = C_TXT_VAL
                    detected = set()
                    replans = 0;  replan_cd = 0;  replan_flash = 0
                    start_time = None;  elapsed = 0.0
                    cur_len = cur_time_est = None
                    cmp = {k: None for k in cmp}

                if event.key == pygame.K_h:
                    show_heat = not show_heat

                if event.key in (pygame.K_t, pygame.K_d):
                    new_mode = "time" if event.key == pygame.K_t else "distance"
                    if new_mode != mode:
                        mode = new_mode
                        if phase == "running" and goal:
                            replan_now()

            # Left click
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                if mx >= GRID_W or my >= GRID_H:
                    continue
                cc = mx // CELL_SIZE
                cr = my // CELL_SIZE
                if not (0 <= cr < ROWS and 0 <= cc < COLS): continue
                if live_grid[cr, cc] != 0:
                    status = "Blocked cell — pick a free one"; continue

                if phase == "place_start":
                    robot    = Robot(cr, cc)
                    phase    = "place_goal"
                    status   = "Now click to place the GOAL"
                    status_c = C_TXT_VAL

                elif phase == "place_goal":
                    goal = (cr, cc)
                    path, _ = astar(live_grid, robot.grid_pos(), goal, SPEED_MAP, mode)
                    wp_idx  = 0
                    if path:
                        phase        = "running"
                        start_time   = time.time()
                        cur_len      = path_length(path)
                        cur_time_est = path_time(path, SPEED_MAP)
                        replans      = 0
                        replan_cd    = 0
                        compute_cmp(robot.grid_pos(), goal)
                        status   = f"Path found — {len(path)} steps  ({mode.upper()} mode)"
                        status_c = C_TXT_VAL
                    else:
                        goal     = None
                        status   = "No path to that cell — try another"
                        status_c = C_ERR

            # Right click — place / remove dynamic obstacle
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
                mx, my = event.pos
                if mx >= GRID_W or my >= GRID_H: continue
                cc = mx // CELL_SIZE
                cr = my // CELL_SIZE
                if not (0 <= cr < ROWS and 0 <= cc < COLS): continue
                if GRID[cr, cc] == 1: continue
                if goal and (cr, cc) == goal: continue
                if robot and robot.grid_pos() == (cr, cc): continue

                live_grid[cr, cc] = 0 if live_grid[cr, cc] == 2 else 2

                if phase == "running" and goal:
                    replan_cd = 0
                    replan_now()

        # ── Sensor ──────────────────────────────────────────────────────────
        if robot:
            detected = set(sensor_readings(live_grid, robot.r, robot.c))

        # ── Auto-replan ─────────────────────────────────────────────────────
        if phase == "running" and path and robot and replan_cd == 0:
            if path_blocked(path[wp_idx:], live_grid):
                replan_now()

        if replan_cd > 0:
            replan_cd -= 1

        # ── Move robot ──────────────────────────────────────────────────────
        if phase == "running" and robot and path and wp_idx < len(path):
            tr, tc = path[wp_idx]
            if robot.move_toward(tr, tc, live_grid):
                wp_idx += 1
                if wp_idx >= len(path):
                    phase      = "done"
                    elapsed    = time.time() - start_time if start_time else 0
                    status     = f"Goal reached! {replans} replan(s) — {elapsed:.1f}s"
                    status_c   = C_OK
                elif replan_flash == 0:
                    status   = f"Navigating… step {wp_idx}/{len(path)}"
                    status_c = C_TXT_VAL

        if phase == "running" and start_time:
            elapsed = time.time() - start_time

        if replan_flash > 0:
            replan_flash -= 1
            if replan_flash == 0:
                status_c = C_TXT_VAL

        # ── Draw ────────────────────────────────────────────────────────────
        screen.fill(C_BG)

        draw_grid(screen, live_grid, detected)

        if show_heat:
            screen.blit(heat_surf, (0, 0))

        # Draw both paths when both are computed (comparison mode)
        if cmp["d_len"] is not None and cmp["t_len"] is not None and goal:
            p_d, _ = astar(live_grid, robot.grid_pos() if robot else (0,0),
                           goal, SPEED_MAP, "distance")
            p_t, _ = astar(live_grid, robot.grid_pos() if robot else (0,0),
                           goal, SPEED_MAP, "time")
            if mode == "distance":
                if p_t: draw_path(screen, p_t, C_TIME_PATH[:3])    # ghost
                if p_d: draw_path(screen, p_d, C_DIST_PATH[:3], wp_idx)
            else:
                if p_d: draw_path(screen, p_d, C_DIST_PATH[:3])    # ghost
                if p_t: draw_path(screen, p_t, C_TIME_PATH[:3], wp_idx)
        elif path and phase in ("running", "blocked"):
            pc = C_TIME_PATH[:3] if mode == "time" else C_DIST_PATH[:3]
            draw_path(screen, path, pc, wp_idx)

        if goal:
            draw_goal(screen, goal)
        if robot:
            robot.draw_sensor(screen)
            robot.draw(screen)

        # Status bar
        draw_status(screen, font_sm, status, status_c, mode)

        # Metrics panel
        panel_state = {
            "mode":       mode,
            "dist_len":   cur_len,
            "dist_time":  cur_time_est,
            "replans":    replans,
            "elapsed":    elapsed,
            "cmp_d_len":  cmp["d_len"],
            "cmp_d_time": cmp["d_time"],
            "cmp_t_len":  cmp["t_len"],
            "cmp_t_time": cmp["t_time"],
        }
        draw_panel(screen, font_h, font_b, font_sm, panel_state)

        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()
