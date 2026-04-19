# AMR Navigation: Time-Optimal vs Distance-Optimal Path Planning

A Python + Pygame simulation of an AMR (Autonomous Mobile Robot) navigating a 2D grid map using dual-mode A* path planning.

The project compares:
- Distance-optimal routing (shortest geometric path)
- Time-optimal routing (fastest path based on local speed zones)

## Project Structure

- `main.py`: Pygame simulation loop, UI, controls, sensing, replanning, rendering
- `astar.py`: A* implementation for distance/time modes and path metrics
- `map_config.py`: Grid layout, static obstacles, sensor range, and speed map

## Features

- 8-directional A* path planning
- Dual objective modes:
  - `distance`: minimizes path length
  - `time`: minimizes travel time using `SPEED_MAP`
- Dynamic obstacle insertion during runtime
- Local sensor-based obstacle detection
- Automatic replanning when route becomes blocked
- Optional speed heatmap overlay
- Right-side live metrics panel

## Controls

- Left click: place robot, then goal
- Right click: toggle dynamic obstacle (triggers replan)
- `T`: switch to Time-Optimal mode
- `D`: switch to Distance-Optimal mode
- `H`: toggle speed-zone heatmap overlay
- `R`: full reset
- `ESC`: quit

## Requirements

- Python 3.9+
- `pygame`
- `numpy`
- `scipy`

Install dependencies:

```bash
pip install pygame numpy scipy
```

## Run

From the project folder:

```bash
python main.py
```

## Notes

- Grid cells:
  - `0` = free space
  - `1` = static wall
  - `2` = dynamic obstacle
- In time-optimal mode, edge cost is computed as:
  - `distance / average_cell_speed`
- Near-wall regions are slower due to dilated wall masks in `map_config.py`.

## Academic Context

- Course: UE23CS343BB7
- Institution: PES University
