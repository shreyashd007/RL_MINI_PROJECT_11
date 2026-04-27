"""
Live animated visualization of the trained agent controlling
an Indian 4-way junction.

  * Left-hand traffic (vehicles approach on the LEFT side of each road)
  * IRC-style vertical signal heads (Red over Amber over Green)
  * Mixed Indian vehicle types - cars, 2-wheelers, autos, buses, trucks
  * Ambulance (emergency) shown in white with red cross when active
  * 4 directional phases + amber + all-red transitions

Run:  python simulate_visual.py
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
import random

from traffic_qlearning import (IndianTrafficEnv, train,
                               VEHICLE_MIX, PCU)

# ------------------------------------------------------------------
# 1. Train (or quickly retrain) the agent
# ------------------------------------------------------------------
print("Training agent on Indian junction (~15 s) ...")
random.seed(0); np.random.seed(0)
agent, _, _, _ = train(episodes=400, verbose=False)
print("Done. Launching live simulation. Close the window to exit.\n")


# ------------------------------------------------------------------
# 2. Drawing
# ------------------------------------------------------------------
# Approach direction unit vector (queue stacks AWAY from centre).
# In India vehicles drive on the LEFT, so the inbound lane on each
# road is the LEFT half when facing the junction.
APPROACH = {
    0: dict(out_dir=(0,  1), lane_offset=( 0.9, 0)),  # North in -> stacks up,    left lane = +x
    1: dict(out_dir=(0, -1), lane_offset=(-0.9, 0)),  # South in -> stacks down,  left lane = -x
    2: dict(out_dir=(1,  0), lane_offset=(0,  -0.9)), # East  in -> stacks right, left lane = -y
    3: dict(out_dir=(-1, 0), lane_offset=(0,   0.9)), # West  in -> stacks left,  left lane = +y
}

VEHICLE_STYLE = {
    "two_wheeler"   : dict(color="#f59e0b", size=(0.6, 0.6), label="2W"),
    "car"           : dict(color="#2563eb", size=(0.9, 1.4), label="Car"),
    "auto_rickshaw" : dict(color="#facc15", size=(0.8, 1.0), label="Auto"),
    "bus"           : dict(color="#16a34a", size=(1.0, 2.0), label="Bus"),
    "truck"         : dict(color="#7c2d12", size=(1.0, 2.2), label="Truck"),
    "cycle"         : dict(color="#a855f7", size=(0.4, 0.7), label="Cyc"),
}


def sample_vehicle_types(n, rng):
    types = list(VEHICLE_MIX.keys())
    probs = list(VEHICLE_MIX.values())
    return [types[i] for i in rng.choice(len(types), size=n, p=probs)]


def draw_junction(ax):
    ax.set_xlim(-13, 13); ax.set_ylim(-13, 13)
    ax.set_aspect("equal"); ax.axis("off")
    # grass / footpath
    ax.add_patch(patches.Rectangle((-13, -13), 26, 26,
                                   facecolor="#d1fae5", zorder=0))
    # asphalt - 4 lane road (2 each direction)
    ax.add_patch(patches.Rectangle((-2.4, -13), 4.8, 26,
                                   facecolor="#374151", zorder=1))
    ax.add_patch(patches.Rectangle((-13, -2.4), 26, 4.8,
                                   facecolor="#374151", zorder=1))
    # centre yellow line
    for y in range(-12, 13, 2):
        if -2 < y < 2: continue
        ax.plot([0, 0], [y, y + 1.2], color="#fde047", lw=1.4, zorder=2)
    for x in range(-12, 13, 2):
        if -2 < x < 2: continue
        ax.plot([x, x + 1.2], [0, 0], color="#fde047", lw=1.4, zorder=2)
    # zebra crossings (white stripes near intersection)
    for d in (-3.4, 3.0):
        for s in np.arange(-2.2, 2.4, 0.5):
            ax.add_patch(patches.Rectangle((s, d), 0.3, 0.4,
                                           facecolor="white", zorder=3))
            ax.add_patch(patches.Rectangle((d, s), 0.4, 0.3,
                                           facecolor="white", zorder=3))
    # intersection box
    ax.add_patch(patches.Rectangle((-2.4, -2.4), 4.8, 4.8,
                                   facecolor="#1f2937", zorder=2))
    # direction labels
    for road, (xy, label) in enumerate([
        ((0, 12),  "N"), ((0, -12), "S"),
        ((12, 0),  "E"), ((-12, 0), "W")]):
        ax.text(*xy, label, ha="center", va="center",
                fontsize=16, fontweight="bold", color="#1e293b",
                bbox=dict(boxstyle="circle", fc="white", ec="black"),
                zorder=10)


def draw_signal(ax, x, y, state, label):
    """
    IRC-style vertical signal head: Red on top, Amber middle, Green bottom.
    state in {'red','amber','green'}.
    """
    # housing
    ax.add_patch(patches.FancyBboxPatch((x-0.55, y-1.7), 1.1, 3.4,
                  boxstyle="round,pad=0.05",
                  facecolor="#0f172a", edgecolor="black", lw=1, zorder=5))
    colors = {"red":"#ef4444", "amber":"#f59e0b", "green":"#22c55e"}
    off = "#3f3f46"
    ax.add_patch(patches.Circle((x, y+1.0), 0.35,
                                fc=colors["red"]   if state=="red"   else off,
                                ec="black", lw=0.7, zorder=6))
    ax.add_patch(patches.Circle((x, y),     0.35,
                                fc=colors["amber"] if state=="amber" else off,
                                ec="black", lw=0.7, zorder=6))
    ax.add_patch(patches.Circle((x, y-1.0), 0.35,
                                fc=colors["green"] if state=="green" else off,
                                ec="black", lw=0.7, zorder=6))
    ax.text(x, y-2.2, label, ha="center", fontsize=8.5,
            fontweight="bold", color="#1e293b", zorder=6)


def draw_all_signals(ax, env):
    """One signal head per approach, located just before the stop-line."""
    states = ["red"] * 4
    if env.transition == "amber":
        states[env.current_phase] = "amber"
    elif env.transition == "all_red":
        pass   # all red
    else:
        states[env.current_phase] = "green"
    # positions (slightly offset from intersection on the LEFT side
    # of approaching driver, since traffic is left-handed in India)
    positions = {
        0: ( 3.5,  3.5, "N"),    # North approach signal
        1: (-3.5, -3.5, "S"),
        2: ( 3.5, -3.5, "E"),
        3: (-3.5,  3.5, "W"),
    }
    for r, (x, y, name) in positions.items():
        draw_signal(ax, x, y, states[r], name)


def draw_vehicles(ax, env, vehicle_cache):
    """
    Draw queued vehicles per road. Vehicles are stored per-road in
    `vehicle_cache` so they keep their type/colour between frames.
    """
    rng = np.random.default_rng(env.t)
    for road in range(4):
        n = env.queue_count[road]
        cache = vehicle_cache[road]
        # adjust cache length to n
        if len(cache) < n:
            cache.extend(sample_vehicle_types(n - len(cache), rng))
        elif len(cache) > n:
            del cache[n:]   # vehicles cleared from FRONT (we pop later)

        out_dx, out_dy = APPROACH[road]["out_dir"]
        lane_dx, lane_dy = APPROACH[road]["lane_offset"]

        n_show = min(n, 8)
        for i, vtype in enumerate(cache[:n_show]):
            style = VEHICLE_STYLE[vtype]
            offset = 3.0 + i * 1.4
            cx = out_dx * offset + lane_dx
            cy = out_dy * offset + lane_dy
            w, h = style["size"]
            # rotate dimensions to match road orientation
            if out_dx != 0:
                w, h = h, w
            # emergency override -> draw white ambulance with red cross
            is_emerg = env.emergency[road] and i == 0
            face = "white" if is_emerg else style["color"]
            ax.add_patch(patches.FancyBboxPatch(
                (cx - w/2, cy - h/2), w, h,
                boxstyle="round,pad=0.03",
                facecolor=face, edgecolor="black", lw=0.7, zorder=4))
            if is_emerg:
                ax.plot([cx-0.25, cx+0.25], [cy, cy],
                        color="red", lw=2.5, zorder=5)
                ax.plot([cx, cx], [cy-0.25, cy+0.25],
                        color="red", lw=2.5, zorder=5)
                ax.text(cx, cy + h/2 + 0.4, "AMBULANCE",
                        ha="center", fontsize=7, fontweight="bold",
                        color="red", zorder=6)
        if n > n_show:
            offset = 3.0 + n_show * 1.4
            cx = out_dx * offset + lane_dx
            cy = out_dy * offset + lane_dy
            ax.text(cx, cy, f"+{n - n_show}",
                    ha="center", va="center", fontsize=8,
                    fontweight="bold", color="white",
                    bbox=dict(boxstyle="round", fc="#1f2937", ec="none"),
                    zorder=6)


# ------------------------------------------------------------------
# 3. Animation driver
# ------------------------------------------------------------------
env = IndianTrafficEnv(seed=7)
state = env.reset()
vehicle_cache = [[], [], [], []]   # per-road list of vehicle types
history_wait = []

fig = plt.figure(figsize=(13, 6.5))
ax_road  = fig.add_subplot(1, 2, 1)
ax_chart = fig.add_subplot(1, 2, 2)


def update(frame):
    global state
    ax_road.clear(); ax_chart.clear()

    # --- step ---
    a = agent.act(state, greedy=True)
    state, _, done, info = env.step(a)
    if done:
        state = env.reset()

    history_wait.append(sum(info["queue_pcu"]))

    # --- left panel: junction ---
    draw_junction(ax_road)
    draw_all_signals(ax_road, env)
    draw_vehicles(ax_road, env, vehicle_cache)

    phase_name = ["North", "South", "East", "West"][env.current_phase]
    if env.transition == "amber":
        status = "AMBER (slow down)"
    elif env.transition == "all_red":
        status = "ALL-RED clearance"
    else:
        status = f"GREEN: {phase_name}"
    emerg_txt = "  AMBULANCE PRIORITY!" if any(env.emergency) else ""
    ax_road.set_title(
        f"Step {env.t}    |    {status}{emerg_txt}\n"
        f"Queues  N:{env.queue_count[0]}  S:{env.queue_count[1]}  "
        f"E:{env.queue_count[2]}  W:{env.queue_count[3]}    "
        f"Total PCU waiting: {sum(env.queue_pcu):.1f}",
        fontsize=11)

    # --- right panel: live chart ---
    show = history_wait[-120:]
    ax_chart.plot(show, color="#dc2626", lw=2)
    ax_chart.fill_between(range(len(show)), show, alpha=0.2, color="#dc2626")
    ax_chart.set_title("Total PCU Waiting (live, last 120 steps)")
    ax_chart.set_xlabel("Step"); ax_chart.set_ylabel("PCU")
    ax_chart.set_ylim(0, max(30, max(show) + 5))
    ax_chart.grid(alpha=.3)

    return []


ani = FuncAnimation(fig, update, frames=600, interval=350, repeat=True)
plt.tight_layout()
plt.show()
