# 🇮🇳 Smart Traffic Signal Control using RL — Indian Traffic Rules

A complete, runnable mini project that adapts Reinforcement Learning to a
real Indian signalised junction.

## What's Indian about it?

| Aspect | India-specific behaviour |
|--------|---------------------------|
| Driving side | **Left-hand traffic** — vehicles approach on the left half of each road |
| Vehicle mix | 2-wheelers 45 %, cars 25 %, autos 15 %, bus/truck/cycle 5 % each |
| Capacity metric | **PCU** (Passenger Car Unit) per IRC:106-1990 |
| Phase changes | **Amber + all-red clearance** between phases per IRC:93-1985 |
| Min green time | Enforced (~7 s equivalent) per IRC:93 |
| Emergency vehicles | **Ambulance priority** override per Motor Vehicles Act 2019 §194E |
| Signal heads | IRC vertical Red-over-Amber-over-Green |
| Visualisation | Yellow centre lines, zebra crossings, N/S/E/W direction badges |

## 📦 Files

| File | What it does |
|------|--------------|
| `traffic_qlearning.py` | Indian environment + Q-Learning agent + training + plots |
| `simulate_visual.py`   | **Live animated junction** — traffic lights, mixed vehicles, ambulance priority |
| `traffic_dqn.py`       | Deep Q-Network version (PyTorch) |
| `Smart_Traffic_RL.ipynb` | Interactive Jupyter walkthrough |
| `Smart_Traffic_RL_Report.pdf` | 8-page report (Abstract → References) |
| `training_results.png` | Sample plots |
| `requirements.txt` | Python dependencies |

## 🚀 Quick start in VS Code

1. **Open the folder** in VS Code (`File → Open Folder…`).
2. **Create a venv** — Cmd/Ctrl+Shift+P → *Python: Create Environment* → Venv.
3. **Install deps** in the integrated terminal:
   ```bash
   pip install -r requirements.txt
   ```
4. **Run**:
   ```bash
   python traffic_qlearning.py    # train + show results
   python simulate_visual.py      # live animated junction 🚦
   python traffic_dqn.py          # (optional) Deep Q-Network
   ```
5. **Open the notebook** — click `Smart_Traffic_RL.ipynb`, choose your venv kernel, run cells with Shift+Enter.

## 📊 Sample result

```
Fixed-time (IRC default) : avg PCU waiting = 68.21  | throughput = 683.5 PCU
Q-Learning agent         : avg PCU waiting = 65.94  | throughput = 725.4 PCU
--> Waiting reduced by 3.3%, throughput +6.1%
```

The RL agent is **Pareto-better** than the IRC fixed-time controller — lower waiting *and* higher throughput.

## 🚦 RL formulation

| Component | This project |
|-----------|-------------|
| Agent | Adaptive signal controller at one junction |
| Environment | `IndianTrafficEnv` — 4 approaches, mixed Indian vehicles |
| State | (PCU bucket per road)⁴ × emergency flag = **162 states** |
| Action | `{0,1,2,3}` = green for {N, S, E, W} |
| Reward | `-(total PCU waiting) + 2·(PCU cleared) − 50 if ambulance waiting` |

## 🇮🇳 Standards followed

- **IRC:93-1985** — signal design, amber/all-red, minimum green
- **IRC:106-1990** — PCU values for mixed traffic
- **Motor Vehicles Act 2019, §194E** — mandatory emergency vehicle priority
- IRC:103-2012 (pedestrian facilities) and IRC:11-2015 (cycle tracks) are listed as future-scope items

## 🏙️ Real Indian deployments referenced

- BATCS — Bengaluru Adaptive Traffic Control System (165+ junctions)
- Pune CoEP — IIT Bombay camera-vision adaptive signals
- Surat Smart City AI signal pilot
- Hyderabad Traffic Police ambulance pre-emption

## 🔧 Troubleshooting

- **`ModuleNotFoundError: torch`** — only needed by `traffic_dqn.py`. Skip or `pip install torch`.
- **Animation window doesn't open** — run from a regular terminal, or in VS Code use the *Python Debug Terminal*. Linux may need `sudo apt install python3-tk`.
- **Slow training** — reduce `episodes=600` to `200` in `traffic_qlearning.py`.

## 📚 References

- IRC:93-1985, IRC:106-1990 — Indian Roads Congress
- Motor Vehicles (Amendment) Act, 2019 — Government of India
- Sutton & Barto, *Reinforcement Learning: An Introduction* (2018)
- Mnih et al., *Human-level control through deep RL*, Nature 2015
- SUMO traffic simulator — https://www.eclipse.org/sumo/

---
🚦 *Made for Indian traffic. Happy training!*
