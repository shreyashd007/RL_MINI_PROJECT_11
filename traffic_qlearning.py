"""
Smart Traffic Signal Control (Indian Traffic Rules)
===================================================
A Reinforcement Learning project that controls a 4-way signalised
junction following Indian conventions:

  * Left-hand traffic (vehicles keep LEFT)
  * 4 directional phases (N, S, E, W get green in turn) - allows
    safe right turns, which is the Indian convention as per IRC:93
  * Amber + all-red clearance between phases (IRC:93-1985)
  * Mixed traffic: car, 2-wheeler, auto-rickshaw, bus, truck
  * Emergency vehicle priority (Motor Vehicles Act 2019, Sec 194E)

Run:
    python traffic_qlearning.py
"""

import numpy as np
import matplotlib.pyplot as plt
import random


# ------------------------------------------------------------------
# Vehicle mix (typical Indian urban junction)
# Source: MoRTH Road Accident Reports + CSE traffic studies
# ------------------------------------------------------------------
VEHICLE_MIX = {
    "two_wheeler"   : 0.45,   # bikes/scooters dominate Indian roads
    "car"           : 0.25,
    "auto_rickshaw" : 0.15,
    "bus"           : 0.05,
    "truck"         : 0.05,
    "cycle"         : 0.05,
}
# PCU = Passenger Car Unit (IRC:106-1990) - normalises vehicle sizes
PCU = {
    "two_wheeler"   : 0.5,
    "car"           : 1.0,
    "auto_rickshaw" : 0.8,
    "bus"           : 3.0,
    "truck"         : 3.0,
    "cycle"         : 0.4,
}
# Direction names following Indian signage (left-hand traffic)
DIR_NAMES = ["North", "South", "East", "West"]


# ------------------------------------------------------------------
# Environment
# ------------------------------------------------------------------
class IndianTrafficEnv:
    """
    4-way signalised junction with 4 directional phases.

    Phases (action space):
        0 -> GREEN for North approach
        1 -> GREEN for South approach
        2 -> GREEN for East  approach
        3 -> GREEN for West  approach

    Between any phase change the controller automatically runs
    AMBER (3 sim-steps) + ALL-RED (1 sim-step) as per IRC:93-1985,
    during which NO vehicles cross. The agent therefore pays an
    implicit cost when it switches phases - it must learn when
    switching is worth it.

    State (discrete):
        bucket of PCU load per approach (Low / Med / High)  -> 3^4 = 81
        x  emergency vehicle present anywhere (0/1)         -> *2
        ----------------------------------------------------------------
        total = 162 states
    """

    N_ROADS = 4
    MAX_QUEUE = 25            # cap visible queue
    PASS_RATE_PCU = 5.0       # PCU that can clear per green sim-step
    AMBER_STEPS = 2           # IRC:93 -> 3-5 s amber (compressed for sim)
    ALL_RED_STEPS = 1         # IRC:93 -> 1-2 s all-red clearance
    EMERGENCY_PROB = 0.005    # ~once every 200 steps
    MIN_GREEN_STEPS = 5       # min green time (IRC:93 minimum 7s)

    # Asymmetric arrival rates (mean PCU arriving per step).
    # Reflects a typical Indian junction where one arterial is busier.
    ARRIVAL_LAMBDA = [2.2, 1.4, 2.6, 1.2]   # N, S, E, W (asymmetric)

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.reset()

    # ---------------- helpers ----------------
    def _bucket(self, pcu):
        if pcu <= 4:    return 0   # Low
        if pcu <= 12:   return 1   # Medium
        return 2                   # High

    def _state_id(self):
        b = [self._bucket(p) for p in self.queue_pcu]
        base81 = b[0]*27 + b[1]*9 + b[2]*3 + b[3]
        emerg  = 1 if any(self.emergency) else 0
        return base81 * 2 + emerg

    def _spawn_vehicle(self):
        types  = list(VEHICLE_MIX.keys())
        probs  = list(VEHICLE_MIX.values())
        idx    = self.rng.choice(len(types), p=probs)
        vtype  = types[idx]
        return vtype, PCU[vtype]

    # ---------------- API ----------------
    def reset(self):
        # vehicle counts per road and PCU load per road
        self.queue_count = [int(self.rng.integers(2, 6)) for _ in range(4)]
        self.queue_pcu   = [c * 1.0 for c in self.queue_count]   # rough init
        self.emergency   = [False, False, False, False]
        self.current_phase = 0          # start with North green
        self.phase_step   = 0           # how long current phase has been on
        self.transition   = None        # None | 'amber' | 'all_red'
        self.transition_left = 0
        self.next_phase   = 0
        self.t = 0
        # logging
        self.total_throughput = 0
        self.emerg_wait_steps = 0
        return self._state_id()

    def _start_transition(self, new_phase):
        self.transition = "amber"
        self.transition_left = self.AMBER_STEPS
        self.next_phase = new_phase

    def _advance_transition(self):
        """Run amber/all-red. No vehicle crosses during transition."""
        self.transition_left -= 1
        if self.transition_left <= 0:
            if self.transition == "amber":
                self.transition = "all_red"
                self.transition_left = self.ALL_RED_STEPS
            else:
                # done -> activate the new green phase
                self.transition = None
                self.current_phase = self.next_phase
                self.phase_step = 0

    def step(self, action):
        """
        action in {0,1,2,3} = which approach should get the next green.

        If action == current_phase -> extend (no transition).
        Otherwise initiate amber+all-red transition (cost paid implicitly).
        Minimum-green and emergency-priority rules are enforced inside.
        """
        # ---- 1. EMERGENCY OVERRIDE (Motor Vehicles Act 2019) ----
        emerg_road = next((r for r, e in enumerate(self.emergency) if e), None)
        if emerg_road is not None:
            action = emerg_road

        # ---- 2. Decide whether to switch phase ----
        if self.transition is None:
            if action != self.current_phase and self.phase_step >= self.MIN_GREEN_STEPS:
                self._start_transition(action)

        # ---- 3. Execute step ----
        crossed_pcu = 0.0
        if self.transition is not None:
            self._advance_transition()      # nobody crosses during amber/red
        else:
            # green for current_phase: clear up to PASS_RATE_PCU PCU
            r = self.current_phase
            available = min(self.PASS_RATE_PCU, self.queue_pcu[r])
            crossed_pcu = available
            self.queue_pcu[r] -= available
            # also reduce vehicle count proportionally
            if self.queue_pcu[r] >= 0 and self.queue_count[r] > 0:
                ratio = available / max(1e-6, available + self.queue_pcu[r])
                cleared = max(1, int(round(self.queue_count[r] * ratio)))
                self.queue_count[r] = max(0, self.queue_count[r] - cleared)
                if emerg_road == r and self.queue_count[r] == 0:
                    self.emergency[r] = False
            self.phase_step += 1
            self.total_throughput += crossed_pcu

        # ---- 4. Arrivals on every road ----
        for r in range(self.N_ROADS):
            n_new = self.rng.poisson(self.ARRIVAL_LAMBDA[r])
            for _ in range(n_new):
                if self.queue_count[r] >= self.MAX_QUEUE: break
                _, pcu = self._spawn_vehicle()
                self.queue_count[r] += 1
                self.queue_pcu[r]   += pcu
            self.queue_pcu[r] = min(self.queue_pcu[r], self.MAX_QUEUE * 3.0)

        # ---- 5. Maybe spawn an emergency vehicle ----
        if not any(self.emergency) and self.rng.random() < self.EMERGENCY_PROB:
            road = int(self.rng.integers(0, 4))
            self.emergency[road] = True

        # ---- 6. Reward ----
        # Minimise total PCU waiting + heavy penalty if emergency vehicle waits
        wait_penalty   = -float(sum(self.queue_pcu))
        emerg_penalty  = -50.0 if any(self.emergency) and self.transition is not None else 0.0
        # small bonus for clearing vehicles
        throughput_bonus = 2.0 * crossed_pcu
        reward = wait_penalty + emerg_penalty + throughput_bonus

        if any(self.emergency):
            self.emerg_wait_steps += 1

        self.t += 1
        done = self.t >= 250
        info = {
            "queue_count": list(self.queue_count),
            "queue_pcu"  : list(self.queue_pcu),
            "phase"      : self.current_phase,
            "transition" : self.transition,
            "emergency"  : list(self.emergency),
            "throughput" : crossed_pcu,
        }
        return self._state_id(), reward, done, info


# ------------------------------------------------------------------
# Q-Learning agent
# ------------------------------------------------------------------
class QLearningAgent:
    def __init__(self, n_states=162, n_actions=4,
                 alpha=0.1, gamma=0.9,
                 eps=1.0, eps_min=0.05, eps_decay=0.995):
        self.Q = np.zeros((n_states, n_actions))
        self.n_actions = n_actions
        self.alpha, self.gamma = alpha, gamma
        self.eps, self.eps_min, self.eps_decay = eps, eps_min, eps_decay

    def act(self, s, greedy=False):
        if (not greedy) and random.random() < self.eps:
            return random.randint(0, self.n_actions - 1)
        return int(np.argmax(self.Q[s]))

    def learn(self, s, a, r, s2):
        td = r + self.gamma * np.max(self.Q[s2])
        self.Q[s, a] += self.alpha * (td - self.Q[s, a])

    def decay(self):
        self.eps = max(self.eps_min, self.eps * self.eps_decay)


# ------------------------------------------------------------------
# Training & evaluation
# ------------------------------------------------------------------
def train(episodes=600, seed=0, verbose=True):
    env = IndianTrafficEnv(seed=seed)
    agent = QLearningAgent()
    ep_rewards, ep_wait, ep_throughput = [], [], []

    for ep in range(episodes):
        s = env.reset()
        total_r = total_w = 0.0
        done = False
        steps = 0
        while not done:
            a = agent.act(s)
            s2, r, done, info = env.step(a)
            agent.learn(s, a, r, s2)
            s = s2
            total_r += r
            total_w += sum(info["queue_pcu"])
            steps += 1
        agent.decay()
        ep_rewards.append(total_r)
        ep_wait.append(total_w / steps)
        ep_throughput.append(env.total_throughput)
        if verbose and (ep + 1) % 100 == 0:
            print(f"Episode {ep+1:4d} | reward={total_r:9.1f} | "
                  f"avg PCU wait={ep_wait[-1]:5.2f} | eps={agent.eps:.3f}")
    return agent, ep_rewards, ep_wait, ep_throughput


def run_fixed(cycle=15, episodes=100, seed=1):
    """Indian fixed-time controller: equal green to all 4 approaches."""
    env = IndianTrafficEnv(seed=seed)
    waits, thru = [], []
    for _ in range(episodes):
        env.reset(); total = 0
        for t in range(250):
            phase = (t // cycle) % 4
            _, _, _, info = env.step(phase)
            total += sum(info["queue_pcu"])
        waits.append(total / 250); thru.append(env.total_throughput)
    return waits, thru


def run_agent(agent, episodes=100, seed=2):
    env = IndianTrafficEnv(seed=seed)
    waits, thru = [], []
    for _ in range(episodes):
        s = env.reset(); total = 0
        for _ in range(250):
            a = agent.act(s, greedy=True)
            s, _, _, info = env.step(a)
            total += sum(info["queue_pcu"])
        waits.append(total / 250); thru.append(env.total_throughput)
    return waits, thru


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
if __name__ == "__main__":
    random.seed(0); np.random.seed(0)

    print("Training Q-Learning agent on Indian traffic environment ...\n")
    agent, rewards, waits, thru = train(episodes=600)

    print("\nEvaluating ...")
    fixed_w, fixed_t = run_fixed()
    rl_w,    rl_t    = run_agent(agent)

    imp_w = 100 * (np.mean(fixed_w) - np.mean(rl_w)) / np.mean(fixed_w)
    imp_t = 100 * (np.mean(rl_t)    - np.mean(fixed_t)) / np.mean(fixed_t)
    print(f"\n  Fixed-time  : avg PCU waiting = {np.mean(fixed_w):6.2f} | "
          f"throughput = {np.mean(fixed_t):6.1f} PCU")
    print(f"  Q-Learning  : avg PCU waiting = {np.mean(rl_w):6.2f} | "
          f"throughput = {np.mean(rl_t):6.1f} PCU")
    print(f"  --> Waiting reduced by {imp_w:.1f}%, throughput +{imp_t:.1f}%")

    # ---- plots ----
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    axes[0,0].plot(rewards, color="#2563eb", lw=1)
    axes[0,0].set_title("Reward per Episode (training)")
    axes[0,0].set_xlabel("Episode"); axes[0,0].set_ylabel("Reward")
    axes[0,0].grid(alpha=.3)

    axes[0,1].plot(waits, color="#dc2626", lw=1)
    axes[0,1].set_title("Average PCU Waiting per Step")
    axes[0,1].set_xlabel("Episode"); axes[0,1].set_ylabel("PCU")
    axes[0,1].grid(alpha=.3)

    axes[1,0].bar(["Fixed-time\n(IRC default)", "RL Agent"],
                  [np.mean(fixed_w), np.mean(rl_w)],
                  color=["#94a3b8", "#16a34a"])
    axes[1,0].set_title("Avg Waiting (lower = better)")
    axes[1,0].set_ylabel("PCU")
    for i, v in enumerate([np.mean(fixed_w), np.mean(rl_w)]):
        axes[1,0].text(i, v + 0.5, f"{v:.1f}", ha="center", fontweight="bold")

    axes[1,1].bar(["Fixed-time", "RL Agent"],
                  [np.mean(fixed_t), np.mean(rl_t)],
                  color=["#94a3b8", "#f97316"])
    axes[1,1].set_title("Throughput (higher = better)")
    axes[1,1].set_ylabel("PCU cleared / episode")
    for i, v in enumerate([np.mean(fixed_t), np.mean(rl_t)]):
        axes[1,1].text(i, v + 5, f"{v:.0f}", ha="center", fontweight="bold")

    plt.suptitle("Smart Traffic Signal Control - Indian Traffic Rules",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("training_results.png", dpi=130)
    print("\nSaved: training_results.png")
    plt.show()
