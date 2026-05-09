# Network Sparsity Unlocks the Scaling Potential of Deep Reinforcement Learning

> **CT-469: Reinforcement Learning — Final Research Assignment**
> Spring 2026 | Final Year AI | ICML 2025 Paper Reproduction

---

## Paper Reference

**Title:** Network Sparsity Unlocks the Scaling Potential of Deep Reinforcement Learning
**Authors:** Guozheng Ma, Lu Li, Zilin Wang, Li Shen, Pierre-Luc Bacon, Dacheng Tao
**Venue:** 42nd International Conference on Machine Learning (ICML 2025)
**arXiv:** [arXiv:2506.17204](https://arxiv.org/abs/2506.17204)

---

## What This Project Does

This repository reproduces the core findings of the above paper using a simplified Actor-Critic framework on the **CartPole-v1** environment.

The paper's central claim is that **static network sparsity** — randomly pruning weights once before training begins and never changing the topology — resolves the "Scaling Paradox" in Deep RL, where larger dense networks often perform *worse* than smaller ones.

We reproduce three key findings:

1. **Dense networks undergo capacity collapse** — their Stable Rank (Srank) decreases over training, meaning neurons learn redundant, low-diversity representations.
2. **Uniform sparsity fails** — aggressively pruning every layer equally destroys critical information pathways (e.g. the 4-input CartPole observation layer).
3. **ER sparse networks stay healthy** — the Erdős-Rényi sparsity kernel distributes pruning intelligently, keeping small layers dense and pruning wide hidden layers heavily. This preserves representational diversity and training stability.

---

## Repository Structure

```
RL_RESEARCH_ASSIGNMENT/
│
├── RL_FINAL_IMPLEMENTATION.ipynb   # Main notebook — all experiments
└── README.md                       # You are here
```

---

## Setup Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/aiman-naseem/RL_RESEARCH_ASSIGNMENT.git
cd RL_RESEARCH_ASSIGNMENT
```

### 2. Install Dependencies

Python 3.8+ is required. Install all dependencies with:

```bash
pip install torch torchvision numpy matplotlib gymnasium
```

Or using a requirements file:

```bash
pip install -r requirements.txt
```

**Dependencies:**

| Package | Version | Purpose |
|---|---|---|
| `torch` | ≥ 2.0 | Neural network implementation |
| `numpy` | ≥ 1.23 | Numerical operations |
| `gymnasium` | ≥ 0.29 | CartPole-v1 environment |
| `matplotlib` | ≥ 3.6 | Training curve plots |

### 3. Run on Google Colab (Recommended)

Click the badge below or upload `RL_FINAL_IMPLEMENTATION.ipynb` directly to [Google Colab](https://colab.research.google.com):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aiman-naseem/RL_RESEARCH_ASSIGNMENT/blob/main/RL_FINAL_IMPLEMENTATION.ipynb)

No GPU is required — all experiments run on CPU in approximately **15–25 minutes**.

---

## How to Reproduce Results

Open `RL_FINAL_IMPLEMENTATION.ipynb` and run all cells **in order from top to bottom**.

The notebook is structured in three experiment sections:

### Experiment 1 — Isolated Sparse Model
Demonstrates the `SparseLinear` layer with static binary masks via `register_buffer`. Verifies that masks remain fixed across training steps.

### Experiment 2 — Big Sparse vs. Big Dense vs. Small Dense
Compares three 1024-hidden-unit configurations using:
- Dormant Neuron Ratio (lower = healthier plasticity)
- Stable Rank / Srank (higher = more diverse representations)
- Simplicity Bias Score
- Gradient Interference

### Experiment 3 — ER Sparse vs. Uniform Sparse vs. Dense Baseline (Core Ablation)
The main result. All three models use 1024 hidden units and 90% sparsity (where applicable). Plots produced:
- **Learning Curves** (Total Reward per Episode)
- **Representational Stability** (Srank over 500 episodes)

---

## Key Components Explained

### `SparseLinear` — Static Binary Mask Layer

```python
class SparseLinear(nn.Module):
    def __init__(self, in_features, out_features, sparsity):
        super().__init__()
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        nn.init.zeros_(self.bias)

        # Sample random binary mask — frozen for entire training
        mask = (torch.rand(out_features, in_features) > sparsity).float()
        self.register_buffer('mask', mask)   # Non-trainable, persists in checkpoints

    def forward(self, x):
        return F.linear(x, self.weight * self.mask, self.bias)
```

The mask is registered as a **buffer** (not a parameter), so:
- It is saved/loaded with the model checkpoint
- It is moved to GPU automatically with `.to(device)`
- It receives **no gradient updates** — topology stays fixed

---

### `calculate_er_sparsities` — Erdős-Rényi Kernel

```python
def calculate_er_sparsities(layer_dims, total_sparsity):
    # ER raw weight for layer l: (n_in + n_out) / (n_in * n_out)
    # Layers with fewer neurons per connection get higher density (less pruning)
    ...
```

The ER kernel assigns **different sparsity levels to each layer** based on their dimensions. The key equation is:

```
p_l  ∝  (n_{l-1} + n_l) / (n_{l-1} × n_l)
```

A global scaling factor `epsilon` is solved so that the total active parameter count matches the target sparsity. This means:
- The **4-input CartPole layer** gets near-zero sparsity (stays dense)
- The **1024×1024 hidden layer** gets heavy pruning (absorbs most of the sparsity budget)

---

### `ERSparseSimBa` — Main Network Architecture

```python
class ERSparseSimBa(nn.Module):
    def __init__(self, obs_dim, hidden_dim, action_dim, total_sparsity=0.9):
        # Computes per-layer ER sparsities
        # Applies ERSparseLinear + LayerNorm + Residual connection (SimBa-style)
```

Architecture mirrors the SimBa design from the paper:
- **ERSparseLinear layers** (ER-distributed static sparsity)
- **LayerNorm** (stabilises training in sparse networks)
- **Residual skip connection** (preserves gradient flow through sparse pathways)

---

## Results Summary

| Model | Srank (Final) | Behaviour |
|---|---|---|
| **ER Sparse (90%)** | ~14 (stable) | Maintains representational diversity |
| **Dense Baseline** | Decreasing | Capacity collapse over training |
| **Uniform Sparse (90%)** | Low / unstable | Input bottleneck destroyed |

These results reproduce the paper's Figure 4 qualitatively on CartPole.

---

## Metrics Tracked

| Metric | What it Measures | Healthy Value |
|---|---|---|
| **Stable Rank (Srank)** | Representational diversity of hidden layer | High and stable |
| **Dormant Neuron Ratio** | Fraction of neurons with near-zero activation | Low |
| **Simplicity Bias** | Whether network uses full capacity or collapses | High |
| **Gradient Interference** | Conflict between gradients from different samples | Low |

---

## Hyperparameters

| Parameter | Value |
|---|---|
| Environment | CartPole-v1 |
| Hidden Units | 1024 |
| Global Sparsity (ER & Uniform) | 90% |
| Optimiser | Adam |
| Learning Rate | 0.001 |
| Training Episodes | 500 |
| Srank Threshold (τ) | 0.01 |
| Dormant Neuron Threshold | 0.01 |

---

## Known Issues / Notes

- Run notebook cells **strictly top-to-bottom** — some classes are redefined in later cells for clarity; running out of order will cause NameError.
- CartPole is intentionally a simple environment. The paper's full results use DeepMind Control Suite tasks requiring GPU. Our reproduction captures the **qualitative pattern**, not the exact numbers.
- If `gymnasium` import fails on Colab, run `!pip install gymnasium` in a cell before the imports.

---

## References

1. Ma et al. (2025). *Network Sparsity Unlocks the Scaling Potential of Deep Reinforcement Learning.* ICML 2025.
2. Lee et al. (2024). *SimBa: Simplicity Bias for Scaling Up Parameters in Deep RL.* arXiv:2410.09754.
3. Mocanu et al. (2018). *Scalable training of ANNs with adaptive sparse connectivity.* Nature Communications.
4. Evci et al. (2020). *Rigging the Lottery: Making All Tickets Winners.* ICML 2020.
5. Sokar et al. (2023). *The Dormant Neuron Phenomenon in Deep RL.* ICML 2023.
6. Kumar et al. (2021). *Implicit Under-Parameterization Inhibits Data-Efficient Deep RL.* ICLR 2021.

---

*CT-469 Reinforcement Learning | Spring 2026 | Final Year AI*
