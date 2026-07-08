# Holographic Function Embedding — Core Idea

## 1. The Problem Statement

A trained large language model implements a function

$$f: \mathcal{V}^* \to \Delta(\mathcal{V})$$

where $\mathcal{V}$ is the token vocabulary and $\Delta(\mathcal{V})$ is
the probability simplex over next tokens. In current transformer
architectures, this function is represented parametrically by a set of
weight matrices $\{W_i\}_{i=1}^N$ totaling $P$ parameters (e.g. $P = 7
\times 10^{10}$ for a 70B model). Inference evaluates $f$ by sequential
matrix multiplications and attention operations over these weights.

**The hardware bottleneck:** Storing and accessing $\{W_i\}$ during
inference demands VRAM proportional to $P$. For $P = 7 \times 10^{10}$
(fp16), this is ~140GB. Consumer GPUs have 2–8GB. The gap is two orders
of magnitude.

**Why compression fails:** Shannon's source coding theorem states that
lossless compression of a source with entropy $H$ requires at least $H$
bits. Trained LLM weights have high empirical entropy (near-incompressible).
Aggressive lossy compression (pruning, quantization, low-rank factorization)
degrades function quality proportionally to information discarded.

**A different question:** Is the *parametric representation* $\{W_i\}$ the
only way to represent $f$? Or can $f$ be represented through an entirely
different mathematical object — one whose storage and evaluation cost is
independent of $P$?

## 2. The Insight

A function can be represented by its **action on a probe space** rather
than by its internal mechanism.

**Physical analogy: Optical holography.**

- An object is illuminated by coherent light.
- The reflected wave interferes with a reference wave on a photographic
  plate.
- The plate stores NOT an image of the object, but an **interference
  pattern**.
- When the developed plate is illuminated by the original reference wave,
  the object's wavefront is **reconstructed in full 3D**.

The holographic plate is small and 2D. It does not contain the object.
Yet it can reproduce the complete optical behavior of the object.

**Mathematical translation:** A function $f$ can be "illuminated" by
probe inputs. Its responses interfere with a reference signal in a
compact space. The interference pattern $\mathcal{H}$ encodes $f$'s
behavior. When queried with a new input (the probe/reference wave),
$\mathcal{H}$ reconstructs $f$'s output through interference dynamics —
NOT by executing $f$'s original parametric mechanism.

## 3. The HFE Framework

### 3.1 Phase Space $\Phi$

We postulate the existence of a **phase space** $\Phi \subset \mathbb{R}^D$
(or $\mathbb{C}^D$) of controlled dimensionality $D$, where:

- $D$ is a design parameter (e.g. $D = 2^{20} \approx 10^6$)
- $D$ is **independent of the original model size $P$**
- $\Phi$ is equipped with geometric structure (metric, connection,
  possibly symplectic form) enabling field propagation

### 3.2 Excitation Map $\mathcal{E}$

$$\mathcal{E}: \mathcal{V}^* \to \Phi$$

Each input token sequence $x$ is mapped to an **excitation vector**
$\vec{e}(x) \in \Phi$. This encodes the *semantic query* that the
input represents. $\mathcal{E}$ is lightweight (e.g., a small embedding
network, or derived from the original model's token embedding layer).

### 3.3 Holographic Encoder $\mathcal{G}$ (offline, one-time)

Given a trained LLM implementing $f$, we construct the **hologram**
$\mathcal{H}$ via a process $\mathcal{G}$:

$$\mathcal{H} = \mathcal{G}(f)$$

$\mathcal{G}$ does NOT store $\{W_i\}$. Instead, $\mathcal{G}$ probes
$f$ with a set of reference inputs, observes the interference between
inputs and outputs in the phase space $\Phi$, and records the resulting
pattern. $\mathcal{H}$ is a data structure of size $O(D^2)$ or $O(D \log D)$,
independent of $P$.

$\mathcal{G}$ runs ONCE on adequate hardware (e.g., a cloud A100). The
output $\mathcal{H}$ is the artifact deployed to consumer GPUs.

### 3.4 Interference Dynamics $\mathcal{I}$ (inference)

During inference, a **field state** $\vec{\phi} \in \Phi$ accumulates
across tokens (replacing KV cache and hidden states):

1. **Excitation:** $\vec{e}_t = \mathcal{E}(x_t \mid \text{context})$
2. **Interference:** $\vec{s}_t = \mathcal{I}(\vec{e}_t, \vec{\phi}_t; \mathcal{H})$
3. **Decode:** $p(\text{next token}) = \mathcal{D}(\vec{s}_t)$ where
   $\mathcal{D}$ is a lightweight output projection
4. **Propagate:** $\vec{\phi}_{t+1} = \mathcal{P}(\vec{\phi}_t, \vec{e}_t, \vec{s}_t; \mathcal{H})$

The **interference kernel** $\mathcal{I}$ and **propagation function**
$\mathcal{P}$ are the core of the evaluation. They operate entirely within
$\Phi$ ($D$-dimensional), with cost $O(D)$ or $O(D \log D)$ per token.

### 3.5 Key Properties

| Property | Standard Transformer | HFE |
|---|---|---|
| Representation size | $\Theta(P)$ (~140GB for 70B) | $O(D^2)$ (~2MB for $D=10^6$) |
| Per-token evaluation cost | $O(L \cdot d^2)$ per layer | $O(D)$ total |
| VRAM for weights | $\Theta(P)$ | 0 (no weights exist) |
| VRAM for state | $O(L \cdot d \cdot \text{layers})$ (KV cache) | $O(D)$ (~few MB) |
| Model-size dependence | Linear in $P$ | **None** ($D$ fixed) |
| Fidelity to original $f$ | Exact (by definition) | $\varepsilon$-bounded (to be proved) |

## 4. The Revolutionary Claim

**There exists a phase space $\Phi$ of dimension $D \sim 10^6$ and an
interference kernel $\mathcal{I}$ such that any transformer language model
$f$ of any size $P$ can be holographically encoded with reconstruction
error $\varepsilon \to 0$ as $D \to \infty$, where the required $D$ is
determined by the *intrinsic complexity of the function $f$*, not by its
parametric representation size $P$.**

If true, this separates **functional complexity** from **parametric bulk**.
A 70B model and a 7B model may have parametric sizes differing by 10×, but
if their *functions* have similar intrinsic complexity, their holograms
$\mathcal{H}$ require similar $D$.

## 5. The Mathematical Agenda

To establish HFE as a rigorous paradigm, we must:

1. **Define $\Phi$** geometrically and algebraically.
2. **Define $\mathcal{I}$ and $\mathcal{P}$** — the interference and
   propagation mechanics.
3. **Define $\mathcal{G}$** — the one-time holographization procedure
   that maps a trained transformer $f$ to its hologram $\mathcal{H}$.
4. **Prove Fidelity Theorems:** $\forall \varepsilon > 0$, $\exists D$
   such that $\|f(x) - \text{HFE}(x; \mathcal{H})\| < \varepsilon$ with
   high probability over the input distribution.
5. **Prove Capacity Theorems:** A phase space of dimension $D$ can encode
   any function with intrinsic complexity (VC-dimension, Rademacher
   complexity, or spectral decay) bounded by some function of $D$.
6. **Analyze Computational Cost:** Per-token FLOPs, VRAM, latency.
7. **Construct $\mathcal{G}$ algorithmically** from an existing HuggingFace
   model.

## 6. Why This Is Genuinely New

- **Not compression:** $\mathcal{H}$ is not a compressed form of $\{W_i\}$.
  It is an alternative representation of the *function $f$*, not of the
  *parameters*.
- **Not distillation:** No student model is trained. $\mathcal{H}$ encodes
  the original function $f$ directly, not an approximation by a smaller
  network.
- **Not approximation theory (universal approximation):** UAT says a small
  network CAN approximate $f$. HFE says $f$ IS encoded in an interference
  pattern. Different ontological claim.
- **Not holographic memory/reduced representations (Plate, Kanerva):**
  Holographic Reduced Representations (HRRs) bind vectors via circular
  convolution. HFE uses field interference in a geometric phase space —
  a different mathematical structure entirely.

## 7. Inspirations (not foundations)

- **Optical holography** (Gabor, 1948): the physical phenomenon.
- **Phase space in physics** (Hamiltonian mechanics): position-momentum
  duality as geometric foundation.
- **Field theories** (classical and quantum): dynamics via field
  propagation rather than discrete operations.
- **Interference as computation:** the output emerges from wave-like
  interaction, not from sequential matrix multiplies.

---

## Next: Formalism

The next document (`docs/formalism.md`) will provide rigorous
definitions of $\Phi$, $\mathcal{E}$, $\mathcal{H}$, $\mathcal{I}$,
$\mathcal{P}$, $\mathcal{D}$, and $\mathcal{G}$, with preliminary
theorem statements.