# TVN-PINN

TVN-PINN uses time-varying normalization (TVN) to reconstruct unsteady flows from sparse observations with physics-informed neural networks. For each field variable $q_k$, TVN applies

$$
\hat{q}_k(\hat{\mathbf{x}},t)
= \frac{q_k(\mathbf{x},t)-\mu_{q_k}(t)}{s_{q_k}(t)}.
$$

Here, $\hat{\mathbf{x}}$ denotes the globally normalized spatial coordinates, and $\mu_{q_k}(t)$ and $s_{q_k}(t)$ are the mean and standard deviation of the available observations of $q_k$ at time $t$. The transformed Navier–Stokes equations account for the time derivatives of these statistics.

Companion repository for *Improving physics-informed reconstruction of unsteady flows with time-varying normalization*.
