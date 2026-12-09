# TVN-PINN

TVN-PINN uses time-varying normalization (TVN) to reconstruct unsteady flows from sparse observations with physics-informed neural networks. TVN estimates the mean and standard deviation of each flow variable at each observed time and incorporates the time derivatives of these statistics into the transformed Navier–Stokes equations.

## Highlights

- Evaluated on Beltrami flow, the Lamb–Oseen vortex, and cylinder flow with decaying and growing inlet velocities.
- In these tests, TVN gives lower time-averaged relative $L_2$ errors than the unnormalized baseline and global normalization (GN) for every reported field.

Companion repository for *Improving physics-informed reconstruction of unsteady flows with time-varying normalization*.
