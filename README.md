# Sampling on curved constraint surfaces with GFlowNets

Course project for IFT 6760B (Fall 2026).

**Note: work in progress. I am currently coding this, the code will be added here as I write it.**

We want samples on a closed curve in the plane, distributed proportionally to a score `q` per unit length of the curve. Two ways of staying on the curve are compared as the curve gets more curved:

- **Construction** A GFlowNet samples the angle of the point. The reward is `q` times the stretching of the angle along the curve.
- **Correction** A GFlowNet samples in the box around the curve, with a reward that fades with the distance to the curve. The samples are then projected onto the nearest point of the curve.

The environments, policies and training loop come from the [gflownet](https://github.com/alexhernandezgarcia/gflownet) library, included as a submodule.

