# Homotopy-MOO

A homotopy continuation framework for constrained 
multiobjective optimization.

This repository contains Python implementations and numerical
examples accompanying the paper **A Homotopy Framework for
Constrained Multiobjective Optimization**, which has been
accepted for publication.

## Overview

The proposed framework computes Karush–Kuhn–Tucker (KKT)
points of constrained multiobjective optimization problems
by continuously deforming an easily solvable system into
the KKT system of the original problem.

The numerical framework features:

- Homotopy continuation for constrained multiobjective optimization.
- Predictor–corrector continuation algorithms.
- Enhanced pseudo-arclength continuation.
- Adaptive step-size control.
- Branch-restarting strategies.
- Numerical experiments on constrained multiobjective problems.

## Repository Structure

| Directory | Contents |
|-----------|----------|
| `Example1/` | Numerical Example 1 |
| `Example2/` | Numerical Example 2 |
| `Example3/` | Numerical Example 3 |
| `Example4/` | Numerical Example 4 |

## Getting Started

Clone the repository:

```bash
git clone https://github.com/guangmingyao/Homotopy-MOO.git
cd Homotopy-MOO
```

Navigate to the desired example directory to explore its 
Python implementation and numerical experiments.

## Associated Paper

Olaoluwa Ogunleye, Guangming Yao, Jianhua Zhang, and Manh Bui. *A Homotopy Framework for Constrained Multiobjective Optimization*.

Accepted for publication in **Mathematical Methods of Operations Research**.

**Preprint:** https://arxiv.org/abs/2605.00003

## Citation

If you use this repository in your research, please cite:

```bibtex
@article{ogunleye2026homotopy,
  author  = {Ogunleye, Olaoluwa and Yao, Guangming and
             Zhang, Jianhua and Bui, Manh},
  title   = {A Homotopy Framework for Constrained
             Multiobjective Optimization},
  journal = {Mathematical Methods of Operations Research},
  year    = {2026},
  note    = {Accepted for publication},
  url     = {https://arxiv.org/abs/2605.00003}
}
```

The final publication details will be updated when available.
