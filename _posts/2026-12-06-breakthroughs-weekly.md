---
title: "Breakthroughs Weekly — 6 December 2026"
date: 2026-12-06
categories: [breakthroughs]
summary: "AI-assisted proofs of unforced Navier–Stokes and Euler blowup draw Terence Tao's engagement, and a counterexample shows EFX fair allocations need not exist."
item_count: 2
tags: [pde, fluid-dynamics, fair-division, ai-for-math]
---

### [Buckmaster and Alpöge post an AI-assisted proof that Navier–Stokes flows can blow up with no outside force](https://github.com/tristanbuckmaster/navier-stokes/)

**Tristan Buckmaster and Levent Alpöge** · 20 Nov 2026 · *Analysis and PDE*

Tristan Buckmaster and Levent Alpöge released a 79-page paper, with a Lean 4 library of roughly 600,000 lines, claiming that smooth solutions of the three-dimensional incompressible Navier–Stokes equations can develop a singularity in finite time with no external force acting on the fluid. The same day, together with Matei Coiculescu, they posted a companion proof of finite-time blowup for the unforced three-dimensional Euler equations on the periodic box. Terence Tao described the Euler paper as a human-readable proof backed by a Lean formalization, and said the Navier–Stokes argument follows one of the expected routes, building an approximate discretely self-similar solution numerically and upgrading it to an exact one with rigorous perturbation theory, but still needs a properly written proof. Neither paper has been peer reviewed, and the repository notes that the numerical certificate the proof relies on has not yet been released and that a patched version of the Lean package was not rebuilt.

### [Fair-division researchers show that EFX allocations need not exist](https://arxiv.org/abs/2604.18216)

**arXiv** · 21 Apr 2026 · *Algorithmic game theory*

Hannaneh Akrami, Kurt Mehlhorn, Christoph Weidenbach and colleagues at the Max Planck Institute for Informatics, joined by Mashbat Suzuki and Simon Mackenzie of UNSW, built an instance with three agents and eight goods in which no allocation is envy-free up to any good, settling in the negative the central existence question of discrete fair division since the notion was defined in 2016. The construction extends to any number of agents from three up whenever there are at least five more goods than agents, while every three-agent instance with seven or fewer goods does admit an EFX allocation; the counterexample was first found with a SAT solver and then turned into a short pen-and-paper proof. The preprint was posted in April and last revised on 11 November, and was brought to wider attention this month by Quanta, where Tim Roughgarden suggested EFX may be too demanding to serve as a universal fairness test. It remains an arXiv preprint, and whether EFX allocations always exist for simpler additive valuations is still open.
