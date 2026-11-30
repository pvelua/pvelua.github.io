---
title: "Breakthroughs Weekly — 29 November 2026"
date: 2026-11-29
categories: [breakthroughs]
summary: "AI-produced proofs settle VP versus VNP, disprove the polynomial Hirsch conjecture and prove the sunflower conjecture, each backed by leading experts but unreviewed."
item_count: 3
tags: [complexity-theory, discrete-geometry, combinatorics, ai-for-math]
---

### [Anthropic's AI-found proof that VP ≠ VNP settles Valiant's 1979 conjecture](https://blog.computationalcomplexity.org/2026/11/vp-vnp.html)

**Computational Complexity blog** · 24 Nov 2026 · *Complexity theory*

Anthropic posted a paper with a Lean formalization arguing that the permanent of an n×n matrix cannot be computed by polynomial-size algebraic circuits, which separates Valiant's classes VP and VNP, the algebraic counterpart of P versus NP. The claimed lower bound is 2^Ω((log n)^(4/3)) gates, and the argument uses essentially no algebraic geometry, instead splitting into cases handled by a variant of Strassen's asymptotic spectrum, a rank argument and a diagonalization; OpenAI posted its own proof a few hours later. Lance Fortnow calls it "the most important computational complexity result of the year" while stressing that it offers no technique for P versus NP itself. Neither paper has been peer reviewed, and the Lean checks are machine verification rather than a human audit of the proof.

### [An AI proof shows polytope diameters can outgrow every polynomial](https://github.com/openai/math/blob/main/preprints/Superpolynomial-graph-diameter-of-simple-polytopes-November-24-2026/paper.pdf)

**OpenAI** · 24 Nov 2026 · *Discrete geometry*

OpenAI released a paper constructing simple d-dimensional polytopes with 2d facets whose graphs have diameter larger than any fixed power of d, refuting the polynomial Hirsch conjecture. One consequence is that no simplex pivot rule can be guaranteed to reach the optimum in polynomially many steps, although the best known upper bound remains quasi-polynomial, so the true growth rate is still open. Gil Kalai, who proved that upper bound and ran a 2010 Polymath project on the question, writes that "The paper is well written!" and notes the counterexample is genuinely geometric rather than abstract. The same release claims a strongly polynomial algorithm for linear programming, which Kalai lists among the problems now solved, but his first-hand comments cover only the diameter paper; none of this is peer reviewed.

### [An AI-generated proof settles the Erdős–Rado sunflower conjecture](https://github.com/openai/math/blob/main/preprints/An-exponential-bound-for-sunflowers-November-24-2026/paper.pdf)

**OpenAI** · 24 Nov 2026 · *Combinatorics*

OpenAI released a paper claiming the exponential bound Erdős and Rado conjectured in 1960: for a fixed number of petals r, a family of distinct k-element sets with no r-petal sunflower has at most C_r^k members, with the constant depending only on r. The best previous bound, from 2021, still carried an extra factor growing with log k, so this removes the last dependence on set size. Gil Kalai, who led the 2015–16 Polymath project on the problem, announced on his blog that the conjecture is now proved. It remains an unreviewed preprint, and Kalai's post does not include a detailed check of the argument.
