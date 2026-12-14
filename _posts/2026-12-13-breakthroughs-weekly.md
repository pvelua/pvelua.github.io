---
title: "Breakthroughs Weekly — 13 December 2026"
date: 2026-12-13
categories: [breakthroughs]
summary: "Bhatt and Kollár release a machine-checked resolution of singularities, while AI proofs tackle abc, Schanuel, invariant subspaces and the smooth 4D Poincaré conjecture."
item_count: 4
tags: [algebraic-geometry, number-theory, functional-analysis, topology, ai-for-math]
---

### [An anonymous Lean proof of resolution of singularities in positive and mixed characteristic is released by Bhatt and Kollár](https://www.math.ias.edu/~bhatt/resolutions/index.html)

**Bhargav Bhatt and János Kollár** · 6 Dec 2026 · *Algebraic geometry*

Bhargav Bhatt and János Kollár posted roughly 4.5 million lines of Lean code, sent to them by a sender who wishes to stay anonymous for now, that proves resolution of singularities and semistable reduction in positive and mixed characteristic; the code compiled on their machine over several days. Heisuke Hironaka handled the classical setting in 1964, and extending his theorem has long been one of algebraic geometry's central open problems; Max Lieblich of the University of Washington told Quanta he had hoped to see it solved in his lifetime but had not been counting on it. The accompanying expositions, covering cases such as quasi-excellent schemes with F-finite residue fields and perfect fields of positive characteristic, were written by an LLM reading the code, and Bhatt and Kollár say they have only glanced at them and make no guarantee about them or any mathematical claim of their own. Nothing here is peer reviewed, and the author's identity has not been disclosed.

### [OpenAI posts claimed proofs of the abc and Schanuel conjectures, and an independent MIT check of the abc Lean code passes](https://math.mit.edu/~drew/abc/)

**Andrew Sutherland (MIT)** · 12 Dec 2026 · *Number theory*

On 12 December OpenAI added twelve manuscripts from an unreleased internal model to its public repository, claiming the abc conjecture with an explicit bound, Schanuel's conjecture about the transcendence of numbers such as e and π, and an extended Riemann hypothesis for Dedekind zeta functions. The same day MIT's Andrew Sutherland independently rebuilt the abc formalization, about 248,000 lines across 1,189 modules, and the classical, effective and sharp higher-dimensional forms passed every kernel and comparator check, while a fourth, side result failed the comparator because an auxiliary proof term differs even though its statement is identical. He stresses that whether the Lean statements say what the papers claim is a separate question these checks do not settle. None of the papers is peer reviewed; the classical Riemann hypothesis was reported here in November via Alpöge's proof, and the new claim is a broader statement containing it, while Alpöge's own abc announcement of 7 December has so far come with statements but no proofs.

### [An AI-built operator settles the invariant subspace problem on Hilbert space in the negative](https://www.quantamagazine.org/the-ai-avalanche-continues-to-sweep-over-math-20261211/)

**Quanta Magazine** · 11 Dec 2026 · *Functional analysis*

Anthropic posted a short paper credited to Claude, with a Lean 4 formalization, constructing a bounded operator on the Hilbert space ℓ² whose only closed invariant subspaces are zero and the whole space, answering a question that stayed open for Hilbert space even after Enflo and Read built counterexamples on other Banach spaces. Terence Tao told Quanta the construction is "surprisingly elementary", needing persistence and experimentation rather than advanced machinery, though he is still working through the proof. The result was posted on 2 December and drew Tao's commentary in Quanta's roundup this week; it contradicts Enflo's 2023 preprint claiming the opposite answer. It has not been peer reviewed, and the repository itself warns that no machine check confirms the Lean statement matches the paper's.

### [OpenAI claims exotic four-spheres, disproving the smooth four-dimensional Poincaré conjecture](https://github.com/openai/math/blob/main/preprints/Exotic-four-spheres-detected-by-Khovanov-homology-December-4-2026/paper.pdf)

**OpenAI** · 4 Dec 2026 · *Topology*

OpenAI posted six manuscripts and a Lean formalization arguing that there are smooth four-manifolds homotopy equivalent to the four-sphere that cannot be smoothly deformed into it; the lead paper detects them with Khovanov homology. The Lean proof covers only the existence of one exotic sphere, by a separate route, and an outside tracker rebuilt it from source and found no unfinished steps, while the claim of infinitely many examples rests on unformalized prose. Stanford's Ciprian Manolescu told Nature he was excited by the new ideas, Paul Wedrich said detailed checking had only begun, and Kim Morrison of the Lean Focused Research Organization told Quanta he might have picked this as the hardest existing mathematics to formalize, with a formal proof of Freedman's 1981 theorem obtained along the way. Not peer reviewed; OpenAI describes the manuscripts as raw research data rather than polished papers.
