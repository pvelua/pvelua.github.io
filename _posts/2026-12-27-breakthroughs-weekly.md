---
title: "Breakthroughs Weekly — 27 December 2026"
date: 2026-12-27
categories: [breakthroughs]
summary: "OpenAI claims the Birch and Swinnerton-Dyer conjecture, three teams report superconductivity near 270 K, and Vaught's conjecture is reported false."
item_count: 4
tags: [number-theory, superconductivity, model-theory, fluid-dynamics, ai-for-math]
---

### [OpenAI's claimed proof of the Birch and Swinnerton-Dyer rank conjecture passes independent machine checks](https://github.com/openai/math/blob/main/preprints/On-the-Birch-and-Swinnerton-Dyer-Conjecture-for-elliptic-curves-over-Q-December-19-2026/README.md)

**OpenAI** · 19 Dec 2026 · *Number theory*

OpenAI posted an 896-page manuscript from an internal model claiming that, for every elliptic curve over the rationals, the rank equals the order of vanishing of its L-function at 1, which is the central claim of one of the Clay Millennium Prize Problems. Andrew Sutherland of MIT rebuilt the accompanying Lean proof, about 2.1 million lines, and reported that every check passed on 20 December and again under a stricter protocol on 24 December, with the formal statement matching the one in DeepMind's Formal Conjectures project. Number theorists Samit Dasgupta and Bartosz Naskręcki told Quanta that the underlying method, which carries ideas from complexity theory into arithmetic, is genuinely new, though experts have not yet worked through the proof in detail and nothing is peer reviewed. A follow-up dated 25 December and merged on 27 December claims the full formula, including the leading coefficient that the first paper left open; we found no independent check of that part.

### [Three teams report superconductivity close to the freezing point of water](https://www.sciencenews.org/article/superconductor-zero-degrees-celsius)

**Science News** · 16 Dec 2026 · *Condensed matter*

Three independent groups published peer-reviewed papers in Nature reporting that a lanthanum–scandium hydride squeezed between diamonds superconducts at up to roughly 270 kelvin, about −3 °C, beating the previous record of around 250 kelvin set by a lanthanum hydride. The result bears out a 2024 theoretical prediction, and agreement between separate teams matters in a field marked by high-profile claims that did not survive scrutiny. All three saw the transition shift in a magnetic field, and one also found the expected change when hydrogen was swapped for deuterium. None demonstrated the Meissner effect, which is very hard to measure in such tiny samples, the groups differ on the crystal structure and top temperature, and the extreme pressure rules out most practical uses.

### [Logicians report that Vaught's 1961 conjecture is false](https://hexagonmath.org/pdf/2612.01919v1)

**Hexagon** · 13 Dec 2026 · *Model theory*

Gabriel Conant, James Freitag, Matthew Harrison-Trainor and Caroline Terry released an argument that a complete first-order theory can have uncountably many countable models without having a perfect set of them, contradicting a conjecture Robert Vaught posed in 1961. It transfers to ordinary first-order logic a counterexample that Nathanael Ackerman, Cameron Freer and Robin Knight had built for infinitary logic, and those three have since posted a shorter direct construction with its own Lean proof. The authors say ChatGPT supplied most of the ideas and nearly all of the text, and they provide a Lean formalization. Gil Kalai listed the conjecture as disproved in his 25 December roundup, but neither paper is peer reviewed and human-written versions are still to come.

### [Shock waves that lower pressure are measured for the first time, eight decades after they were predicted](https://pmc.ncbi.nlm.nih.gov/articles/PMC13851592/)

**Nature** · 2 Dec 2026 · *Fluid dynamics*

Piero Colonna, Chandrasekhar Medipati and Bertrand Mercier generated rarefaction shock waves, in which pressure drops abruptly instead of jumping, by suddenly expanding the hot, dense vapour of a light silicone oil in a purpose-built tube at Delft. Such waves cannot occur in air or steam, but theory dating from the 1940s and refined in the 1970s held that they could form in complex fluids near the critical point, and experimental evidence had stayed out of reach. The fronts travelled faster than sound in the undisturbed vapour, and three repeat runs on different days gave almost identical results. The work is peer reviewed but comes from a single facility, and the authors say current models of the fluid are not accurate enough to predict the strongest shocks they saw.
