---
title: "Breakthroughs Weekly — 20 December 2026"
date: 2026-12-20
categories: [breakthroughs]
summary: "Beal's conjecture falls to a machine-checked proof, elliptic curve discrete logs go subexponential, and the three-body problem is shown PSPACE-hard."
item_count: 4
tags: [number-theory, cryptography, complexity-theory, fair-division, ai-for-math]
---

### [An AI-written proof of Beal's conjecture passes every independent machine check](https://github.com/openai/math/blob/main/preprints/Beals-conjecture-and-primes-of-order-three-December-14-2026/README.md)

**OpenAI** · 14 Dec 2026 · *Number theory*

OpenAI posted a 45-page manuscript from an unreleased internal model whose first theorem claims Beal's conjecture: whenever A^x + B^y = C^z holds in positive integers with all three exponents above two, the three bases share a prime factor. Equal exponents give Fermat's Last Theorem as a corollary, and the release also reports solutions of the Nagell–Ljunggren equation and the signed Catalan equation over the rationals, with the height bounds drawn from two companion papers. On 15 December Andrew Sutherland of MIT rebuilt the accompanying Lean development, roughly 176,000 lines across 925 modules, and reported that every check passed, that only Lean's three standard axioms were used, and that the formalized statement matches the one recorded in DeepMind's Formal Conjectures project before this proof existed. OpenAI's own scope note says the Lean proof takes a different route from the paper, so the written argument remains unread by any mathematician; nothing is peer reviewed, and the $1 million prize held by the American Mathematical Society requires refereed publication plus a two-year waiting period.

### [Elliptic curve discrete logarithms turn out to be subexponential](https://hexagonmath.org/pdf/2612.03048v1)

**Eike Kiltz (Ruhr University Bochum)** · 16 Dec 2026 · *Cryptography*

Kaiyi Zhang, a postdoc at Tsinghua, released a deterministic classical algorithm on 16 December computing discrete logarithms on arbitrary elliptic curves over finite fields in time L_q[1/2, sqrt(12)], the first publicly disclosed subexponential bound of that shape for the problem; the security of elliptic curve cryptography rests on its presumed hardness, and the previously advertised best attack, Pollard's rho, takes about the square root of the group order. Within a day the cryptographer Eike Kiltz posted the paper linked here, lowering the leading constant from sqrt(12) to 2 by replacing Zhang's candidate weights with a pair of nested complete sums of theta functions. Both authors state plainly that hidden constants leave the attacks impractical for NIST P-256 and secp256k1, where rho remains the fastest known classical method, and Zhang put the count for a 256-bit curve at roughly 2^151 operations against rho's 2^128. Neither paper is peer reviewed, Kiltz discloses that most of his work has not been checked and understood by a human, and Zhang's own explanatory essay has since been withdrawn from his site.

### [The Newtonian three-body problem is proved PSPACE-hard](https://arxiv.org/abs/2612.22767)

**arXiv** · 14 Dec 2026 · *Complexity theory*

Ilan Doron-Arad and Elchanan Mossel show that predicting the motion of three bodies under Newtonian gravity is as hard as any problem solvable in polynomial space, settling a question left open by the long study of non-integrability and chaos in the system. A consequence is that no efficient algorithm can approximate the distances between the bodies even to within a factor exponential in the input length, and the result survives restriction to rational inputs, planar collision-free trajectories and a fixed prediction time. The reduction encodes logical operations in the mutual gravitational deflections of two light bodies orbiting a heavier third; the authors say the main theorem was found with AI assistance and verified in Lean, and Scott Aaronson, who filed it under results one would not expect to be provable, flagged it to a wider audience this week. It is an unreviewed preprint.

### [Envy-free cake cutting is settled at exactly cubic query complexity](https://hexagonmath.org/2612.00180)

**Hexagon** · 2 Dec 2026 · *Fair division*

Eleven researchers including Haris Aziz, Ariel Procaccia and Mashbat Suzuki contributed a manuscript giving a deterministic protocol that divides a cake among n agents so that nobody envies another using O(n^3) queries, together with a matching Omega(n^3) lower bound in the Robertson–Webb model. That closes a question open since Aziz and Mackenzie's 2016 bounded protocol, whose query count was a tower of six copies of n, and which fell through several preprints this autumn to n^11 and then n^6 log n before the matching bounds landed. Bill Gasarch, who has worked on the problem since 1990 and checked the account with Aziz, called the result big news on the Computational Complexity blog on 6 December, which is where it reached wider attention. The provenance statement credits GPT-6.2 Astra and Claude Fable 5.2 for the proofs and deliberately carries no human authorship; a 16 December revision links complete Lean formalizations of both bounds, parts of the manuscript have still not been checked by a human, and the contributors say a human-written exposition is some months away.
