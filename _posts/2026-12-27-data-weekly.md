---
title: "Data and Orchestration Weekly — 27 December 2026"
date: 2026-12-27
categories: [data]
summary: "Qdrant 1.21 makes a much faster graph builder its default, and FastMCP patches flaws in tasks, tokens and caching."
item_count: 6
tags: [vector-stores, mcp, security, benchmarks, production-engineering, routing, agent-evaluation]
---

### [Qdrant 1.21 makes its faster graph builder the default and adds approximate sparse search](https://qdrant.tech/blog/qdrant-1.21.x/)

**Qdrant** · 22 Dec 2026 · *Vector stores*

PiPNN, which builds the search graph by comparing points inside small overlapping groups instead of inserting them one at a time, is now used by default for from-scratch builds of dense segments with at least 30,000 points. Qdrant measures those builds at 5 to 8 times faster than classic HNSW with slightly better recall, which lowers the cost of bulk loads and embedding-model changes. Sparse queries can now be trimmed to their heaviest dimensions, which made the slowest long-document queries 1.4 to 2.6 times faster while keeping at least 95% of the exact top 10 in the vendor's tests. Two other speedups can cost recall: a cap on extra graph links affects filters on very common values, and new collections re-check fewer candidates against full vectors.

### [FastMCP 4.2.11 closes security gaps in background tasks, OAuth tokens and cached results](https://github.com/PrefectHQ/fastmcp/releases/tag/v4.2.11)

**FastMCP release notes** · 22 Dec 2026 · *Protocols*

The widely used framework for building MCP servers now sends background tasks on mounted servers through the same middleware and name lookup as direct calls. OAuth tokens that carry no subject no longer share sessions or tasks between users of one client, and a component that has been disabled or hidden stops being served from the response cache immediately. Teams running tools as tasks need to upgrade the separate tasks package too, and those still on 3.x should move to 3.4.17. A few mounted setups are now refused as background tasks, though they still work as direct calls.

### [RightSize Bench tests whether models can size a batch job before it runs](https://www.union.ai/blog-post/rightsize-bench-and-rightsizer)

**Union.ai** · 22 Dec 2026 · *Orchestration benchmarks*

Union's open benchmark uses 32,082 measured runs to score memory, CPU and GPU requests by how much more they cost than the cheapest request that would have worked. On familiar code, a pool of decision trees and a 1.7-billion-parameter model cut that excess to 6.6%, against 44.6% for a rule that scales past usage by input size. Unfamiliar code is harder and no single approach won everywhere, so the companion tool, rightsizer, starts in a recommend-only mode across 15 platforms including Kubernetes, Ray and Airflow. The workloads are synthetic and short, and the models have not yet been evaluated on production clusters.

### [Hex rebuilds its analytics engine in Rust around DuckDB as agents take on more of the work](https://duckdb.org/2026/12/23/hex-agent-infrastructure.html)

**DuckDB** · 23 Dec 2026 · *Production engineering*

Hex used to pass every query result through Python DataFrames, and in some projects that loading and conversion took more than 90% of the runtime. Its new engine routes work from a central Rust hub to separate Python, DuckDB and warehouse workers, caches intermediate results as Arrow, and reruns only the steps a change affects, which suits agents that build an analysis piece by piece. Four internal projects ran 4 to 15 times faster, and the table store now serves about 800 million queries a month. The account is a customer story on DuckDB's own blog, and the timings are Hex's.

### [vLLM Semantic Router publishes ready-made routing recipes for seven coding-agent harnesses](https://vllm.ai/blog/2026-12-21-vllm-sr-recipes)

**vLLM blog** · 21 Dec 2026 · *Model routing*

Three weeks after version 0.5, the project has added nine open recipes that decide which of five model tiers handles each turn of an agent session, from planning and tool loops to housekeeping calls such as titles. In the software engineering recipe a failed answer moves the session up a step, while the private assistant recipe keeps turns marked private on the lower, local tiers. One configuration works with Claude Code, Codex and five other harnesses, and the decision models can also be served alone for guardrails or intent checks. The post reports that all 189 recipe, style and harness combinations pass a configuration check, but gives no cost or quality results.

### [LangChain trains cheap stand-ins for its agent evaluators and finds faults in the evaluators](https://www.langchain.com/blog/machine-learning-eval-scores)

**LangChain** · 21 Dec 2026 · *Agent evaluation*

Instead of paying a judge to score every trace, LangChain fits a classic machine learning model to each evaluator's past verdicts, using simple features such as answer length, tool calls and errors. On its documentation assistant this showed that the conciseness check passed almost every trace that ended in an error with no answer, and that a sixth of all traces failed that way while using more than half the tokens. The stand-in scores a trace in milliseconds without a model call, and starter code is public. It copies the evaluator's mistakes along with its judgment, and the patterns it surfaces are associations that still need testing.
