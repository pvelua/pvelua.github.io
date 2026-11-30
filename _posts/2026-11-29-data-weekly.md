---
title: "Data and Orchestration Weekly — 29 November 2026"
date: 2026-11-29
categories: [data]
summary: "Google makes Workspace MCP servers generally available and will require agents to use them; AMD shows NVMe matching DRAM for vLLM KV caches."
item_count: 7
tags: [mcp, protocols, serving, kv-cache, supply-chain, orchestration, duckdb]
---

### [Google makes its Workspace MCP servers generally available and will require agents to use them](https://workspaceupdates.googleblog.com/2026/11/mcp-servers-cli-standardized-usage-tiers-now-available.html)

**Google Workspace Updates** · 24 Nov 2026 · *Protocols*

Google-hosted MCP servers for Gmail, Drive, Docs, Sheets, Slides, Calendar, Chat and Tasks are now generally available, alongside an official Workspace CLI for terminal-based agents; each server offers a main endpoint that uses MCP form elicitation to have users confirm sensitive actions and a fallback endpoint that omits those tools for clients without elicitation. Under new usage tiers, the free Standard tier allows 5,000 MCP requests per day per project per product, while higher quotas need a billing-linked Scaled tier whose Gmail, Calendar and Drive MCP usage is charged from the first request starting 1 April 2027. The bigger change is policy: from 1 February 2027, agents must reach Workspace data through these servers or the CLI rather than the REST APIs, and agents that keep calling REST directly are held to Standard quotas. That turns MCP into the mandated agent interface for one of the largest productivity suites, paired with admin controls, audit logging and new terms limiting how long agents may retain Workspace-derived data.

### [AMD runs vLLM's agentic KV cache pool on NVMe and matches DRAM throughput](https://vllm.ai/blog/2026-11-23-skip-the-dram-tier)

**vLLM blog** · 23 Nov 2026 · *Serving*

AMD and Embedded LLM put the UMBP KV pool from AMD's open-source MoRI library straight onto local NVMe, keeping DRAM only as a 64 GB write buffer and a small read-staging area, and served Kimi-K3 on 16 MI355X GPUs against replayed Claude Code sessions through a connector now in vLLM main. At equal 1.8 TB pool sizes, NVMe stayed within 1% of DRAM throughput at 48, 70 and 96 concurrent sessions, because throughput tracks cache hit rate and vLLM's asynchronous KV loading hides the slower reads behind the prefill queue; one extra percentage point of hit rate was worth roughly 10% more throughput. The payoff is retention: at list prices the authors estimate drives sized for a full day of Kimi-K3's KV cost about $59,000 over five years, against $76,000 for a DRAM pool that holds 31 minutes. Every computed block is written to the drives, wearing them quickly at this rate, most results are single runs, some changes are still awaiting upstream merge, and models with more KV per token would need far more drive bandwidth.

### [Microsoft keeps its Agent Framework repository offline after a poisoned PyPI release](https://devblogs.microsoft.com/agent-framework/microsoft-agent-framework-repository-update/)

**Microsoft Agent Framework blog** · 25 Nov 2026 · *Supply chain*

Microsoft confirmed that agent-framework 1.26.1 and 1.26.2, uploaded to PyPI without authorization on 17 November, carried a credential stealer that runs whenever Python starts in an affected environment, even if the package is never imported. Only the Python meta-package was hit: 1.26.0 and earlier, the other Python sub-packages, the .NET packages and Semantic Kernel are unaffected, and the malicious code was in the published packages rather than the repository. Anyone who installed either version should treat the machine, container or CI job as compromised, rotate every reachable credential and rebuild from a clean image, while everyone else is told to pin to 1.26.0. The GitHub repository remains offline with no restoration date, and the post does not explain how publishing access was obtained.

### [MCP turns two with SDK downloads past 5 billion and an Events extension in beta](https://blog.modelcontextprotocol.io/posts/mcp-turns-two/)

**Model Context Protocol blog** · 24 Nov 2026 · *Protocols*

The maintainers' anniversary post reports that the official SDKs have passed 5 billion total downloads, more than 4.5 billion of them in the past year and over 700 million in the 30 days to 23 November, from more than 2,500 contributors. On the protocol itself, the Events extension reached beta this month, letting servers prompt agents to act when something happens, such as a new email or a push to a repository, and Skills over MCP remains in beta. The post also points to draft authorization extensions that bind access tokens to the client that requested them and let cloud agents sign in under their own identity, early groundwork for agent identity. It is largely a retrospective, and the download totals combine several language SDKs from public registries rather than counting deployments.

### [vLLM-GR brings beam-search serving for generative recommendation models to the vLLM stack](https://vllm.ai/blog/2026-11-24-vllm-gr-announcement)

**vLLM blog** · 24 Nov 2026 · *Serving*

The new open-source framework, version 0.30.0 built on vLLM 0.30.0, serves models such as OneRec-1.7B that generate semantic item IDs, running a whole beam search inside one request with every beam sharing the cached user history, candidate selection on the accelerator, and the host preparing each next step while the device runs the current one. Searches can span the full vocabulary or be restricted to IDs that exist in the item catalog, through Python, OpenAI-compatible HTTP or gRPC, on NVIDIA GPUs and Ascend NPUs. At beam width 256 it posted the lowest P99 latency of the backends tested at batch sizes 4 and 8 on all six accelerators, for example 369 ms on H20 at batch 8 against 428 ms for NVIDIA SID-GR and 1,280 ms for SGLang, though NVIDIA's engine won at batch size 1 and the comparisons come from separate runs with differing settings. It extends a general LLM serving engine into recommendation pipelines, with distributed KV caching and prefix reuse for long histories still on the roadmap.

### [ZoomInfo routes tens of thousands of concurrent agents through prioritized Temporal task queues](https://temporal.io/blog/a-conversation-with-zoominfo)

**Temporal** · 23 Nov 2026 · *Orchestration*

In a conversation published by Temporal, a ZoomInfo principal engineer describes queueing bursty customer requests that arrive over MCP instead of rejecting them, then fanning each into multi-agent workflows that pull and condense data before it reaches the model. Task-queue priority and fairness let customer-facing calls jump ahead of large internal dataset jobs on a platform that typically runs tens of thousands of agents at once, sometimes upwards of 100,000, and processes millions a day. Agents are grouped by resource needs into separate queues and Kubernetes pods so teams can deploy independently, and new versions go out on a fresh pod and queue for blue-green testing with instant rollback. The team says its main mistake was not wrapping enough steps, including model calls, as separate retryable activities, and there are no before-and-after reliability figures because Temporal was in place from the start.

### [SproutMe cuts its per-merge integration tests by 93% by running its dbt pipeline on DuckDB in CI](https://duckdb.org/2026/11/24/sproutme-faster-pipeline-testing.html)

**DuckDB** · 24 Nov 2026 · *Data pipelines*

The AI marketing startup points the same Dagster extraction and dbt medallion models at a local DuckDB file for development and CI, while production stays on BigQuery. Across 88 CI runs, the median integration-test step fell from 10.65 minutes to 0.76, and on test accounts a full dbt backfill dropped from about 180 to 105 seconds and a daily incremental build from about 300 to 121 seconds. Tests compare selected model outputs against committed golden files, and keeping the two engines consistent needed small adjustments such as forcing UTC to match BigQuery's timestamp handling. The authors stress that the figures describe this development workflow rather than general engine speed, and the setup is only a month or two old.
