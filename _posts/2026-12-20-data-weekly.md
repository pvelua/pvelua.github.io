---
title: "Data and Orchestration Weekly — 20 December 2026"
date: 2026-12-20
categories: [data]
summary: "MCP's Swift SDK reaches 1.0 with Apple engineers as maintainers, and a new benchmark finds agents rarely finish a multi-day back-office job cleanly."
item_count: 7
tags: [mcp, agent-evaluation, benchmarks, serving, vector-stores, postgres, production-engineering]
---

### [MCP's Swift SDK reaches 1.0 and Tier 1 with Apple engineers among its maintainers](https://blog.modelcontextprotocol.io/posts/swift-sdk-tier-1/)

**Model Context Protocol blog** · 17 Dec 2026 · *Protocols*

A library that began as a community project in February 2025 is now the seventh official MCP SDK with full support status, after Apple staff joined as maintainers in October and wrote most of the new code in this release. Version 1.0 implements the stateless July 2026 specification while still serving older clients from the same server code, passes every conformance test that counts toward the tier, and runs on Linux as well as Apple's platforms. The status commits the team to supporting each new spec version by its release day, which makes native apps a dependable place to host MCP clients and servers. Moving from 0.x requires code changes, macOS 15 or iOS 18 is the minimum, Windows is not supported, and the SDK leaves checking tool arguments against the declared schema to the developer.

### [BackOfficeBench tests whether agents can hold down an office job for several days](https://www.llamaindex.ai/blog/introducing-backofficebench)

**LlamaIndex** · 14 Dec 2026 · *Agent evaluation*

Instead of scoring isolated tasks, this public benchmark drops an agent into one of 20 simulated companies for three to six working days, where it must infer unwritten rules from past records and live with its own earlier decisions. A deterministic checker compares the company's records with what each day required, including changes the agent should not have made. The best of 23 models, Gemini 4 Neon, got 48 of 71 days fully right but completed only 5 of the 20 assignments without a failed day. Misjudged rules and misread job scope made up 64% of the 206 failures reviewed, and telling agents which checks they had failed lifted the daily pass rate from 13% to 30% in a five-model comparison. The companies are synthetic, and LlamaIndex sells document tooling aimed at this kind of work.

### [LangChain's raven-1 reads whole agent trajectories cheaply enough to grade every run](https://www.langchain.com/blog/how-we-built-raven-1-million-token-trajectories)

**LangChain** · 16 Dec 2026 · *Agent evaluation*

To evaluate runs too long for a judge's context window, raven-1 splits the job: a 70-million-parameter model scans the full trajectory, up to 5 million tokens, and picks the chunks relevant to the questions, then a pruned mixture-of-experts model answers them all in one pass and points to the supporting messages. On LangChain's internal test set it scored 77.3 at a modeled $1.14 per 1,000 trajectories, against 85.3 at $497 for Claude Opus 5.5. That gap could let teams check all production traffic rather than a sample. Two decision models, a long-context version of Jev and Liquid's d1.3-ultra, scored higher overall at greater cost, about a quarter of the evidence passages raven-1 returned did not match the reference, and the benchmark covers only LangChain's own agents.

### [TikTok explains how it runs vLLM-GR for live product retrieval](https://vllm.ai/blog/2026-12-16-vllm-gr-onetrans-production-serving)

**vLLM blog** · 16 Dec 2026 · *Serving*

Three weeks after vLLM-GR was announced, TikTok's e-commerce team has published how it uses the engine in production, where one model turns a few thousand tokens of user history into roughly 1,000 candidate items. Requests are routed by user ID so repeat visitors reach warm caches, GPUs in a server share cached prefixes through host memory, and under overload the newest requests are served first while expired ones are dropped. The result cache answers 30 to 50% of requests without running the model, and the team estimates that both caches together avoid prefill for 55 to 80% of input tokens. In a single-GPU test with a randomly initialized model, replacing HTTP and JSON with packed gRPC cut mean round-trip latency from 152 ms to 114 ms. The batching layer and shared host cache still live in TikTok's own branch and have not reached the main project.

### [Weaviate 1.41 isolates teams on one cluster and caps the disk reads behind compressed search](https://weaviate.io/blog/weaviate-1-41-release)

**Weaviate** · 15 Dec 2026 · *Vector stores*

Last week's digest covered this version's decision-model rerankers; the full release notes add namespaces, a preview feature that gives each team or customer its own collections, users and roles on a shared cluster. A new rule also ties the number of candidates re-checked against full vectors to the size of the result, removing a cliff where raising a query's limit from 20 to 21 took disk reads from 20 to 168 at default settings on two quantizers. Centering, now available for 1-bit rotational quantization, matched the uncentered version's recall on a million-vector set with a seventh of the re-check budget. Some existing collections will rescore fewer candidates after upgrading, shards using centered 1-bit compression cannot be opened by 1.40, and namespaces need a license key and a new cluster.

### [pg_pinecone 0.15 cuts peak memory for large Postgres vector index builds about twentyfold](https://www.pinecone.io/blog/pg-pinecone-v0-15/)

**Pinecone** · 17 Dec 2026 · *Vector stores*

When a table is too big for the ordinary in-memory build, Pinecone's open-source Postgres extension now trains on a sample and keeps only compressed vectors in memory while it encodes the rest. In Pinecone's test on 10 million 768-dimension vectors, peak build memory fell from 32.5 GB to 1.6 GB for about 10% more build time, with recall@10 at 0.989 against 0.990. Narrowly filtered queries, answered directly from the index since version 0.14, dropped from 96–143 ms to 16–25 ms at the median, with recall slipping from 1.000 to 0.994. Because Postgres hosting is usually priced by machine size, a lower build peak can spare teams an instance upgrade; the figures are the vendor's own, and only PostgreSQL 17 and 18 are supported.

### [Sprinto rebuilds terabyte-scale data sync on Temporal, one retryable stage at a time](https://temporal.io/blog/how-we-built-durable-terabyte-scale-data-sync-with-temporal)

**Temporal** · 17 Dec 2026 · *Production engineering*

The compliance platform pulls customer data from more than 300 integrations into a database of over 3 TB, and its old job queue restarted a failed sync from the first API call. Splitting each sync into separately retried stages that hand data over through S3 fixed that, then exposed new limits: transfers that outlasted heartbeats, a JavaScript string-length cap, and long fetches that half-hourly deploys kept killing before they could finish. Compression, line-delimited streaming, smaller stages and dedicated workers for heavy customers addressed those in turn, and bulk writes took one sync from about 257,000 database queries to 1,500. The system now runs about 380,000 workflows a day, and about 19% of syncs recover from transient failures. Sprinto says failures fell about 2.5 percentage points a month during the migration but does not give the starting or final rate.
