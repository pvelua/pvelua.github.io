---
title: "Data and Orchestration Weekly — 6 December 2026"
date: 2026-12-06
categories: [data]
summary: "DuckDB arrives in Amazon Athena with a scale-out extension, and Pinecone details its live migration off 77 Postgres databases to FoundationDB."
item_count: 6
tags: [duckdb, analytical-engines, vector-stores, foundationdb, model-routing, embeddings, agent-improvement]
---

### [DuckDB becomes a managed engine inside Amazon Athena and gains a scale-out extension](https://duckdb.org/2026/12/01/duckdb-scales.html)

**DuckDB** · 1 Dec 2026 · *Analytical engines*

At AWS re:Invent, DuckLabs announced that Amazon Athena can now run queries on DuckDB as a managed service, in preview with general availability planned for 2027. Alongside it comes DuckDB Scales, an extension that lets the normally single-node engine spread work horizontally across machines for workloads above 100 TB; it debuts inside Athena, with an open-source release promised for the first half of 2027. New Athena and Redshift extensions, published through the AWS service repository, let a local DuckDB reach those services directly. It is the first concrete product from the DuckLabs move to AWS announced in August, though the post gives no pricing, benchmarks or preview limits.

### [Pinecone moves its serverless data plane off 77 Postgres databases to FoundationDB, live](https://www.pinecone.io/blog/postgres-to-foundationdb/)

**Pinecone** · 30 Nov 2026 · *Production engineering*

Pinecone's serverless metadata once sat in roughly 77 managed Postgres databases across AWS, GCP and Azure; the last was deleted at the end of September, with bulk data moved to object storage and the remaining metadata to self-hosted FoundationDB without stopping writes, at about a twentieth of the former cost. The core migration rule was that in any phase a write lands in exactly one database while reads may fall back to the other, avoiding dual-write reconciliation; the most critical mappings moved one index at a time, with the longest recorded write pause on a live index about three and a half seconds. The account is candid about what went wrong: an operator bug deleted every storage pod at once and left one GCP cluster down for about 25 minutes, and an over-parallel backfill tripped FoundationDB's write throttling for about four minutes. Postgres still won single-key reads by 1.4 to 2 times, and the team built a read-only SQL shell on Apache DataFusion to replace the psql habits they lost.

### [vLLM Semantic Router 0.5 routes coding-agent traffic and records the cost of every decision](https://vllm.ai/blog/2026-12-02-v0.5-vllm-sr-ariadne-release)

**vLLM blog** · 2 Dec 2026 · *Model routing*

The Ariadne release replaces separately trained classifiers with a single decision model that answers typed routing questions with probabilities, the default variant running on a CPU, and a new connect command wires Claude Code, Codex or Pi through the router so each call is tagged as main loop, subagent or compaction and can be sent to a different model. The router now serves the API itself with Envoy optional, one bundled runtime replaces three inference backends, and a masking plugin swaps personal data for placeholders before a provider sees it. Every routing record carries its cost against a stated baseline, and shadow dispatch plus a recipe lab test alternative routes before a person promotes them. It is a breaking release that needs a config migration, and Ascend NPU support is not yet validated.

### [Weaviate shows how to swap embedding models in place without a mid-migration quality slump](https://weaviate.io/blog/migrating-embeddings-in-place)

**Weaviate** · 2 Dec 2026 · *Retrieval*

Upgrading an embedding model normally means holding two full sets of vectors, and serving a half-migrated collection by merging results with reciprocal rank fusion cost up to about 40% of NDCG@10 in Weaviate's tests. Its reference z-score fusion instead encodes each query with both models, scores it against a small sample of documents embedded both ways (5,000 in the experiments), and rescales every hit by that sample's mean and spread so the two result lists can be merged on one scale. Across four corpora the worst dip during migration was 2.0% on SCIDOCS and 7.1% on the 8.8-million-document MS MARCO, which a larger reference set narrowed to 3.4%. The price is a second query encoding and a few milliseconds of brute-force scoring; it ships as a technique with example code over two named vectors rather than a built-in feature.

### [Atlan replaces Spark and StarRocks with DuckDB on S3 and cuts serving costs about 40%](https://duckdb.org/2026/12/01/atlan-metadata-platform-duckdb.html)

**DuckDB** · 1 Dec 2026 · *Data platforms*

The metadata and lineage company now runs its processing inside Python workers on Kubernetes and Temporal, with DuckDB reading Parquet and Iceberg tables straight from S3, after Spark pipelines kept growing in cost and failing on memory. Volumes run to hundreds of millions of rows on a typical day and billions on the busiest. In October it shut down its StarRocks clusters in favour of an in-house DuckDB service on ephemeral compute with an isolated instance per tenant, at roughly 40% lower cost, and it is replacing ClickHouse for trace storage the same way. Atlan's patches for spilling string-heavy aggregates to disk and caching evicted S3 blocks locally landed in DuckDB 2.0, though the speed gains over Spark are described rather than measured.

### [LangSmith Engine can now chase a stated business outcome instead of generic fixes](https://www.langchain.com/blog/goal-oriented-agent-improvement-langsmith-engine)

**LangChain** · 3 Dec 2026 · *Agent improvement*

Engine, LangChain's persistent agent that mines production traces for improvements, now accepts Goals written in plain language, such as resolving more tickets on the first try, from LangSmith or a Slack message. It helps choose a metric, checks whether that signal already exists in traces or feedback, and can open a pull request to record the outcome on traces when it does not, then focuses its investigations on comparing runs that succeeded with those that did not. In LangChain's own design agent it traced abandoned video projects to small edits that regenerated the whole video, proposed a scoped fix and checked it against a regression set. Engine is free for new LangSmith Plus users through the end of the year, and the post offers no aggregate results beyond that example.
