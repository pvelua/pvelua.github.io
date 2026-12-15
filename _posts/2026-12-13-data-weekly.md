---
title: "Data and Orchestration Weekly — 13 December 2026"
date: 2026-12-13
categories: [data]
summary: "Chroma Cloud goes read-only ahead of its shutdown, and Pinecone details speculative writes that cut filtered-mutation apply time 229x."
item_count: 6
tags: [vector-stores, production-engineering, serving, rl-infrastructure, retrieval, evaluation]
---

### [Chroma Cloud stops accepting writes, with reads ending on 22 December](https://www.trychroma.com/cloud-wind-down)

**Chroma** · 7 Dec 2026 · *Vector stores*

Under a wind-down notice Chroma published on 23 October, its hosted service became read-only on 7 December: applications can no longer create, update or delete data, and on 22 December the service stops answering reads altogether. Customers are told to finish exporting and validating their data before then, confirm nothing still calls Chroma Cloud endpoints, and remove or rotate the credentials stored in their applications. The open-source database is unaffected and stays under Apache 2.0, with Replit named as a continuing contributor. The notice gives no reason for closing the managed service, and the hard read cut-off leaves teams that have not yet migrated about two weeks.

### [Pinecone parallelizes filtered updates and deletes without giving up write ordering](https://www.pinecone.io/blog/materialized-writes/)

**Pinecone** · 11 Dec 2026 · *Production engineering*

Updates and deletes by metadata used to evaluate their filter inside Pinecone's single-threaded apply loop, so one large mutation could leave every write behind it waiting and stretch the lag before queries saw fresh data. The request handlers now resolve the filter and expand the change into plain upserts ahead of time against a snapshot, a guess that held for 99.3% of production traffic; at apply time the loop checks row versions written since that snapshot, re-merges only rows that changed, and re-runs the full filter only after a flush or for writes matching more than 1,000 rows, together 0.37% of decisions. Average serial apply time for these operations fell from 222 ms to 0.97 ms over a week of side-by-side production traffic, which let Pinecone quadruple the default limit to 2 million updated rows per second per namespace. The lab throughput comparison comes from a small development cell, and writes above the 1,000-row cap still take the old, slower path.

### [vLLM's sleep mode now hands colocated RL trainers almost the whole GPU](https://vllm.ai/blog/2026-12-07-sleep-whole-gpu)

**vLLM blog** · 7 Dec 2026 · *Serving and RL infrastructure*

When an inference engine shares GPUs with a trainer, whatever it keeps while asleep is memory the trainer loses; for DeepSeek-V4.1-Flash on a GB300 node, vLLM's existing sleep left up to 16,730 MiB on one GPU. Engineers from Alibaba Cloud, Inferact and NVIDIA brought that to 3 MiB by stopping stray CUDA contexts, locking host-side weight backups, checkpointing each worker's remaining GPU state to host memory through the CUDA driver, and removing a 128 MiB driver residue. After the first cycle, sleep takes 3 to 6 seconds and wake 4 to 7, against several minutes to reload weights and recapture graphs on a restart, with gsm8k accuracy unchanged within noise; the freed memory let a 46B trainer double its micro-batch for 6 to 7% more throughput. Only single-node tensor parallelism on driver 610 works from main today, expert-parallel and multi-node setups still need fork patches and open NCCL pull requests, and the merged path disables custom all-reduce, which slows decode by 41% at concurrency 1.

### [Weaviate 1.41 turns decision models into rerankers that judge a statement](https://weaviate.io/blog/decision-models-as-rerankers-in-weaviate)

**Weaviate** · 10 Dec 2026 · *Retrieval*

Two new reranker modules call TypeSafe AI's Jev and OpenAI's Decisions API, so instead of scoring relevance to a query the rerank step asks how likely a written condition is to hold for each retrieved object, such as whether a support ticket signals churn, and returns that probability as the score. Because both models accept images, the condition can be checked against a stored image property without embedding it or re-indexing. On the NevIR negation benchmark, pairwise accuracy was 18% for vector search alone, 62% for Cohere Rerank 5 Pro, 65% for OpenAI's model, 71% for Voyage rerank-3 and 80% for Jev, though Voyage stayed ahead of Jev on plain relevance in FIQA (0.559 against 0.523 nDCG@10). Only yes-or-no predicates are supported for now, and the model reads every result the search returns, so cost scales with the result limit.

### [Expedia writes each agent evaluator once and runs it in CI and on live traffic](https://www.langchain.com/blog/evaluation-of-agentic-products-powered-by-langsmith-at-expedia-group)

**LangChain** · 11 Dec 2026 · *Agent evaluation*

Expedia Group retired a central evaluation service that every new agent and metric had to queue behind, and moved evaluation into each agent team's own repository on top of LangSmith. Evaluators are pure functions of an agent's input and output, so the same code scores development runs, gates every pull request against a held-out test set, and grades sampled production traces under the same feedback keys, keeping offline and online numbers comparable. LLM judges only assign labels while code computes every rate and threshold, judges run a stronger model from a different family than the agent and must be calibrated against human labels before they can block a release, and low-scoring production traces are reviewed and folded back into the datasets. The authors call their results directional and give no accuracy, regression or cost figures.

### [LlamaIndex lets teams build their own ground truth to score document parsing on real files](https://www.llamaindex.ai/blog/introducing-evaluate-run-your-own-document-ai-evals)

**LlamaIndex** · 9 Dec 2026 · *Pipeline evaluation*

Evaluate, a new part of LlamaParse, drafts reference output for a team's own sample documents, which reviewers correct and then lock so every later run is scored against the same baseline. Parse runs are scored separately for tables, text, formatting, element position and charts, with missed elements and a side-by-side diff, while Extract runs get a field-level Value F1. Each run also shows its credit cost, so the point is to decide whether a pricier tier fixes errors a pipeline actually cares about. It scores LlamaParse's own tiers and configurations rather than rival parsers, and the drafted ground truth still needs careful human review, since a mistake there makes correct output look wrong.
