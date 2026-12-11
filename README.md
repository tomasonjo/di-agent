# di-agent

Turns a Neo4j graph produced by Document Intelligence into an [Aura Agent](https://neo4j.com/docs/aura/aura-agent/) that answers questions over the documents, then benchmarks it.

## How the graph is built

1. **Document Intelligence builds the graph.** It reads the PDFs, including OCR for scanned pages, and writes one graph to Neo4j:
   - **Documents and passages.** Each document is split into passages (chunks) linked in reading order. Every passage keeps its page, heading path, chunk type and caption, and has an embedding.
   - **Entities.** Typed entities and the relationships between them are extracted from the passages. Each entity links back to the passages it came from.
2. **`prepare_graph.py` adds what the agent's tools need** (step 1 below):
   - **Full-text indexes** over passage text and over entity names plus aliases, for keyword search.
   - **A vector index** over the passage embeddings, created if it is missing.
   - **Merged duplicates.** Entities whose names are the same written differently are merged, keeping the other spellings as aliases.

The resulting graph looks like this:

```
(:__Entity__:<Type>)-[:__NODE_TO_CHUNK__]->(:__Chunk__)-[:__CHUNK_TO_DOCUMENT__]->(:__Document__)
(:__Chunk__)-[:__NEXT_CHUNK__]->(:__Chunk__)
(:__Entity__)-[<domain relationships>]->(:__Entity__)
```

None of the domain is hard-coded. Entity types, name properties, relationships, chunk properties, the vector index and the embedding model are all read from the database.

## Pipeline

```bash
python prepare_graph.py --env creds.txt --indexes          # once per database
python build_agent.py   --env creds.txt --name "My Agent" --test
python build_agent.py   --env creds.txt --name "My Agent" --deploy --organization-id <org> --project-id <project>
python evaluate.py      --organization-id <org> --project-id <project> --agent full=<agent-id> --questions questions.json
```

`--env` is the credentials file Aura gives you when you create the instance (`NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `NEO4J_DATABASE`, `AURA_INSTANCEID`). Deploying and evaluating go through `neo4j-cli aura agent`, which uses the Aura API credential it has stored. The scripts need the `neo4j` Python driver.

### 1. `prepare_graph.py`: get the graph ready

- Checks the schema: required labels and relationships, chunks with embeddings, and entities linked to chunks.
- `--indexes` creates or repairs the indexes the tools need:
  - `chunk_text_fulltext` on chunk text
  - `entity_fulltext` on every entity type's name property, plus `aliases`
  - the chunk vector index, if it's missing
- `--merge` lists entities of the same type whose names differ only in case, spacing, hyphenation, quotes or trademark signs. `--merge --apply` merges them, keeps the other spellings in an `aliases` list, and writes what it did to `merge-log.json`. Merging can't be undone. The `merge-log.json` in this repo records the merges applied to the clinical-trial graph.

### 2. `build_agent.py`: generate, test and deploy the agent

The script reads the graph, generates the system prompt and five tools, and writes the agent definition to `agents/<name>.json`.

| Tool | Type | What it does |
|---|---|---|
| `keyword_search` | Cypher template | Full-text search over either index, chosen with `index`. Passages: ranked excerpts, with filters for document, entity, section and chunk type. An empty query plus an entity filter lists that entity's passages. Entities: fuzzy name lookup returning the exact stored name, type, properties, documents and related entities. |
| `vector_search` | similarity search | Semantic search over all passages. Returns 10 with text, metadata and extracted entities. It can't be filtered. |
| `similar_passages` | Cypher template | Semantic search starting from a passage's stored embedding. With filters it ranks every passage that passes them exactly, by cosine similarity; without filters it uses the vector index. |
| `read` | Cypher template | Full passage text by chunk id, with neighbouring passages, or a page range of one document. |
| `query_graph` | text2cypher | Everything structured: profiles, relationships, counts, rankings, multi-hop questions and document overviews. |

Options:

- `--notes-file` appends domain caveats to the prompt.
- `--test` runs every tool query, in every mode, against the database and refuses to deploy if one fails.
- `--deploy` creates the agent, or replaces the one with the same name.
- Two comparison agents use the same graph description, caveats and answer rules, with a single tool:
  - `--baseline`: text2cypher only.
  - `--vector-only`: plain vector search returning passage text, document, page and section, with no graph enrichment.

Filtered semantic search starts from a stored passage embedding because of two limits:

- Aura's similarity-search tool takes no filter parameters.
- With Vertex AI embeddings, embedding the question inside Cypher needs a short-lived OAuth token.

If the embedding model isn't one Aura Agents supports, the agent gets no semantic tools.

### 3. `evaluate.py`: benchmark agents against each other

The script asks every question to every agent, and an LLM judge (Claude Sonnet 5.5, `claude-sonnet-5-5`) grades each answer as it arrives. A question file is a JSON list of entries like this:

```json
{"id": "sample-size", "kind": "passage",
 "q": "In protocol NCT05603754, what total sample size was planned?",
 "facts": ["The planned total sample size is 550"],
 "answer": "optional reference answer, written from the source",
 "forbid": ["optional note on what an invented answer looks like"]}
```

`facts` are the key facts a correct answer must state, checked against the source by hand. The judge grades each answer:

- **Per key fact:** correct, wrong (another value given, or the fact used in the wrong role) or missing.
- **Wrong claims:** statements that contradict the key facts, such as a wrong count or an extra item in a list.
- **Verdict:** correct, partial, incorrect or declined.

The score is the share of key facts stated correctly. A failed run scores 0, and an answer counts as fully correct when the verdict is correct.

The report shows the score per question and per kind, verdicts and wrong claims per agent, and tokens and latency (median, mean, p90, max). It also compares every agent with the first on the same questions. Latency is the wall time of one `neo4j-cli aura agent invoke` call. It includes CLI overhead and doesn't count time spent waiting out rate limits.

Runs can be resumed:

- Each answer is saved to `--out` as soon as it's graded.
- Running the same command again asks only the questions that are missing or failed. An agent redeployed with a new id is re-asked.
- If Aura keeps returning rate-limit errors for longer than `--max-wait` minutes, the run stops and can be resumed later.
- `--report <files...>` prints the report for saved results without asking anything.
- `--regrade <file>` grades saved answers that have no grading yet, for example after a judge error. A normal rerun does this too.

#### Judge setup

- Requests use structured output and server-side refusal fallback (`fallbacks: "default"`).
- It needs `pip install anthropic` (2.x) and Claude API credentials: `ANTHROPIC_API_KEY` in the environment or in `.env`, or an `ant auth login` profile.
- The client asks for gzip responses, because older Brotli packages (such as Anaconda's 1.0.9) can't decode the API's Brotli responses.
- Citations are not checked, because the judge doesn't see the documents.
