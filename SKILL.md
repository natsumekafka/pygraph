---
description: Implement, test, and evaluate a focused GraphRAG system for
  question answering over Python repositories and Jupyter notebooks. Use
  this skill when working on the user's GraphRAG code-repository
  research project.
name: graphrag-code-qa-research
---

# GraphRAG Code Repository QA --- Agent Implementation Skill

## 1. Mission

Build a small, reproducible research prototype for **question answering
over Python code repositories and Jupyter notebooks using GraphRAG**.

The system must answer questions about: - Python modules, classes,
functions, methods, imports, inheritance, and function calls. - Jupyter
notebooks (`.ipynb`), including code cells and their relationships to
Python symbols where feasible. - The location of evidence in the
repository, with file paths and line ranges.

The research focus is one proposed improvement:

> **Query-intent-conditioned, relation-aware graph retrieval:** infer
> the relationship type and traversal direction relevant to a question,
> then constrain graph expansion accordingly.

This is a research hypothesis, not a claim of novelty. Do not describe
it as novel until a literature review establishes that.

The implementation should remain intentionally small. Prefer a correct,
measurable baseline and one isolated improvement over a feature-rich
platform.

## 2. Non-negotiable operating rules

1.  **Inspect before editing.** Read the existing project structure,
    relevant source files, tests, configuration, and dependency
    declarations before changing code.
2.  **Preserve working behavior.** Avoid broad rewrites. Make the
    smallest change that supports the research objective.
3.  **Do not invent repository facts.** If a symbol, relation,
    dependency, or behavior cannot be established from source, mark it
    unresolved.
4.  **Keep source provenance.** Every extracted chunk and retrieved
    evidence item should retain repository, file path, and line range.
    Notebook evidence must also retain notebook path and cell index.
5.  **Separate implementation from evaluation.** Do not tune on the test
    set. Keep dataset splits fixed and record model/configuration
    versions.
6.  **Use deterministic settings where possible.** Fix random seeds,
    retrieval parameters, embedding model, and generation model for each
    experiment.
7.  **Do not add infrastructure without a demonstrated need.** The
    default implementation should use local libraries and files; no
    distributed services are required.
8.  **Do not silently swallow failures.** Log parse, indexing,
    embedding, and retrieval failures with enough context to reproduce
    them.
9.  **Do not overstate answer confidence.** If evidence is missing or
    insufficient, return an explicit abstention rather than fabricate an
    answer.
10. **Explain every material design decision** in code comments or
    project documentation when it affects retrieval correctness or
    experimental validity.

## 3. Research question and hypothesis

### 3.1 Research question

Does conditioning graph expansion on the relationship implied by a code
question improve evidence retrieval and answer quality compared with: -
Vector-only RAG; and - Basic GraphRAG that expands graph neighbors
without relation-aware constraints?

### 3.2 Hypothesis

For questions that ask about explicit code relationships (such as what a
function calls, what a module imports, or what a class inherits from),
restricting graph traversal to the relevant relation type and direction
should reduce irrelevant context and improve retrieval precision without
materially reducing recall.

### 3.3 Independent variable

Retrieval strategy:

-   **B0 --- Direct Graph Lookup:** resolve explicit symbol names in the
    query directly to graph nodes and traverse the requested relation
    without vector seeds (deterministic lower-bound baseline for explicit
    symbol-relation questions).
-   **B1 --- Vector RAG:** retrieve chunks by vector similarity only.
-   **B2 --- Basic GraphRAG:** vector retrieval followed by unfiltered
    graph expansion.
-   **P1 --- Relation-Aware GraphRAG:** vector retrieval followed by
    query-intent-conditioned graph expansion.

Keep the parser, corpus, chunking, embedding model, generation model,
prompt, token budget, and evaluation questions identical across these
strategies.

### 3.4 Research contribution boundary

The proposed contribution is limited to the retrieval policy: 1.
Identify the likely query intent (including an explicit `GLOBAL` intent
hook reserved for future adaptive routing). 2. Map the intent to a
relation type, traversal direction, and hop limit. 3. Expand from
retrieved seed entities using only permitted edges. 4. Rank and select
evidence chunks under a fixed context budget.

Do not introduce BM25 fusion, a reranker, community detection, agentic
workflows, fine-tuning, or a second learned classifier into the main
proposed method (P1). These would add confounding variables and dilute
the research question.

------------------------------------------------------------------------

## 4. Scope

### 4.1 In scope

-   Python source files (`.py`).
-   Jupyter notebooks (`.ipynb`).
-   Scope-aware static extraction using Python AST and two-pass
    symbol/import resolution.
-   Notebook cell extraction and source mapping.
-   A directed multi-relation knowledge graph (`MultiDiGraph`) with typed
    relations and explicit resolution status.
-   Vector retrieval over code chunks.
-   Comparable retrieval strategies (B0, B1, B2, P1).
-   Interactive HTML graph and retrieval-trace visualization
    (`scripts/visualize_graph.py`) for inspecting resolved vs. unresolved
    edges and comparing B2 vs. P1 expansion paths.
-   Evidence-grounded answer generation.
-   Explicit abstention for unsupported or out-of-domain questions.
-   Offline evaluation on a manually verified question set.
-   Reproducible experiment configuration and result export.
-   Forward-compatible interfaces (`GLOBAL` intent and unified
    `RetrievalResult`) to support a future 6-month capstone extension on
    adaptive query routing and hierarchical `CONTAINS`-tree
    summarization.

### 4.2 Out of scope for the first research version

Do not implement these unless the user explicitly changes the scope:

-   Multi-language parsing.
-   Runtime tracing or dynamic call-graph construction.
-   Full Python name/type resolution.
-   Perfect resolution of aliases, reflection, monkey-patching, or
    dynamic imports.
-   Neo4j or a distributed graph service.
-   Qdrant or a hosted vector database.
-   Community detection and global community summaries.
-   Agentic or multi-agent retrieval.
-   Fine-tuning or training a language model.
-   A cross-encoder reranker.
-   BM25 as part of the proposed method.
-   Authentication, multi-user tenancy, deployment infrastructure, or
    production UI.
-   Automatic generation of ground-truth evaluation labels.

A simple CLI or minimal API is sufficient for research experiments.
Build a UI only if it already exists and can be preserved with little
effort.

------------------------------------------------------------------------

## 5. Initial repository reconnaissance

Before implementing anything, perform a structured audit.

### 5.1 Inspect

Read: - Project tree and package layout. - Dependency files
(`pyproject.toml`, `requirements*.txt`, lockfiles). - Existing entity
and relation models. - Python parser. - Notebook parser. - Graph schema
and graph builder. - Chunking and embedding code. - Vector-store
adapter. - Retrieval engine. - Prompt and answer-generation code. -
Existing tests and sample repositories. - Index persistence and
incremental-update logic.

### 5.2 Produce a short audit report

Record: - What already works. - What can be reused without
modification. - Bugs that directly affect graph correctness or
experiment validity. - Missing interfaces. - Tests that currently pass
or fail. - The smallest implementation sequence.

Do not rewrite the system merely to match this document. Adapt the plan
to the actual codebase and preserve useful existing abstractions.

### 5.3 Known risks to verify in the current code

These are audit prompts, not assumptions. Confirm each against the
current source before changing anything:

-   Does function-call extraction accidentally include calls inside
    nested functions, classes, or lambdas?
-   Are attribute calls reduced to the final method name, losing
    receiver/scope information?
-   Are `IMPORTS` and `INHERITS` targets resolved to graph entity IDs or
    left as raw strings?
-   Can the graph store multiple relation types between the same ordered
    pair of nodes?
-   Does graph traversal mix incoming and outgoing edges or ignore
    relation types?
-   Are reported traversal distances actual BFS distances or merely
    result-list positions?
-   Are notebook cell IDs unique across a repository?
-   Are notebook cell indices and source line ranges preserved?
-   Does incremental indexing remove stale chunks after source files
    change or disappear?
-   Can an indexing failure leave metadata marked as successfully
    indexed?
-   Are parser instances initialized with the final repository
    name/path?
-   Does vector retrieval still run when lexical or graph retrieval
    returns no hits?
-   Do any existing async/mock tests hang (for example in
    `test_hybrid_search.py` due to unmocked ChromaDB/Ollama or thread
    locks)?

Fix only confirmed issues that affect the agreed scope. Add a regression
test for each confirmed bug.

------------------------------------------------------------------------

## 6. Target architecture

Use the smallest architecture compatible with the existing repository.

``` text
Repository
  |
  +-- .py files --------------------+
  |                                 |
  +-- .ipynb files --> Notebook ----+--> Parser / Extractor
                                         |
                                         +--> Entities
                                         +--> Typed Relations
                                         +--> Code Chunks
                                                  |
                     +----------------------------+------------------+
                     |                            |                  |
                 Graph Index                Vector Index       Metadata
                 NetworkX                   ChromaDB           SQLite
                     |                            |                  |
                     +----------------------------+------------------+
                                                  |
                                               Retriever
                                                  |
                           +----------------------+-------------------+
                           |                      |                   |
                       Vector RAG           Basic GraphRAG      Relation-Aware
                           |                      |              GraphRAG
                           +----------------------+-------------------+
                                                  |
                                           Evidence Assembly
                                                  |
                                           Answer Generation
                                                  |
                                      Answer + File/Line Citations
```

### 6.1 Recommended implementation choices

Use existing project dependencies if they are already suitable.
Otherwise prefer:

  -----------------------------------------------------------------------
  Concern                 Default choice          Reason
  ----------------------- ----------------------- -----------------------
  Python parsing          `ast`                   Built into Python;
                                                  adequate for static
                                                  structure

  Notebook parsing        `nbformat`              Standard notebook
                                                  format support

  Graph                   NetworkX `MultiDiGraph` Local, preserves
                                                  multiple relation types
                                                  between the same node
                                                  pair without
                                                  overwriting

  Vector store            Existing store;         Minimal local vector
                          otherwise ChromaDB      retrieval

  Metadata                Existing store;         Persistent chunk and
                          otherwise SQLite        provenance metadata

  Retrieval               Python implementation   Easy to inspect and
                                                  reproduce

  Tests                   `pytest`                Focused regression and
                                                  evaluation tests
  -----------------------------------------------------------------------

Use `MultiDiGraph` as the standard graph representation because a single
ordered pair of entities can legitimately share multiple relations (for
example, an enclosing function/class that both `CONTAINS` and `CALLS` a
nested helper). Ensure all downstream graph operations (`subgraph`,
community utilities, and `visualize_graph.py`) iterate over multi-edges
safely.

### 6.2 Core data model

Adapt names to the existing project, but preserve equivalent
information.

**Entity** - `id`: stable unique identifier. - `name`: symbol or cell
name. - `entity_type`: `MODULE`, `CLASS`, `FUNCTION`, `METHOD`,
`NOTEBOOK`, `NOTEBOOK_CELL`, or another explicitly supported type. -
`repo_id`. - `file_path`. - `qualified_name`, when known. -
`start_line`, `end_line`, when applicable. - `cell_index`, for notebook
cells. - `docstring`, when available. - `metadata`: serializable parser
metadata.

**Relation** - `source_id`. - `target_id`. - `relation_type`. -
`direction`: represented by source-to-target orientation. -
`resolution_status`: `RESOLVED`, `UNRESOLVED`, or `AMBIGUOUS`. -
`metadata`: line number, raw target expression, import alias, etc.

**CodeChunk** - `id`. - `repo_id`. - `file_path`. - `content`. -
`start_line`, `end_line`. - `entity_ids`. - `cell_index` when from a
notebook. - `embedding_id` or vector-store key. - `content_hash`.

Never create a resolved graph edge to an arbitrary entity just because
its short name matches. Preserve unresolved references explicitly.

------------------------------------------------------------------------

## 7. Parsing and graph construction

### 7.1 Entity extraction

At minimum extract: - Module. - Class. - Function. - Method. -
Notebook. - Notebook cell.

Use stable IDs that distinguish repository, file, scope, and symbol.
Avoid IDs based only on a short symbol name.

A recommended conceptual ID format is:

``` text
<repo_id>::<relative_file_path>::<qualified_symbol_name>
```

For notebook cells:

``` text
<repo_id>::<notebook_path>::cell::<cell_index>
```

Normalize path separators so IDs remain stable across operating systems.
Do not include absolute machine-specific paths in IDs if a
repository-relative path is available.

### 7.2 Required relation types

Use these initial relation types:

  -----------------------------------------------------------------------
  Relation                Meaning                 Typical direction
  ----------------------- ----------------------- -----------------------
  `CONTAINS`              A module/class/notebook container → member
                          contains a symbol or    
                          cell                    

  `CALLS`                 A function/method calls caller → callee
                          another function/method 

  `IMPORTS`               A module imports        importer → imported
                          another module or       target
                          symbol                  

  `INHERITS`              A class derives from a  child class → base
                          base class              class
  -----------------------------------------------------------------------

Keep relation semantics consistent throughout parsing, graph storage,
traversal, tests, and evaluation.

### 7.3 Call extraction

-   Walk only the current function/method body when collecting its
    direct syntactic calls.
-   Do not attribute calls from nested function/class bodies to the
    enclosing function.
-   Preserve the raw call expression and source line.
-   Preserve receiver information for attribute calls where possible
    (for example, `self.encoder.forward`).
-   Distinguish a syntactically observed call from a successfully
    resolved target.
-   Do not claim dynamic dispatch or runtime call certainty from AST
    alone.

For the first version, resolve targets conservatively using a **two-pass
module/scope symbol table** (never by matching a bare short name
globally across the repository): 1. Pass 1: build per-module symbol
tables (defined classes, functions, methods) and import binding tables
(module aliases, imported symbols, relative import levels). 2. Pass 2:
resolve calls within the enclosing class (`self.<method>`), same-module
definitions, and explicitly imported symbols/modules. 3. If several
targets match, mark `resolution_status = AMBIGUOUS` rather than
selecting one arbitrarily. 4. If no target can be established, retain
the relation with `resolution_status = UNRESOLVED` and raw target
metadata, and never invent a resolved target.

### 7.4 Import extraction

Support: - `import package.module` - `import package.module as alias` -
`from package.module import symbol` -
`from package.module import symbol as alias` - Relative imports,
preserving the relative level.

Resolve imports only where repository/package structure makes the target
unambiguous. Keep raw module and imported-symbol data for unresolved
cases.

### 7.5 Inheritance extraction

Extract base expressions from class definitions. Resolve only when the
base symbol maps unambiguously to a known class, using module and import
context where available. Keep unresolved base expressions in metadata.

### 7.6 Containment extraction

Create: - repository/file module → top-level class/function. - class →
method or nested class. - notebook → cell. - optionally cell → symbols
defined in that cell, if this can be represented without confusing
notebook scope with Python module scope.

Do not create duplicate containment edges.

### 7.7 Notebook extraction

For each `.ipynb`: - Parse notebook JSON using `nbformat` or an
equivalent validated parser. - Preserve notebook path and cell index. -
Include code cells in the initial code-indexing scope. - Preserve
markdown cells as context only if useful; do not treat prose as
executable code. - Parse code cells with AST independently. - Handle
syntax errors in cells without failing the entire notebook. - Preserve
cell-local line numbers and make clear that they are cell-relative. -
Store notebook-level and cell-level provenance. - Prevent entity ID
collisions between notebook objects and parsed symbols.

If symbols across notebook cells are linked, document the simplified
scope assumptions. Do not pretend notebook execution order or runtime
namespace is statically known.

------------------------------------------------------------------------

## 8. Chunking and indexing

### 8.1 Chunking principles

Prefer symbol-aware chunks over arbitrary fixed-size text windows: - A
function/method should normally form one chunk. - A class may form a
class-level chunk plus method chunks. - A module-level chunk may hold
imports, constants, and top-level statements. - Very large symbols may
be split into bounded subchunks while retaining the parent entity ID. -
Notebook code cells should retain cell identity and source location.

Avoid indexing the same large source region repeatedly unless the
retrieval design explicitly needs both parent and child chunks. If
parent and child chunks overlap, deduplicate during evidence assembly.

### 8.2 Chunk metadata

Every chunk must preserve: - repository ID; - relative file path; -
start/end line; - entity IDs; - symbol name and type, where available; -
notebook cell index, where applicable; - content hash.

### 8.3 Embeddings

-   Select one embedding model for the primary experiment.
-   Record its exact model identifier and version.
-   Keep chunking and embedding settings identical across B1, B2, and
    P1.
-   Do not change embedding model between retrieval strategies.
-   Cache embeddings and avoid recomputing unchanged chunks.
-   Handle empty or invalid chunks explicitly.

### 8.4 Index consistency

Indexing should be idempotent: - Re-indexing unchanged source should not
duplicate chunks or graph entities. - Changed files should replace stale
chunks and graph data for that file. - Deleted files should remove their
stale indexed data. - Failed indexing should not be recorded as a
successful completed index. - A partial failure should be visible and
recoverable.

Add tests for changed files, deleted files, repeated indexing, and
failed embedding/vector upsert.

------------------------------------------------------------------------

## 9. Query-intent-conditioned relation-aware retrieval

This is the central research method. Implement it as a separate
retrieval strategy so it can be compared cleanly against the baselines.

### 9.1 Query intent classes

Start with a transparent rule-based classifier. Support these initial
classes:

  -------------------------------------------------------------------------------
  Query intent      Example wording Relation      Direction      Default max hops
  ----------------- --------------- ------------- ------------- -----------------
  `CALLS_OUT`       "What functions `CALLS`       outgoing                      1
                    does `A.run`                                
                    call?"                                      

  `CALLED_BY`       "Which          `CALLS`       incoming                      1
                    functions call                              
                    `A.run`?"                                   

  `IMPORTS_OUT`     "What modules   `IMPORTS`     outgoing                      1
                    does                                        
                    `trainer.py`                                
                    import?"                                    

  `IMPORTED_BY`     "Which modules  `IMPORTS`     incoming                      1
                    import                                      
                    `utils.py`?"                                

  `INHERITS_FROM`   "What class     `INHERITS`    outgoing                      1
                    does `Child`                                
                    inherit from?"                              

  `SUBCLASSES`      "Which classes  `INHERITS`    incoming                      1
                    inherit from                                
                    `Base`?"                                    

  `CONTAINS`        "What methods   `CONTAINS`    outgoing                      1
                    are defined in                              
                    `Trainer`?"                                 

  `CONTAINER_OF`    "Which class    `CONTAINS`    incoming                      1
                    contains                                    
                    `train`?"                                   

  `SEMANTIC`        "Where is the   no relation   none                          0
                    loss            restriction                 
                    calculated?"                                

  `MULTI_HOP`       A question      relation      per step           2 by default
                    explicitly      sequence if                 
                    requiring a     identified                  
                    chain of                                    
                    relationships                               

  `GLOBAL`          "What is the    no relation   none                          0
                    overall         restriction                 
                    architecture of (route hook)                
                    this repo?"                                 

  `UNKNOWN`         Intent cannot   no relation   none                          0
                    be confidently  restriction                 
                    classified                                  
  -------------------------------------------------------------------------------

The table defines the first implementation, not a universal linguistic
rule. Add examples and tests for each supported intent.

### 9.2 Classifier behavior

The classifier should return a structured object, conceptually:

``` python
QueryPlan(
    intent="CALLS_OUT",
    relation_types=["CALLS"],
    directions=["out"],
    max_hops=1,
    confidence=0.90,
    target_symbol="Trainer.train",
)
```

Requirements: - Prefer high-precision rules over aggressive guessing. -
Match common English and Vietnamese relationship phrases if the system
is expected to accept both languages. - Detect explicit symbol/file
names when possible. - Recognize `GLOBAL` repository/architecture
overview queries so the plan carries `intent="GLOBAL"` (in the current
scope, `GLOBAL` safely falls back to semantic vector retrieval in the
main B1/B2/P1 comparison, while providing the exact routing hook for a
future hierarchical-summarization branch). - If the intent is uncertain,
fall back to semantic retrieval rather than applying an arbitrary graph
constraint. - Keep the classifier independent of the answer-generation
LLM in the primary experiment. - Log the generated query plan for
debugging and evaluation.

### 9.3 Seed retrieval and Direct Graph Lookup (B0)

-   **Direct Graph Lookup (B0):** When a query explicitly names a symbol
    and a relation intent, resolve `target_symbol` directly against the
    graph entity index and traverse the planned relation edges without
    vector search. If no entity matches, return an empty result (do not
    fall back to vector search in B0).
-   **Vector-seeded strategies (B1, B2, P1):** Use the exact same vector
    retrieval implementation across B1, B2, and P1: 1. Embed the
    question. 2. Retrieve top-k candidate chunks. 3. Map chunks to their
    associated entities. 4. Use those entities as graph seeds for B2 and
    P1 (supplemented by exact symbol matches when `target_symbol` is
    present).

Do not introduce a keyword gate that prevents vector search from running
when lexical or graph retrieval returns no hits.

### 9.4 Basic GraphRAG baseline (B2)

-   Start from the same vector seeds.
-   Expand graph neighbors without filtering relation type or direction,
    according to a fixed hop limit.
-   Use the same maximum number of expanded nodes and the same final
    context token budget as P1.
-   Deduplicate nodes/chunks.
-   Record traversed nodes and edges.

This baseline must be simple but fair. Do not intentionally weaken it.

### 9.5 Proposed Relation-Aware GraphRAG (P1)

1.  Classify the query and build a `QueryPlan`.
2.  Retrieve vector seed chunks using the shared vector retriever.
3.  Map seeds to graph entities.
4.  Select only edges allowed by the plan:
    -   relation type must match;
    -   direction must match;
    -   traversal depth must not exceed `max_hops`.
5.  For multi-hop plans, apply the relation sequence in order where
    possible.
6.  Collect evidence chunks associated with reached entities.
7.  Deduplicate and rank evidence.
8.  Enforce the same context budget used by B1 and B2.
9.  Return evidence plus a retrieval trace.

For `SEMANTIC` and `UNKNOWN`, use semantic vector retrieval without
forcing a relation traversal. This is important: a wrong relation
constraint can be worse than no constraint.

### 9.6 Traversal correctness

Implement traversal with an explicit BFS or equivalent bounded graph
traversal: - Maintain visited state using entity ID and, where
necessary, traversal state. - Track actual hop distance. - Respect edge
direction. - Respect relation type. - Avoid revisiting nodes
indefinitely. - Return the traversed path/edge metadata for
inspection. - Handle unresolved targets and missing entities safely.

Do not infer hop distance from the order in which neighbors happen to be
returned.

### 9.7 Evidence ranking

Use a simple, inspectable ranking method. For the first implementation,
prefer: - original vector similarity for seed chunks; - graph hop
distance; - whether the entity exactly matches a symbol named in the
query; - whether the relation path matches the query plan.

A possible score is:

\[ S(c,q)=`\alpha `{=tex}S\_{`\text{vector}`{=tex}}(c,q)
+`\beta `{=tex}S\_{`\text{symbol}`{=tex}}(c,q)
+`\gamma `{=tex}S\_{`\text{relation}`{=tex}}(c,q) -`\delta `{=tex}d(c)
\]

Where: - (S\_{`\text{vector}`{=tex}}) is normalized vector relevance; -
(S\_{`\text{symbol}`{=tex}}) rewards exact symbol/file matches; -
(S\_{`\text{relation}`{=tex}}) rewards evidence reached through the
planned relation; - (d(c)) is the actual graph hop distance.

Treat this as an initial scoring design, not a proven optimal formula.
Normalize score components consistently and document weights. Tune
weights on a development set only. If the existing code already has a
reliable ranking function, reuse it and isolate only the relation-aware
traversal change.

### 9.8 Context assembly

-   Deduplicate by chunk ID or stable source span.
-   Prefer the most relevant and least redundant evidence.
-   Preserve path, symbol, line range, and notebook cell index.
-   Apply a fixed token budget across all retrieval strategies.
-   Do not let P1 win simply by receiving more context.
-   Keep the retrieval trace separate from the user-facing answer.

------------------------------------------------------------------------

## 10. Answer generation and abstention

### 10.1 Prompt requirements

The generation prompt must instruct the model to: - Answer only from the
supplied evidence. - Distinguish direct evidence from inference. - State
when the repository does not contain enough information. - Never invent
file paths, line numbers, symbols, or call relationships. - Cite each
material claim with file path and line range. - Mention unresolved or
ambiguous static-analysis relationships when relevant.

### 10.2 Out-of-domain and unsupported questions

The system must not answer every question as if it were about the
repository.

Add a relevance/abstention gate using evidence quality, not merely
whether the LLM can produce fluent text. At minimum consider: - whether
retrieval returned any usable evidence; - maximum/aggregate retrieval
similarity; - whether a named symbol exists in the indexed repository; -
whether the question is about the repository's contents; - whether
retrieved evidence supports the requested relation.

Calibrate thresholds on a development set. Do not choose thresholds by
looking at test-set outcomes.

Possible response categories: - `ANSWERED`: sufficient evidence. -
`INSUFFICIENT_EVIDENCE`: repository-related question but evidence is
inadequate. - `OUT_OF_SCOPE`: question is unrelated to the indexed
repository or unsupported file/language type. - `AMBIGUOUS`: multiple
plausible symbols or targets.

The user-facing response should explain the limitation briefly and, when
possible, identify what information is missing.

### 10.3 Citation validation

Before returning an answer: - Verify that each cited file exists in the
indexed repository snapshot. - Verify that line ranges are valid for the
stored source version. - Verify that cited ranges overlap the retrieved
evidence. - Reject or repair unsupported citations. - Preserve notebook
cell index when line numbers are cell-relative.

------------------------------------------------------------------------

## 11. Evaluation dataset

### 11.1 Target size

Build an initial manually verified dataset of approximately **120--180
questions** across **3--5 Python repositories/notebook collections**.

Choose repositories with: - enough internal structure to produce
meaningful relations; - tests or documentation that help verify expected
behavior; - manageable size for local indexing; - permission-compatible
public source or user-provided source.

Do not select repositories solely because the proposed method performs
well on them.

### 11.2 Query categories

Use a balanced mix:

  Category                         Suggested count Purpose
  ------------------------------ ----------------- -----------------------------
  Semantic/code behavior                    20--30 General code understanding
  `CALLS` outgoing/incoming                 20--30 Call relation retrieval
  `IMPORTS` outgoing/incoming               15--25 Dependency/import retrieval
  `INHERITS` outgoing/incoming              15--20 Class hierarchy retrieval
  `CONTAINS` outgoing/incoming              15--20 Structural containment
  Multi-hop                                 10--20 Relationship chains
  Out-of-domain / unsupported               15--25 Abstention behavior

Counts are planning targets. Adjust to the actual repository structures,
and report the final distribution.

### 11.3 Ground-truth schema

Each question should have a stable ID and manually verified labels.
Example:

``` json
{
  "id": "repo_a_calls_001",
  "repository": "repo_a",
  "question": "Which functions does Trainer.train call?",
  "language": "en",
  "query_type": "CALLS_OUT",
  "expected_answer": "Trainer.train calls ...",
  "relevant_files": ["trainer.py"],
  "relevant_symbols": ["Trainer.train", "Model.forward"],
  "evidence": [
    {
      "file": "trainer.py",
      "start_line": 20,
      "end_line": 45,
      "cell_index": null
    }
  ],
  "is_in_domain": true,
  "answerable": true
}
```

For out-of-domain questions, set `is_in_domain` to false and specify the
expected abstention category.

### 11.4 Dataset quality controls

-   Manually verify every gold answer and evidence span.
-   Record the repository commit/hash used to create labels.
-   Keep development and test questions separate.
-   Avoid near-duplicate questions across splits.
-   Ensure each relation category has enough actual examples in the
    selected repositories.
-   Do not label a statically unresolved relation as a confirmed
    call/import/inheritance edge.
-   Keep an annotation guide so labels are consistent.

Recommended split: - 60% development; - 40% test.

If the dataset is too small for a stable split, use repository-held-out
evaluation as an additional generalization check. Do not mix code from
the same repository across train/development/test in a way that leaks
answer evidence.

------------------------------------------------------------------------

## 12. Metrics and analysis

Report retrieval and answer quality separately.

### 12.1 Retrieval metrics

Use gold evidence chunks, symbols, or source spans as the relevant
set: - **Recall@5 / Recall@10:** fraction of relevant evidence retrieved
in the top k. - **Precision@5:** fraction of top-5 evidence items that
are relevant. - **MRR:** reciprocal rank of the first relevant evidence
item. - **nDCG@5:** ranking quality with graded relevance if graded
labels exist.

Define exactly what counts as a retrieved item (chunk, symbol, or source
span) and keep the definition constant across systems.

### 12.2 Answer metrics

Evaluate: - Answer correctness. - Faithfulness to retrieved evidence. -
Citation accuracy. - Abstention precision/recall for unsupported and
out-of-domain questions.

Use a documented human rubric. An LLM judge may be supplementary, but it
must not be the sole authority for correctness. Blind evaluators to the
retrieval strategy where feasible.

### 12.3 Efficiency metrics

Record: - Retrieval latency. - End-to-end latency. - Number of graph
nodes visited. - Number of graph edges traversed. - Number of evidence
chunks sent to generation. - Token usage/cost, if available.

Report hardware, software versions, and whether embedding/generation
time is included.

### 12.4 Analysis

Report results: - Overall. - By query type. - By repository. - In-domain
versus out-of-domain. - Single-hop versus multi-hop. - Resolved versus
unresolved static relations.

Do not rely only on a single aggregate score. Discuss cases where
relation-aware traversal hurts recall or fails due to parser/resolution
limitations.

### 12.5 Statistical comparison

For paired per-question comparisons: - report the mean/median
difference; - use bootstrap confidence intervals where practical; - use
a suitable paired test for the metric and sample structure; - report
effect size and sample count.

Do not claim statistical significance from aggregate scores alone.

------------------------------------------------------------------------

## 13. Ablation and diagnostic experiments

Keep the main experiment to B1, B2, and P1. Add only small ablations
that explain the proposed mechanism:

1.  **No relation filter:** same P1 pipeline but allow all relation
    types.
2.  **No direction filter:** preserve relation type but allow incoming
    and outgoing traversal.
3.  **Hop-depth sensitivity:** compare one hop and two hops on relation
    questions.
4.  **Intent classification errors:** manually inspect confusion between
    query classes.
5.  **Parser coverage:** measure how many gold relations are actually
    extracted and resolved.

Do not add every ablation if the dataset does not contain enough
examples to support it. Report limitations explicitly.

------------------------------------------------------------------------

## 14. Testing requirements

### 14.1 Unit tests

Test: - Entity ID stability. - Correct relation orientation. - Direct
calls are not polluted by nested function/class calls. - Attribute call
raw expression preservation. - Import forms and relative import
levels. - Inheritance extraction and unresolved bases. - Notebook cell
identity and source provenance. - Graph traversal relation filtering. -
Incoming versus outgoing traversal. - Actual BFS hop distances. - Cycles
and duplicate edges. - Unknown/ambiguous query intent fallback. -
Evidence deduplication and token-budget enforcement. - Abstention
behavior. - Citation path and line-range validation.

### 14.2 Integration tests

On a tiny synthetic repository, verify the full pipeline:

1.  Create a temporary repository with two modules, a base class, a
    derived class, and a few function calls.
2.  Add a notebook with multiple code cells.
3.  Parse and build the graph.
4.  Build vector index.
5.  Ask one question per relation type.
6.  Verify that the correct evidence is retrieved.
7.  Ask a semantic question.
8.  Ask an unrelated question and verify abstention.
9.  Re-index after modifying and deleting a file.
10. Verify no stale graph nodes or chunks remain.

### 14.3 Regression tests

Every bug found during reconnaissance must have a focused regression
test. Never rely only on a successful demo.

------------------------------------------------------------------------

## 15. Implementation phases and deliverables

Work in small, reviewable phases. At the end of each phase, run the
relevant tests and report the result before proceeding if a blocking
issue is found.

### Phase 0 --- Repository audit

**Tasks** - Inspect the actual repository. - Map existing modules to the
target architecture. - Run current tests. - Verify the known-risk
checklist. - Write an implementation gap report.

**Deliverables** - `docs/implementation_audit.md` - List of confirmed
bugs and proposed minimal fixes. - Baseline test results.

**Exit criteria** - The agent can explain the current ingestion, graph,
vector, retrieval, and generation paths with source references. - No
implementation assumptions are based solely on this skill document.

### Phase 1 --- Data model and parser correctness

**Tasks** - Confirm entity/relation/chunk schemas. - Fix stable IDs and
provenance. - Fix confirmed direct-call extraction errors. - Extract and
preserve imports and inheritance. - Handle notebook cells without ID
collisions. - Add conservative resolution status.

**Deliverables** - Updated parser/graph code. - Parser unit tests. - A
small graph inspection fixture or serialized example.

**Exit criteria** - All required entity/relation types are
represented. - Unresolved relations are not falsely marked as
resolved. - Parser regression tests pass.

### Phase 2 --- Indexing correctness

**Tasks** - Confirm symbol-aware chunking. - Ensure chunk metadata is
complete. - Ensure embeddings are cached. - Make indexing idempotent. -
Handle changed/deleted files and partial failures.

**Deliverables** - Reliable indexing pipeline. - Indexing tests. -
Documented embedding and chunking configuration.

**Exit criteria** - Repeated indexing creates no duplicates. -
Changed/deleted files do not leave stale evidence. - Provenance survives
vector retrieval.

### Phase 3 --- Retrieval baselines

**Tasks** - Implement Direct Graph Lookup (B0). - Implement or isolate
Vector RAG (B1). - Implement Basic GraphRAG (B2). - Remove legacy
BM25/RRF/community retrieval modules so the codebase stays focused on
the controlled experiment. - Ensure B1 and B2 share the same vector
seeds and context budget. - Add retrieval trace logging.

**Deliverables** - Baseline retrieval interfaces (B0, B1, B2). - Tests
for B0, B1, and B2. - Fixed configuration file for baseline runs.

**Exit criteria** - B0, B1, and B2 run on the same indexed snapshot. -
Their retrieved evidence can be inspected and compared.

### Phase 4 --- Proposed relation-aware retrieval

**Tasks** - Implement rule-based query-intent classification (including
the `GLOBAL` intent hook). - Implement structured `QueryPlan`. -
Implement relation/direction-constrained BFS. - Track true hop distances
and paths. - Add evidence ranking and deduplication. - Fall back to
vector retrieval for `SEMANTIC`, `GLOBAL` (in Phase 4 scope), and
`UNKNOWN` intents. - Update graph visualization
(`scripts/visualize_graph.py`) to render `MultiDiGraph` edges, resolution
status (`RESOLVED` vs. `UNRESOLVED`), and optional retrieval traces.

**Deliverables** - P1 retrieval strategy. - Query-plan and traversal
tests. - Example retrieval traces and interactive HTML visualizations
for each relation type.

**Exit criteria** - Each supported query intent produces the expected
relation/direction plan. - Traversal respects type, direction, and hop
limit. - Unknown/semantic/global intent does not force an invalid
relation constraint.

### Phase 5 --- Answer grounding and abstention

**Tasks** - Standardize generation prompt across strategies. - Add
evidence-only answer instructions. - Add abstention categories and
calibrated gate. - Validate citations against indexed source spans.

**Deliverables** - Answer-generation module. - Abstention tests. -
Citation-validation tests.

**Exit criteria** - Unsupported questions do not receive fabricated
repository answers. - Every citation maps to retrieved evidence and a
valid source span.

### Phase 6 --- Dataset and evaluation harness

**Tasks** - Select 3--5 repositories. - Create and manually verify
120--180 questions. - Freeze development/test split. - Implement metric
calculation. - Record per-question outputs and retrieval traces.

**Deliverables** - Versioned dataset and annotation guide. - Evaluation
script. - Machine-readable result files.

**Exit criteria** - Every test question has verified ground truth. - All
systems run against the same fixed test set. - Metrics can be
regenerated from saved outputs.

### Phase 7 --- Experiments and research report

**Tasks** - Run B0, B1, B2, and P1. - Run selected ablations. - Analyze
query-type and repository-level results. - Inspect failures. - Produce
tables/figures and limitations.

**Deliverables** - `experiments/configs/` - `experiments/results/` -
`docs/experimental_results.md` - Reproducibility instructions.

**Exit criteria** - Results are reproducible from documented
configurations. - Claims are supported by per-question evidence and
appropriate metrics. - Negative or mixed results are reported honestly.

------------------------------------------------------------------------

## 16. Suggested project layout

Adapt this to the current repository rather than moving files
unnecessarily (note: standalone CLI scripts such as `visualize_graph.py`
belong in `scripts/`, while `notebooks/` is reserved for actual `.ipynb`
files or generated HTML outputs).

``` text
project/
├── src/pygraph/
│   ├── models.py
│   ├── parsers/
│   │   ├── python_parser.py
│   │   └── notebook_parser.py
│   ├── graph/
│   │   ├── schema.py
│   │   └── builder.py
│   ├── indexing/
│   │   ├── embedder.py
│   │   ├── metadata_store.py
│   │   ├── vector_store.py
│   │   └── pipeline.py
│   ├── retrieval/
│   │   ├── base.py
│   │   ├── direct_graph.py
│   │   ├── vector_rag.py
│   │   ├── basic_graphrag.py
│   │   ├── query_intent.py
│   │   ├── relation_aware.py
│   │   └── evidence.py
│   └── generation/
│       ├── llm_client.py
│       ├── prompt.py
│       └── answerer.py
├── scripts/
│   └── visualize_graph.py
├── repos/                     # Cloned target repositories (input corpus)
├── data/                      # Generated databases & caches (chroma/, metadata.db, cache/)
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
├── evaluation/
│   ├── dataset/
│   ├── annotation_guide.md
│   ├── metrics.py
│   └── run_experiment.py
├── experiments/
│   ├── configs/
│   └── results/
├── docs/
│   ├── implementation_audit.md
│   └── experimental_results.md
└── README.md
```

Avoid creating empty abstractions or splitting modules solely to match
this tree. Keep the current structure if it is already coherent.

------------------------------------------------------------------------

## 17. Configuration and reproducibility

Keep experiment settings in a versioned configuration file, for example:

``` yaml
experiment:
  name: relation_aware_graphrag_v1
  seed: 42

corpus:
  repositories: []
  include_extensions: [".py", ".ipynb"]

chunking:
  strategy: symbol_aware
  max_tokens: 800
  overlap_tokens: 80

embedding:
  model: "qwen3-embedding:0.6b"
  batch_size: 8
  dimensions: 1024

retrieval:
  vector_top_k: 10
  graph_max_hops: 1
  max_graph_nodes: 30
  context_token_budget: 6000

generation:
  model: "qwen3:4b"
  temperature: 0

evaluation:
  dataset_version: "v1"
  split: "test"
```

The values are placeholders or initial defaults, not universal optimal
settings. Select them based on the existing implementation and
development-set checks, then freeze them before test evaluation.

### 17.1 Local Ollama configuration

All experiments standardize on local Ollama using **`qwen3:4b`** for
generation and **`qwen3-embedding:0.6b`** (1024 dimensions) for
embeddings. Legacy model defaults (`qwen2.5:7b`, `qwen2.5:3b`, and
`nomic-embed-text`) are deprecated and must be removed from
`src/pygraph/config.py`, `configs/default.yaml`, and `.env.example` so
there is a single, consistent model configuration across the repository:

```yaml
ollama:
  base_url: http://localhost:11434
  timeout: 180

llm:
  model: qwen3:4b
  temperature: 0.1
  max_tokens: 4096

embedding:
  model: qwen3-embedding:0.6b
  batch_size: 8
  dimensions: 1024

index:
  chroma_path: ./data/chroma
  sqlite_path: ./data/metadata.db
  chunk_max_lines: 200
  chunk_overlap_lines: 20

retrieval:
  top_k: 10
```

Pull the required models with:

```bash
ollama pull qwen3:4b
ollama pull qwen3-embedding:0.6b
```

Because `qwen3-embedding:0.6b` produces 1024-dimensional vectors, any
existing ChromaDB collections built with 768-dimensional embeddings must
be cleared (`--reset`) and rebuilt before running experiments. Verify
that the configured `dimensions: 1024` matches the model's actual output
dimension and the vector-store schema.

### 17.2 Fair model comparison

For the main retrieval comparison (B0 Direct Graph Lookup, B1 Vector
RAG, B2 Basic GraphRAG, P1 Relation-Aware GraphRAG), keep the embedding
model (`qwen3-embedding:0.6b`), generation model (`qwen3:4b`), corpus,
parser, chunking, prompt, and context-token budget strictly fixed. The
retrieval strategy must be the only independent variable. Record the
exact Ollama model tag and digest for every experiment run.

For every run, save: - Git commit hash. - Dataset version/hash. - Corpus
repository commit hashes. - Configuration snapshot. - Embedding and
generation model identifiers and versions. - Start/end time. -
Per-question retrieval output. - Per-question answer and citations. -
Metric summary. - Error log.

------------------------------------------------------------------------

## 18. Required interfaces (conceptual)

Adapt to current naming and type conventions. Keep the boundaries
explicit.

``` python
class QueryIntentClassifier:
    def classify(self, question: str) -> "QueryPlan":
        ...

class DirectGraphRetriever:
    def retrieve(self, question: str, plan: "QueryPlan") -> "RetrievalResult":
        ...

class VectorRetriever:
    def retrieve(self, question: str, top_k: int) -> list["EvidenceChunk"]:
        ...

class BasicGraphRetriever:
    def retrieve(
        self,
        question: str,
        seed_chunks: list["EvidenceChunk"],
        max_hops: int,
    ) -> list["EvidenceChunk"]:
        ...

class RelationAwareGraphRetriever:
    def retrieve(
        self,
        question: str,
        seed_chunks: list["EvidenceChunk"],
        plan: "QueryPlan",
    ) -> "RetrievalResult":
        ...

class AnswerGenerator:
    def answer(
        self,
        question: str,
        evidence: list["EvidenceChunk"],
    ) -> "AnswerResult":
        ...
```

A `RetrievalResult` should expose: - selected evidence; - seed
entities; - query plan; - traversed nodes and edges; - hop distances; -
retrieval scores; - fallback/abstention reason, if any.

These are conceptual contracts. Do not duplicate existing interfaces if
the repository already has equivalent ones.

------------------------------------------------------------------------

## 19. Definition of done

The research prototype is complete only when all of the following are
true:

### Functionality

-   [ ] `.py` and `.ipynb` files can be ingested.
-   [ ] Core entities and four relation types are extracted into a
    `MultiDiGraph`.
-   [ ] Unresolved/ambiguous relationships are represented honestly via
    two-pass scope/import resolution.
-   [ ] Chunks preserve file/line/cell provenance.
-   [ ] Direct Graph Lookup (B0), Vector RAG (B1), Basic GraphRAG (B2),
    and Relation-Aware GraphRAG (P1) can run.
-   [ ] Relation-aware traversal respects relation type, direction, and
    hop limit.
-   [ ] Semantic, global (in current scope), and unknown queries fall
    back safely.
-   [ ] Answers cite retrieved source evidence.
-   [ ] Unsupported questions can be rejected or marked insufficient.
-   [ ] `scripts/visualize_graph.py` renders resolved/unresolved
    multi-edges and retrieval traces.

### Correctness

-   [ ] Unit tests pass (with no hanging tests).
-   [ ] Integration tests pass.
-   [ ] Regression tests cover confirmed parser/retrieval bugs.
-   [ ] Re-indexing is idempotent.
-   [ ] Changed/deleted source does not leave stale chunks or graph
    entities.
-   [ ] Citation validation passes.

### Research

-   [ ] Dataset has documented provenance and verified labels.
-   [ ] Development/test split is fixed.
-   [ ] B0, B1, B2, and P1 use identical underlying corpus and
    generation settings (`qwen3:4b` and `qwen3-embedding:0.6b`).
-   [ ] Retrieval, answer, abstention, and efficiency metrics are
    reported.
-   [ ] Results are broken down by query type.
-   [ ] At least the most relevant ablations are reported.
-   [ ] Limitations and failure cases are documented.
-   [ ] No unsupported novelty or performance claims are made.

### Reproducibility

-   [ ] Experiment configuration is versioned.
-   [ ] Model and corpus versions are recorded.
-   [ ] Per-question outputs are saved.
-   [ ] A fresh run can reproduce the reported metrics.

------------------------------------------------------------------------

## 20. Agent workflow and reporting format

For each task, follow this workflow:

1.  Restate the specific task and identify the affected modules.
2.  Inspect the relevant source and tests.
3.  Explain the current behavior and the exact problem, with file
    references.
4.  Propose the smallest change.
5.  Implement the change.
6.  Add or update tests.
7.  Run targeted tests, then broader tests where practical.
8.  Report changed files, behavior changes, test results, and remaining
    risks.

At the end of each phase, report:

``` text
Phase:
Status: COMPLETE / BLOCKED / PARTIAL

Inspected:
- ...

Changed:
- ...

Tests:
- Command:
- Result:

Research impact:
- Does this change affect B1/B2/P1 comparability?
- Does it change dataset labels or evidence semantics?

Known limitations:
- ...

Next phase:
- ...
```

Do not mark a phase complete if its exit criteria are not met. If
blocked, state the exact blocker and the smallest action needed to
unblock it.

## 21. First task for the coding agent

Begin with **Phase 0 --- Repository audit**.

Do not start by implementing relation-aware retrieval. First inspect the
current codebase and return: 1. A concise architecture map of the
existing system. 2. A table mapping current modules to the target
architecture. 3. Confirmed correctness issues, each with file and
function references. 4. Existing tests and their results. 5. A minimal,
ordered implementation plan. 6. Any decisions that require the user's
approval.

After the audit, wait for approval before performing broad refactors.
Small, clearly safe bug fixes may be proposed, but do not silently make
large architectural changes.

------------------------------------------------------------------------

## 22. Future Capstone Roadmap (Option B --- 6-Month Extension)

To ensure the current Option C implementation seamlessly upgrades into a
full 6-month capstone project without refactoring core abstractions,
keep these extension hooks intact:

1.  **Intent-Conditioned Adaptive Router (`R`) and Oracle (`R*`):**
    -   `QueryPlan` already includes `intent="GLOBAL"` and `confidence`.
    -   In the capstone phase, route `GLOBAL` queries to a dedicated
        **Hierarchical Summarization Retriever** instead of falling back
        to flat vector search, and benchmark against an Oracle Router
        (`R*`) using ground-truth query types.
2.  **Deterministic Bottom-Up Hierarchical Summarization:**
    -   Build summaries strictly along the `CONTAINS` tree (`FUNCTION` /
        `METHOD` $\rightarrow$ `CLASS` $\rightarrow$ `MODULE`
        $\rightarrow$ `PACKAGE` $\rightarrow$ `REPO`), caching each
        level with explicit file/line citations rather than relying on
        non-deterministic Leiden clustering.
3.  **Global-Query Evaluation Protocol:**
    -   Expand the benchmark with 50--80 architecture/overview queries,
        a global-only baseline (`B4`), and a blind multi-annotator
        rubric (comprehensiveness, groundedness, citation validity,
        Cohen's $\kappa$).
