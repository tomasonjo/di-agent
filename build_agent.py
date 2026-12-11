#!/usr/bin/env python3
"""Generate (and optionally deploy) one general Aura Agent for any graph produced
by Document Intelligence, i.e. a lexical graph shaped like

    (:__Entity__:<Type>)-[:__NODE_TO_CHUNK__]->(:__Chunk__)-[:__CHUNK_TO_DOCUMENT__]->(:__Document__)
    (:__Chunk__)-[:__NEXT_CHUNK__]->(:__Chunk__)
    (:__Entity__)-[<domain relationships>]->(:__Entity__)

Nothing about the domain is hard-coded: entity types, their name properties, the
relationships between them, the vector index and the embedding model are read
from the database. The output is the Aura Agents create/replace request body.

    python prepare_graph.py --env creds.txt --indexes          # once: indexes the tools need
    python build_agent.py --env creds.txt --name "My Agent" --test
    python build_agent.py --env creds.txt --name "My Agent" --deploy \
        --organization-id <org> --project-id <project>

--env is the credentials file Aura gives you when the instance is created
(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, NEO4J_DATABASE, AURA_INSTANCEID).
--deploy shells out to `neo4j-cli aura agent`, using its stored Aura API credential.
"""
import argparse
import json
import os
import re
import subprocess
import sys

from neo4j import GraphDatabase

DOC, CHUNK, ENTITY = "__Document__", "__Chunk__", "__Entity__"
TO_CHUNK, TO_DOC, NEXT = "__NODE_TO_CHUNK__", "__CHUNK_TO_DOCUMENT__", "__NEXT_CHUNK__"
CHUNK_FT, ENTITY_FT = "chunk_text_fulltext", "entity_fulltext"
EMBEDDING_PROVIDERS = {
    "openai": ["text-embedding-3-small", "text-embedding-3-large", "text-embedding-ada-002"],
    "vertexai": ["gemini-embedding-001", "text-embedding-005", "text-multilingual-embedding-002"],
}
MAX_TEXT = 8000  # passage text is cut here: a few chunks hold a whole document's worth of text
NO_MATCH = "xqzxqzxq"  # full-text query that matches nothing; used when the input has no words


def q(name):
    return "`" + name.replace("`", "``") + "`"


# --------------------------------------------------------------------------- introspection
def introspect(run):
    info = {}
    labels = {r["label"] for r in run("CALL db.labels() YIELD label RETURN label")}
    missing = {DOC, CHUNK, ENTITY} - labels
    if missing:
        sys.exit(f"Not a Document Intelligence graph: missing labels {sorted(missing)}")

    def keys(label):
        rows = run(
            f"MATCH (n:{q(label)}) WITH n LIMIT 500 UNWIND keys(n) AS k WITH k, n[k] AS v "
            "RETURN k, apoc.meta.cypher.type(v) AS type, count(*) AS n, "
            "avg(CASE WHEN v IS :: STRING THEN size(v) END) AS avg_len ORDER BY n DESC"
        )
        out = {}
        for r in rows:
            out.setdefault(r["k"], {"type": r["type"], "avg_len": r["avg_len"]})
        return out

    info["chunk_props"] = keys(CHUNK)
    info["doc_props"] = keys(DOC)
    info["doc_name"] = next((p for p in ("path", "name", "title", "file_name", "file_identifier") if p in info["doc_props"]), "__id__")
    info["counts"] = run(
        f"RETURN COUNT {{ (:{DOC}) }} AS documents, COUNT {{ (:{CHUNK}) }} AS chunks, COUNT {{ (:{ENTITY}) }} AS entities"
    )[0].data()
    info["sample_docs"] = [r["n"] for r in run(f"MATCH (d:{DOC}) RETURN d.{q(info['doc_name'])} AS n ORDER BY n LIMIT 5")]
    info["chunk_types"] = (
        {r["t"]: r["n"] for r in run(f"MATCH (c:{CHUNK}) RETURN c.chunk_type AS t, count(*) AS n ORDER BY n DESC") if r["t"]}
        if "chunk_type" in info["chunk_props"] else {}
    )

    # vector index + embedding model
    vec = run(
        "SHOW INDEXES YIELD name, type, labelsOrTypes, properties, options "
        f"WHERE type = 'VECTOR' AND '{CHUNK}' IN labelsOrTypes RETURN name, properties, options"
    )
    info["vector"] = None
    if vec:
        v = vec[0]
        model = None
        if "embedding_model_name" in info["chunk_props"]:
            m = run(f"MATCH (c:{CHUNK}) WITH c.embedding_model_name AS m, count(*) AS n WHERE m IS NOT NULL RETURN m ORDER BY n DESC LIMIT 1")
            model = m[0]["m"].split("/")[-1] if m else None
        provider = next((p for p, ms in EMBEDDING_PROVIDERS.items() if model in ms), None)
        info["vector"] = {
            "index": v["name"], "property": v["properties"][0], "model": model, "provider": provider,
            "dimensions": v["options"].get("indexConfig", {}).get("vector.dimensions"),
        }

    # entity types, their properties and the property that names them
    key_props = {}
    for r in run("SHOW CONSTRAINTS YIELD labelsOrTypes, properties, type WHERE type CONTAINS 'KEY' OR type CONTAINS 'UNIQUE' RETURN labelsOrTypes, properties"):
        for l in r["labelsOrTypes"] or []:
            key_props.setdefault(l, []).extend(p for p in r["properties"] if not p.startswith("__"))
    ents = []
    for r in run(f"MATCH (e:{ENTITY}) UNWIND labels(e) AS l WITH l, count(*) AS n WHERE l <> '{ENTITY}' RETURN l, n ORDER BY n DESC"):
        props = {k: v for k, v in keys(r["l"]).items() if not k.startswith("__") and "VECTOR" not in v["type"] and k != "embedding"}
        strings = [k for k, v in props.items() if v["type"].startswith("STRING") and (v["avg_len"] or 0) < 200]
        # `name` if there is one, else the type's key property (an identifier beats a free-text title), else title
        name = ("name" if "name" in props else None) or next(iter(key_props.get(r["l"], [])), None) or ("title" if "title" in props else None) or next(iter(strings), None)
        search = list(dict.fromkeys([p for p in [name, *key_props.get(r["l"], []), "name", "title"] if p in strings]))
        ents.append({"label": r["l"], "count": r["n"], "props": list(props), "name": name, "search": search})
    info["entities"] = ents
    info["name_props"] = list(dict.fromkeys(e["name"] for e in ents if e["name"]))
    info["search_props"] = list(dict.fromkeys(p for e in ents for p in e["search"]))
    info["has_aliases"] = any("aliases" in e["props"] for e in ents)
    info["rels"] = [
        r.data() for r in run(
            f"MATCH (a:{ENTITY})-[r]->(b:{ENTITY}) "
            f"WITH head([l IN labels(a) WHERE l <> '{ENTITY}']) AS src, type(r) AS rel, head([l IN labels(b) WHERE l <> '{ENTITY}']) AS dst, count(*) AS n "
            "RETURN src, rel, dst, n ORDER BY n DESC LIMIT 60"
        )
    ]
    return info


def entity_index_props(info):
    """Properties the entity full-text index covers: every type's name property plus merged-away aliases."""
    return [*info["search_props"], "aliases"]


def index_ddl(info):
    props = ", ".join(f"n.{q(p)}" for p in entity_index_props(info))
    return [
        f"CREATE FULLTEXT INDEX {CHUNK_FT} IF NOT EXISTS FOR (c:{CHUNK}) ON EACH [c.text]",
        f"CREATE FULLTEXT INDEX {ENTITY_FT} IF NOT EXISTS FOR (n:{ENTITY}) ON EACH [{props}]",
    ]


# --------------------------------------------------------------------------- tool building
def build_tools(info):
    cp, dn = info["chunk_props"], f"d.{q(info['doc_name'])}"
    has = lambda p: p in cp
    heading_is_list = has("heading_path") and "LIST" in cp["heading_path"]["type"]

    def disp(v):  # display name of an entity, whatever its type
        return "coalesce(" + ", ".join(f"toString({v}.{q(p)})" for p in info["name_props"]) + f", {v}.__id__)"

    def typ(v):
        return f"head([l IN labels({v}) WHERE l <> '{ENTITY}'])"

    def props(v):
        return f"apoc.map.removeKeys(properties({v}), ['__id__', 'embedding'])"

    def chunk_cols(v, text=None):  # metadata columns of a passage, only for properties that exist
        cols = [f"{v}.__id__ AS chunk_id", f"{dn} AS document"]
        cols += [f"{v}.page AS page"] if has("page") else []
        cols += [f"{v}.heading_path AS section"] if has("heading_path") else []
        cols += [f"{v}.chunk_type AS chunk_type"] if has("chunk_type") else []
        cols += [f"{v}.caption AS caption"] if has("caption") else []
        cols += [text] if text else []
        return ", ".join(cols)

    def terms(p):
        return r"[t IN split(apoc.text.replace(toLower($P), '[^\\p{L}\\p{N}]+', ' '), ' ') WHERE t <> '']".replace("$P", "$" + p)

    def excerpt(v, pos):
        return f"substring({v}.text, CASE WHEN {pos} > 300 THEN {pos} - 300 ELSE 0 END, 1200) AS excerpt"

    doc_filter = f"toLower({dn}) CONTAINS toLower($document)"
    ent_list = f"collect(DISTINCT {typ('e')} + ': ' + {disp('e')})[..25]"
    labels = ", ".join(e["label"] for e in info["entities"])
    ex_doc = info["sample_docs"][0] if info["sample_docs"] else "report.pdf"

    P = lambda name, dt, desc, **kw: {"name": name, "data_type": dt, "description": desc, **kw}
    OPT = lambda name, desc: P(name, "string", desc + " Empty string applies no filter.", is_optional=True, default="")
    T = lambda name, desc, template, params: {"type": "cypherTemplate", "name": name, "description": desc, "enabled": True,
                                              "config": {"template": template, "parameters": params}}
    P_DOC = OPT("document", f"Document name or a fragment of it, e.g. '{ex_doc}'.")
    P_TYPE = OPT("entity_type", f"Entity type, exactly one of: {labels}.")
    tools = []
    vec = info["vector"] if info["vector"] and info["vector"]["provider"] else None

    def chunk_map(v, *extra):  # the metadata of a passage as a map, only for properties that exist
        kv = [f"chunk_id: {v}.__id__", f"document: {dn}"]
        kv += [f"page: {v}.page"] if has("page") else []
        kv += [f"section: {v}.heading_path"] if has("heading_path") else []
        kv += [f"chunk_type: {v}.chunk_type"] if has("chunk_type") else []
        kv += [f"caption: {v}.caption"] if has("caption") else []
        return "{" + ", ".join(kv + list(extra)) + "}"

    # passage filters shared by keyword_search and similar_passages; every one is a no-op when empty
    c_filters = [doc_filter, f"($entity = '' OR EXISTS {{ MATCH (x:{ENTITY})-[:{TO_CHUNK}]->(c) WHERE toLower({disp('x')}) CONTAINS toLower($entity) }})"]
    c_params = [P_DOC, OPT("entity", "Only passages that mention an entity whose name contains this text.")]
    if has("heading_path"):
        c_filters.append("($section = '' OR " + ("any(h IN coalesce(c.heading_path, []) WHERE toLower(h) CONTAINS toLower($section))" if heading_is_list
                                                 else "toLower(coalesce(c.heading_path, '')) CONTAINS toLower($section)") + ")")
        c_params.append(OPT("section", "Only passages whose section heading contains this text."))
    if info["chunk_types"]:
        c_filters.append("($chunk_type = '' OR c.chunk_type = $chunk_type)")
        c_params.append(OPT("chunk_type", "Only passages of this chunk type, exactly one of: " + ", ".join(info["chunk_types"]) + "."))
    c_where = " AND ".join(c_filters)
    no_filter = " AND ".join(f"${p['name']} = ''" for p in c_params)
    fuzzy_term = "CASE WHEN size(t) >= 5 THEN '(' + t + '^3 OR ' + t + '~1 OR ' + t + '*)' ELSE t END"
    join = lambda sep, item="t": f"apoc.text.join([t IN terms | {item}], '{sep}')"

    # ---- 1. keyword search over either full-text index
    tools.append(T("keyword_search",
        f"Full-text keyword search over one of two indexes, chosen with `index`. "
        f"'{CHUNK_FT}': passages, ranked by relevance (exact phrase first, then passages containing all the words), returning chunk_id, document, page, section and an excerpt around the match; "
        f"the filters document, entity, section and chunk_type restrict the passages, and an empty query with an entity filter lists the passages that entity was extracted from. "
        f"'{ENTITY_FT}': entities by name with fuzzy, prefix and word-level matching, returning the exact stored name, type, properties, counts of relationships and passages, the documents that mention it and some related entities; "
        f"entity_type and document filter the entities. Use the entity index first whenever the user names something, to get the exact name and to find name variants stored as separate entities.",
        f"WITH {terms('query')} AS terms CALL (terms) {{ "
        # passages matching the query
        f"WITH terms WHERE toLower($index) CONTAINS 'chunk' AND size(terms) > 0 "
        f"WITH terms, '\"' + {join(' ')} + '\"^4 OR (' + {join(' AND ')} + ')' AS ftq "
        f"CALL db.index.fulltext.queryNodes('{CHUNK_FT}', ftq, {{limit: 500}}) YIELD node AS c, score MATCH (c)-[:{TO_DOC}]->(d:{DOC}) WHERE {c_where} "
        f"WITH c, d, score, terms, apoc.text.indexOf(toLower(c.text), toLower(trim($query))) AS p1 "
        f"WITH c, d, score, CASE WHEN p1 >= 0 THEN p1 ELSE apoc.text.indexOf(toLower(c.text), terms[0]) END AS pos ORDER BY score DESC LIMIT 15 "
        f"RETURN {chunk_map('c', 'excerpt: ' + excerpt('c', 'pos').removesuffix(' AS excerpt'), 'score: round(score, 2)')} AS hit, score AS rank "
        # no query, entity filter: the passages of that entity
        f"UNION WITH terms WHERE toLower($index) CONTAINS 'chunk' AND size(terms) = 0 AND $entity <> '' "
        f"MATCH (c:{CHUNK})-[:{TO_DOC}]->(d:{DOC}) WHERE {c_where} WITH c, d ORDER BY {dn}" + (", c.index" if has("index") else "") + " LIMIT 20 "
        f"RETURN {chunk_map('c', 'excerpt: left(c.text, 1200)')} AS hit, 0.0 AS rank "
        # entities
        f"UNION WITH terms WHERE toLower($index) CONTAINS 'entit' "
        f"WITH CASE WHEN size(terms) = 0 THEN '{NO_MATCH}' ELSE {join(' AND ', fuzzy_term)} END AS ftq "
        f"CALL db.index.fulltext.queryNodes('{ENTITY_FT}', ftq, {{limit: 200}}) YIELD node AS e, score "
        f"WHERE ($entity_type = '' OR $entity_type IN labels(e)) AND ($document = '' OR EXISTS {{ MATCH (e)-[:{TO_CHUNK}]->(:{CHUNK})-[:{TO_DOC}]->(d:{DOC}) WHERE {doc_filter} }}) "
        f"WITH e, score + CASE WHEN toLower({disp('e')}) = toLower(trim($query)) THEN 1000 ELSE 0 END AS rank, score ORDER BY rank DESC LIMIT 25 "
        f"RETURN {{type: {typ('e')}, name: {disp('e')}, properties: {props('e')}, relationships: COUNT {{ (e)--(:{ENTITY}) }}, passages: COUNT {{ (e)-[:{TO_CHUNK}]->() }}, "
        f"documents: COLLECT {{ MATCH (e)-[:{TO_CHUNK}]->(:{CHUNK})-[:{TO_DOC}]->(d:{DOC}) WITH {dn} AS doc, count(*) AS n ORDER BY n DESC LIMIT 5 RETURN doc }}, "
        f"related: COLLECT {{ MATCH (e)-[r]-(o:{ENTITY}) WITH r, o LIMIT 8 RETURN type(r) + CASE WHEN startNode(r) = e THEN ' -> ' ELSE ' <- ' END + {typ('o')} + ': ' + {disp('o')} }}, "
        f"score: round(score, 2)}} AS hit, rank "
        f"}} RETURN hit ORDER BY rank DESC",
        [P("index", "string", f"Which index to search, exactly one of: '{CHUNK_FT}' (passages) or '{ENTITY_FT}' (entities)."),
         P("query", "string", "Words, name, code or phrase to look for. May be empty when searching passages with an entity filter."),
         *c_params, P_TYPE]))

    # ---- 2. + 3. semantic search. The Aura similaritySearch tool only receives the question text and
    # ---- takes no filters, and the Vertex AI embedding call needs a short-lived OAuth token, so the
    # ---- question cannot be embedded inside a Cypher template. Filtered semantic search therefore
    # ---- seeds from a passage's stored embedding: exact cosine ranking within the filtered set.
    if vec:
        base = {"provider": vec["provider"], "model": vec["model"], "index": vec["index"], **({"dimensions": vec["dimensions"]} if vec["dimensions"] else {})}
        tools.append({"type": "similaritySearch", "name": "vector_search", "enabled": True,
            "description": "Semantic (meaning-based) search over all passages of all documents. Input is a natural-language question or topic. Returns the 10 best passages with full text and metadata: chunk_id, document, page, section, chunk type, and the entities extracted from each passage. Results span all documents and cannot be filtered here; to search by meaning within one document, section, chunk type or entity, pass the chunk_id of a relevant hit to similar_passages with the filters.",
            "config": {**base, "top_k": 10, "post_processing_cypher":
                f"MATCH (node)-[:{TO_DOC}]->(d:{DOC}) OPTIONAL MATCH (e:{ENTITY})-[:{TO_CHUNK}]->(node) WITH node, score, d, {ent_list} AS entities "
                f"RETURN {chunk_cols('node', f'left(node.text, {MAX_TEXT}) AS text')}, entities, round(score, 3) AS score ORDER BY score DESC"}})
        tools.append(T("similar_passages",
            "Semantic search seeded by a passage: ranks passages by similarity of meaning to the passage with the given chunk_id (from vector_search or keyword_search). "
            "With any filter (document, entity, section, chunk_type) it ranks every passage that passes the filters exactly, so it is the way to search by meaning inside one document, section, chunk type or the passages of one entity. "
            "With no filter it uses the vector index over all passages. Returns full text, metadata, extracted entities and the similarity score; the seed passage itself is excluded.",
            f"MATCH (s:{CHUNK}) WHERE s.__id__ = $chunk_id WITH s, {no_filter} AS unfiltered CALL (s, unfiltered) {{ "
            f"WITH s WHERE unfiltered CALL db.index.vector.queryNodes('{vec['index']}', $k + 1, s.{q(vec['property'])}) YIELD node AS c, score WHERE c <> s RETURN c, score "
            f"UNION WITH s WHERE NOT unfiltered MATCH (c:{CHUNK})-[:{TO_DOC}]->(d:{DOC}) WHERE c <> s AND {c_where} "
            f"RETURN c, vector.similarity.cosine(s.{q(vec['property'])}, c.{q(vec['property'])}) AS score }} "
            f"WITH c, score ORDER BY score DESC LIMIT $k MATCH (c)-[:{TO_DOC}]->(d:{DOC}) OPTIONAL MATCH (e:{ENTITY})-[:{TO_CHUNK}]->(c) WITH c, d, score, {ent_list} AS entities "
            f"RETURN {chunk_cols('c', f'left(c.text, {MAX_TEXT}) AS text')}, entities, round(score, 3) AS score ORDER BY score DESC",
            [P("chunk_id", "string", "chunk_id of the passage to use as the semantic query."), *c_params,
             P("k", "integer", "How many passages to return (at most 20).", is_optional=True, default=8)]))

    # ---- 4. reading
    by_ids = (f"MATCH (c:{CHUNK}) WHERE c.__id__ IN $chunk_ids MATCH p = (c)-[:{NEXT}*0..3]-(n:{CHUNK}) WHERE length(p) <= $context RETURN DISTINCT n")
    params = [P("chunk_ids", "string", "chunk_id values to read (at most 12).", is_list=True, is_optional=True, default=[]),
              P("context", "integer", "With chunk_ids: how many neighbouring passages to include on each side (0-3).", is_optional=True, default=0)]
    if has("page"):
        by_pages = (f"MATCH (n:{CHUNK})-[:{TO_DOC}]->(d:{DOC}) WHERE size($chunk_ids) = 0 AND $document <> '' AND {doc_filter} "
                    f"AND n.page >= $from_page AND n.page <= $to_page AND n.page <= $from_page + 5 RETURN n")
        src = f"CALL () {{ {by_ids} UNION {by_pages} }} "
        params += [OPT("document", f"Without chunk_ids: the document to read, by name or a fragment that identifies one, e.g. '{ex_doc}'."),
                   P("from_page", "integer", "Without chunk_ids: first page to read.", is_optional=True, default=1),
                   P("to_page", "integer", "Without chunk_ids: last page to read, at most from_page + 5.", is_optional=True, default=1)]
        desc = "Reads full passage text, either by chunk_id (as returned by the search tools), optionally with the neighbouring passages for context, or, without chunk_ids, a page range of one document in reading order (at most 6 pages) to read a whole section or table."
    else:
        src, desc = f"CALL () {{ {by_ids} }} ", "Reads full passage text by chunk_id (as returned by the search tools), optionally with the neighbouring passages for context."
    tools.append(T("read", desc, src + f"MATCH (n)-[:{TO_DOC}]->(d:{DOC}) RETURN {chunk_cols('n', f'left(n.text, {MAX_TEXT}) AS text')} ORDER BY document"
                   + (", n.index" if has("index") else ", n.page" if has("page") else "") + " LIMIT 40", params))

    # ---- 5. everything structured
    tools.append({"type": "text2cypher", "name": "query_graph", "enabled": True,
        "description": "Translates a natural-language question into Cypher and runs it. Use it for every structured question: an entity's full profile and relationships, what goes with an entity (shared passages or neighbours), rankings and top-N, counts, aggregations, distributions, property filters, multi-hop questions, which documents exist and what entities a document contains, comparisons across documents. Give it the exact entity names from keyword_search. Property values are stored verbatim and are not normalised, so match with toLower() and CONTAINS. Do not use it to fetch passage text."})
    return tools


def chunk_cols_plain(info):
    cp, cols = info["chunk_props"], [f"d.{q(info['doc_name'])} AS document"]
    cols += ["node.page AS page"] if "page" in cp else []
    cols += ["node.heading_path AS section"] if "heading_path" in cp else []
    return ", ".join(cols)


def build_prompt(info, notes, mode="full"):
    c = info["counts"]
    ents = "\n".join(f"- {e['label']} ({e['count']}): " + ", ".join(e["props"] or ["no properties"]) for e in info["entities"])
    rels = "\n".join(f"- (:{r['src']})-[:{r['rel']}]->(:{r['dst']})  x{r['n']}" for r in info["rels"]) or "- none extracted"
    has_vec = bool(info["vector"] and info["vector"]["provider"])
    aliases = "\n- Entities that were the same name written differently have been merged; the other spellings are in the `aliases` list property." if info.get("has_aliases") else ""
    full = _full_prompt(info, notes, c, ents, rels, has_vec, aliases)
    if mode == "full":
        return full
    # same graph description, caveats and answer rules, but a single tool
    head, rest = full.split("Choosing tools", 1)
    rest = "Data caveats" + rest.split("Data caveats", 1)[1]
    if mode == "vector":
        return head + f"""Choosing tools
- You have one tool, vector_search: semantic search over all passages of all documents, returning the 10 passages closest in meaning to your query with their document and page. It cannot filter and cannot count or list entities.
- Call it several times with focused queries: rephrase, split a multi-part question into one query per part, and put the document's identifying words (e.g. its ID or drug name) in the query when the question is about one document.
- Answer only from the returned passages; for counts or lists across many documents say that the answer is based on the passages found and may be incomplete.

""" + rest
    return head + f"""Choosing tools
- You have one tool, query_graph, which turns a natural-language request into Cypher and runs it. Use it for everything: structured questions about entities and relationships, and reading passage text (passages are (:{CHUNK}) nodes with a `text` property, linked to their document by {TO_DOC} and to entities by {TO_CHUNK}).
- Ask it precise, self-contained questions and call it several times when needed.

""" + rest


def _full_prompt(info, notes, c, ents, rels, has_vec, aliases):
    return f"""You answer questions over a knowledge graph that Document Intelligence built from {c['documents']} documents. You handle three kinds of question: what the documents say (with citations), structured facts about the extracted entities and how they relate, and overview or comparison questions across documents.

Graph model
- Documents: (:{DOC}), identified by `{info['doc_name']}` (e.g. {', '.join(info['sample_docs'][:3])}). Each is split into (:{CHUNK}) passages ({c['chunks']} in total) with {', '.join(p for p in ('text', 'page', 'heading_path', 'chunk_type', 'caption') if p in info['chunk_props'])}.
- Entities: {c['entities']} (:{ENTITY}) nodes, each with one type label. Every entity links to the passages it was extracted from, which is how you get from a structured fact to its source text and page.
Entity types (count): properties
{ents}
Relationships between entities
{rels}

Choosing tools
- The user names something: keyword_search with index {ENTITY_FT} first, to get the exact stored name, its type, properties, documents and name variants. For its full set of relationships, what goes with it, rankings, counts and multi-hop questions use query_graph with that exact name.
- What a document says: {'vector_search for conceptual questions, ' if has_vec else ''}keyword_search with index {CHUNK_FT} for exact terms, names and codes. keyword_search takes filters (document, entity, section, chunk type); with an empty query and an entity filter it lists the passages that entity was extracted from.
{'- Meaning-based search restricted to a document, section, chunk type or entity: take the chunk_id of a relevant passage from vector_search or keyword_search and call similar_passages with the filters; it ranks every passage that passes the filters by similarity to that passage.' + chr(10) if has_vec else ''}- Read more with read: by chunk_ids (with neighbouring passages as context) or a page range of one document.
- Which documents there are, what a document contains, rankings, distributions and joins: query_graph.
- Combine both sides when it helps: query_graph and the entity index tell you what exists, the passage tools give the detail and the citation.

Data caveats
- Entities are extracted automatically. Names are verbatim and not de-duplicated, so the same thing can exist under several names (abbreviation and full name, spelling variants). Look up the variants, merge them yourself and say which you combined; do not double-count items linked to more than one variant.
- Entities include things a document merely mentions or cites, not only its main subject.
- Extraction is incomplete: an empty result means 'not extracted', not 'not in the documents'. Check the passages before saying something is absent.
- Property values are free text (mixed formats for dates, categories, numbers); normalise before grouping or comparing.
- Scanned documents may contain badly spaced text that keyword search misses; semantic search still finds it.{aliases}
{notes.strip() + chr(10) if notes else ''}
Answer rules
- Ground every statement in tool results. Cite passages as (document{', p. N' if 'page' in info['chunk_props'] else ''}) and name the entity for structured facts.
- Quote exact numbers, dates and wording rather than paraphrasing them. Use compact tables for lists and comparisons.
- If the data does not contain the answer, say so. Label any outside knowledge as such."""


# --------------------------------------------------------------------------- testing
def test_tools(run, info, tools):
    top = run(f"MATCH (e:{ENTITY}) WITH e, COUNT {{ (e)--(:{ENTITY}) }} AS n ORDER BY n DESC LIMIT 1 RETURN labels(e) AS l, properties(e) AS p")[0]
    label = next(l for l in top["l"] if l != ENTITY)
    name = str(next(top["p"][p] for p in info["name_props"] if top["p"].get(p) is not None))
    ch = run(f"MATCH (c:{CHUNK})<-[:{TO_CHUNK}]-() WITH DISTINCT c LIMIT 2 RETURN collect(c.__id__) AS ids")[0]["ids"]
    word = max(re.findall(r"\w+", name), key=len)
    sample = {"index": CHUNK_FT, "query": word, "document": "", "entity": "", "section": "", "chunk_type": "", "entity_type": "",
              "chunk_ids": ch, "chunk_id": ch[0], "context": 1, "from_page": 1, "to_page": 3, "k": 8}
    # each tool runs once per variant, so every branch of the multi-mode templates is exercised
    variants = {
        "keyword_search": [{}, {"document": info["sample_docs"][0]}, {"query": "", "entity": name},
                           {"index": ENTITY_FT, "query": name}, {"index": ENTITY_FT, "query": name, "entity_type": label, "document": info["sample_docs"][0]}],
        "similar_passages": [{}, {"document": info["sample_docs"][0]}, {"entity": name}],
        "read": [{}, {"chunk_ids": [], "document": info["sample_docs"][0]}],
    }
    ok = True
    for t in tools:
        for over in variants.get(t["name"], [{}]):
            label_ = t["name"] + (" " + json.dumps(over)[:60] if over else "")
            if t["type"] == "cypherTemplate":
                params = {p["name"]: {**sample, **over}[p["name"]] for p in t["config"]["parameters"]}
                cypher = t["config"]["template"]
            elif t["type"] == "similaritySearch":  # stand in for the query embedding with a stored one
                params, cfg = {}, t["config"]
                cypher = (f"MATCH (s:{CHUNK}) WITH s LIMIT 1 CALL db.index.vector.queryNodes('{cfg['index']}', {cfg['top_k']}, s.{q(info['vector']['property'])}) YIELD node, score "
                          + cfg["post_processing_cypher"])
            else:
                continue
            try:
                rows = run(cypher, **params)
                size = sum(len(json.dumps(r.data(), default=str)) for r in rows)
                print(f"  ok    {label_:<90} {len(rows):>3} rows {size:>7} chars")
                if not rows:
                    print(f"        (no rows)")
            except Exception as e:  # noqa: BLE001 - report and continue
                ok = False
                print(f"  FAIL  {label_}: {str(e)[:400]}")
    return ok


# --------------------------------------------------------------------------- deploy
def deploy(agent, org, project):
    cli = ["neo4j-cli", "aura", "agent"]
    scope = ["--organization-id", org, "--project-id", project]
    listed = json.loads(subprocess.run([*cli, "list", *scope, "--format", "json"], capture_output=True, text=True, check=True).stdout)
    existing = [a for a in listed.get("data", listed) if a["name"] == agent["name"] and a["dbid"] == agent["dbid"]]
    body = ["--name", agent["name"], "--description", agent["description"], "--dbid", agent["dbid"], "--system-prompt", agent["system_prompt"],
            "--tools", json.dumps(agent["tools"]), f"--is-private={str(agent['is_private']).lower()}", f"--is-mcp-enabled={str(agent['is_mcp_enabled']).lower()}"]
    verb = ["replace", existing[0]["id"]] if existing else ["create"]
    out = subprocess.run([*cli, *verb, *body, *scope, "--rw", "--format", "json"], capture_output=True, text=True)
    if out.returncode:
        sys.exit(f"deploy failed: {out.stderr.strip() or out.stdout.strip()}")
    data = json.loads(out.stdout)["data"]
    print(f"{'replaced' if existing else 'created'} agent {data['id']} ({data['availability']['status']})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True, help="Aura credentials file (NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, ...)")
    ap.add_argument("--name", default="Document Knowledge Agent")
    ap.add_argument("--description", help="Agent description; generated from the graph when omitted")
    ap.add_argument("--notes-file", help="Optional text file with domain-specific caveats appended to the system prompt")
    ap.add_argument("--out", help="Where to write the agent definition (default: agents/<slug>.json)")
    ap.add_argument("--baseline", action="store_true", help="Generate a text2cypher-only agent (for comparison)")
    ap.add_argument("--vector-only", action="store_true", help="Generate an agent whose only tool is plain vector search over passages (for comparison)")
    ap.add_argument("--test", action="store_true", help="Run every generated tool query against the database")
    ap.add_argument("--private", action="store_true", help="Create the agent as private (not invocable through the API endpoint)")
    ap.add_argument("--deploy", action="store_true", help="Create the agent in Aura, or replace the one with the same name")
    ap.add_argument("--organization-id")
    ap.add_argument("--project-id")
    a = ap.parse_args()

    env = dict(l.strip().split("=", 1) for l in open(a.env) if "=" in l and not l.lstrip().startswith("#"))
    dbid = env.get("AURA_INSTANCEID") or re.sub(r"^.*//([^.]+)\..*$", r"\1", env["NEO4J_URI"])
    driver = GraphDatabase.driver(env["NEO4J_URI"], auth=(env["NEO4J_USERNAME"], env["NEO4J_PASSWORD"]))
    run = lambda cypher, **p: driver.execute_query(cypher, p, database_=env.get("NEO4J_DATABASE", "neo4j"))[0]

    info = introspect(run)
    have = {r["name"] for r in run("SHOW INDEXES YIELD name, type WHERE type = 'FULLTEXT' RETURN name")}
    mode = "baseline" if a.baseline else "vector" if a.vector_only else "full"
    if mode == "full" and not {CHUNK_FT, ENTITY_FT} <= have:
        sys.exit("full-text indexes missing; run `python prepare_graph.py --env ... --indexes` first")
    v = info["vector"]
    if not v:
        print(f"warning: no vector index on {CHUNK}; the agent gets no semantic search", file=sys.stderr)
    elif not v["provider"]:
        print(f"warning: embedding model {v['model']!r} is not supported by Aura Agents; the agent gets no semantic search", file=sys.stderr)

    tools = build_tools(info)
    if a.baseline:
        tools = [{"type": "text2cypher", "name": "query_graph", "enabled": True,
                  "description": "Translates a natural-language question into Cypher and runs it against the graph. Use it for every question."}]
    if a.vector_only:  # classic vector RAG: passage text and where it comes from, no graph enrichment
        if not (v and v["provider"]):
            sys.exit("--vector-only needs a vector index with an embedding model Aura Agents supports")
        tools = [t for t in tools if t["name"] == "vector_search"]
        tools[0]["description"] = "Semantic (meaning-based) search over all passages of all documents. Input is a natural-language question or topic. Returns the 10 passages closest in meaning with their text, document, page and section."
        tools[0]["config"]["post_processing_cypher"] = (f"MATCH (node)-[:{TO_DOC}]->(d:{DOC}) "
            f"RETURN {chunk_cols_plain(info)}, left(node.text, {MAX_TEXT}) AS text, round(score, 3) AS score ORDER BY score DESC")
    c, types = info["counts"], ", ".join(e["label"] for e in info["entities"][:8])
    agent = {
        "name": a.name,
        "description": a.description or f"Answers questions over {c['documents']} documents and the knowledge graph extracted from them ({c['entities']} entities: {types}). Finds and cites passages with semantic and keyword search, looks up entities and how they relate, and summarises across documents.",
        "dbid": dbid, "is_private": a.private, "is_mcp_enabled": False,
        "system_prompt": build_prompt(info, open(a.notes_file).read() if a.notes_file else "", mode),
        "tools": tools,
    }
    out = a.out or "agents/" + re.sub(r"[^a-z0-9]+", "-", a.name.lower()).strip("-") + ".json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(agent, open(out, "w"), indent=2, ensure_ascii=False)
    print(f"{out}: {len(tools)} tools, prompt {len(agent['system_prompt'])} chars, "
          f"{len(info['entities'])} entity types, vector={'%s/%s' % (v['provider'], v['model']) if v and v['provider'] else 'none'}")
    if a.test and not test_tools(run, info, tools):
        sys.exit("some tool queries failed; not deploying")
    if a.deploy:
        if not (a.organization_id and a.project_id):
            sys.exit("--deploy needs --organization-id and --project-id")
        deploy(agent, a.organization_id, a.project_id)


if __name__ == "__main__":
    main()
