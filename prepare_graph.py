#!/usr/bin/env python3
"""Prepare a Document Intelligence graph for an Aura Agent.

    1. check the schema   - the __Document__ / __Chunk__ / __Entity__ layout, embeddings, anchoring
    2. ensure indexes     - vector index on the chunk embeddings, full-text indexes on chunk text
                            and on entity names (+ aliases)
    3. merge duplicates   - only entities of the same type whose names differ in nothing but
                            case, spacing, hyphenation, quotes and trademark signs

    python prepare_graph.py --env creds.txt                 # report only, changes nothing
    python prepare_graph.py --env creds.txt --indexes       # create / repair the indexes
    python prepare_graph.py --env creds.txt --merge         # list the merges (dry run)
    python prepare_graph.py --env creds.txt --merge --apply # perform them

Merging is not reversible; --apply writes what it did to merge-log.json. The merged-away
names are kept on the surviving node in an `aliases` list, which the entity index covers.
"""
import argparse
import collections
import json
import re
import sys
import unicodedata

from neo4j import GraphDatabase

from build_agent import (CHUNK, CHUNK_FT, DOC, EMBEDDING_PROVIDERS, ENTITY, ENTITY_FT, NEXT, TO_CHUNK, TO_DOC,
                         entity_index_props, introspect, q)

VECTOR_INDEX = "chunk_embedding_vector"


# --------------------------------------------------------------------------- 1. schema
def check_schema(run, info):
    problems = []
    rels = {r["t"] for r in run("CALL db.relationshipTypes() YIELD relationshipType AS t RETURN t")}
    for r in (TO_CHUNK, TO_DOC):
        if r not in rels:
            problems.append(f"relationship type {r} is missing")
    if NEXT not in rels:
        print(f"  note   no {NEXT} relationships: reading neighbouring passages will not work")
    if "text" not in info["chunk_props"]:
        problems.append(f"{CHUNK} nodes have no `text` property")
    s = run(
        f"MATCH (c:{CHUNK}) RETURN count(*) AS chunks, "
        f"COUNT {{ MATCH (x:{CHUNK}) WHERE NOT (x)-[:{TO_DOC}]->() RETURN x }} AS no_doc, "
        f"COUNT {{ MATCH (e:{ENTITY}) WHERE NOT (e)-[:{TO_CHUNK}]->() RETURN e }} AS unanchored"
    )[0]
    c = info["counts"]
    print(f"  ok     {c['documents']} documents, {c['chunks']} chunks, {c['entities']} entities in {len(info['entities'])} types")
    if s["no_doc"]:
        print(f"  warn   {s['no_doc']} chunks are not linked to a document")
    if s["unanchored"]:
        print(f"  warn   {s['unanchored']} entities are not linked to any chunk (no citations for them)")
    for e in info["entities"]:
        if not e["name"]:
            problems.append(f"entity type {e['label']} has no usable name property")
    print("  ok     name property per type: " + ", ".join(f"{e['label']}.{e['name']}" for e in info["entities"] if e["name"]))
    return problems


# --------------------------------------------------------------------------- 2. indexes
def embedding_facts(run, info):
    """Property, dimensions, model and coverage of the chunk embeddings, read from the data."""
    prop = next((p for p, v in info["chunk_props"].items() if "VECTOR" in v["type"] or (p == "embedding")), None)
    if not prop:
        return None
    r = run(f"MATCH (c:{CHUNK}) WHERE c.{q(prop)} IS NOT NULL WITH c LIMIT 1 RETURN c.{q(prop)} AS v")
    if not r:
        return None
    v = r[0]["v"]
    dims = len(v) if hasattr(v, "__len__") else len(list(v.to_native()))
    missing = run(f"MATCH (c:{CHUNK}) WHERE c.{q(prop)} IS NULL RETURN count(*) AS n")[0]["n"]
    model = None
    if "embedding_model_name" in info["chunk_props"]:
        m = run(f"MATCH (c:{CHUNK}) WITH c.embedding_model_name AS m, count(*) AS n WHERE m IS NOT NULL RETURN m, n ORDER BY n DESC")
        model = m[0]["m"].split("/")[-1] if m else None
        if len(m) > 1:
            print(f"  warn   chunks were embedded with {len(m)} different models: " + ", ".join(f"{x['m']} ({x['n']})" for x in m))
    provider = next((p for p, ms in EMBEDDING_PROVIDERS.items() if model in ms), None)
    return {"property": prop, "dimensions": dims, "missing": missing, "model": model, "provider": provider}


def ensure_indexes(run, info, apply):
    todo = []
    emb = embedding_facts(run, info)
    if not emb:
        print(f"  warn   {CHUNK} nodes carry no embeddings: the agent will have no semantic search")
    else:
        where = f"{emb['provider']}/{emb['model']}" if emb["provider"] else f"{emb['model']!r} - NOT usable by Aura Agents (supported: {EMBEDDING_PROVIDERS})"
        print(f"  ok     embeddings: {CHUNK}.{emb['property']}, {emb['dimensions']} dimensions, model {where}")
        if emb["missing"]:
            print(f"  warn   {emb['missing']} chunks have no embedding and are invisible to semantic search")
        v = info["vector"]
        if v and v["dimensions"] == emb["dimensions"] and v["property"] == emb["property"]:
            print(f"  ok     vector index {v['index']} ({v['dimensions']} dimensions)")
        else:
            if v:  # wrong property or dimensions: cannot be queried with these embeddings
                print(f"  fix    vector index {v['index']} does not match the embeddings; recreating")
                todo.append(f"DROP INDEX {q(v['index'])}")
            todo.append(
                f"CREATE VECTOR INDEX {VECTOR_INDEX} IF NOT EXISTS FOR (c:{CHUNK}) ON c.{q(emb['property'])} "
                f"OPTIONS {{indexConfig: {{`vector.dimensions`: {emb['dimensions']}, `vector.similarity_function`: 'cosine'}}}}"
            )

    have = {r["name"]: r for r in run("SHOW INDEXES YIELD name, type, labelsOrTypes, properties WHERE type = 'FULLTEXT' RETURN name, labelsOrTypes, properties")}
    want = {
        CHUNK_FT: (CHUNK, ["text"]),
        ENTITY_FT: (ENTITY, entity_index_props(info)),
    }
    for name, (label, props) in want.items():
        cur = have.get(name)
        if cur and cur["labelsOrTypes"] == [label] and sorted(cur["properties"]) == sorted(props):
            print(f"  ok     full-text index {name} on {label}({', '.join(props)})")
            continue
        if cur:
            print(f"  fix    full-text index {name} covers {cur['properties']}, needs {props}; recreating")
            todo.append(f"DROP INDEX {q(name)}")
        todo.append(f"CREATE FULLTEXT INDEX {name} IF NOT EXISTS FOR (n:{label}) ON EACH [" + ", ".join(f"n.{q(p)}" for p in props) + "]")

    for ddl in todo:
        print(("  run    " if apply else "  todo   ") + ddl)
        if apply:
            run(ddl)
    if apply and todo:
        run("CALL db.awaitIndexes(300)")
    return bool(todo) and not apply


# --------------------------------------------------------------------------- 3. merge
DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")
DROP = dict.fromkeys(map(ord, "®™©'\"`‘’“”"), None)


def merge_key(name):
    """Names with the same key are the same name written differently.

    Ignored: case, whitespace, hyphens, quotes, trademark signs, and full stops / commas that are
    not inside a number. Everything else is kept, so `1.5 mg` != `15 mg`, `<6.5%` != `<=6.5%`,
    `Phase 2/3` != `Phase 23`, and anything in brackets still counts.
    """
    s = unicodedata.normalize("NFKC", str(name)).casefold().translate(DASHES).translate(DROP)
    s = re.sub(r"(?<=\d)[\s\-.,/](?=\d)", lambda m: {".": "\x00", ",": "\x01", "/": "/"}.get(m.group(), "\x02"), s)  # separators between digits stay
    s = re.sub(r"[\s\-_.,]+", "", s)
    return s


def find_merges(run, info):
    groups = collections.defaultdict(list)
    for e in info["entities"]:
        if not e["name"]:
            continue
        rows = run(
            f"MATCH (n:{q(e['label'])}) RETURN elementId(n) AS id, n.{q(e['name'])} AS name, "
            f"COUNT {{ (n)--(:{ENTITY}) }} AS rels, COUNT {{ (n)-[:{TO_CHUNK}]->() }} AS passages"
        )
        for r in rows:
            if r["name"] is not None and merge_key(r["name"]):
                groups[(e["label"], merge_key(r["name"]))].append(r.data())
    merges = []
    for (label, _), nodes in sorted(groups.items()):
        if len(nodes) < 2:
            continue
        # keep the best-connected node; ties broken by name so the choice is reproducible
        nodes.sort(key=lambda n: (-n["rels"], -n["passages"], str(n["name"])))
        merges.append({"type": label, "keep": nodes[0], "drop": nodes[1:]})
    return merges


def apply_merges(run, merges):
    for m in merges:
        run(
            "MATCH (k) WHERE elementId(k) = $keep MATCH (d) WHERE elementId(d) IN $drop "
            "WITH k, collect(d) AS ds, apoc.coll.flatten(collect(coalesce(d.aliases, []))) AS inherited "
            "CALL apoc.refactor.mergeNodes([k] + ds, {properties: 'discard', mergeRels: true}) YIELD node "
            "SET node.aliases = apoc.coll.toSet(coalesce(node.aliases, []) + $names + inherited)",
            keep=m["keep"]["id"], drop=[d["id"] for d in m["drop"]], names=[str(d["name"]) for d in m["drop"]],
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True, help="Aura credentials file (NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, ...)")
    ap.add_argument("--indexes", action="store_true", help="Create or repair the vector and full-text indexes")
    ap.add_argument("--merge", action="store_true", help="List entities that are the same name written differently")
    ap.add_argument("--apply", action="store_true", help="With --merge: actually merge them (not reversible)")
    ap.add_argument("--log", default="merge-log.json", help="Where --apply records the merges it performed")
    a = ap.parse_args()

    env = dict(l.strip().split("=", 1) for l in open(a.env) if "=" in l and not l.lstrip().startswith("#"))
    driver = GraphDatabase.driver(env["NEO4J_URI"], auth=(env["NEO4J_USERNAME"], env["NEO4J_PASSWORD"]))
    run = lambda cypher, **p: driver.execute_query(cypher, p, database_=env.get("NEO4J_DATABASE", "neo4j"))[0]

    print("Schema")
    info = introspect(run)
    problems = check_schema(run, info)
    for p in problems:
        print(f"  FAIL   {p}")
    if problems:
        sys.exit(1)

    if a.merge:
        print("Duplicate entities (same type, same name written differently)")
        merges = find_merges(run, info)
        for m in merges:
            print(f"  {m['type']:<18} keep {m['keep']['name']!r}  <-  " + ", ".join(repr(d["name"]) for d in m["drop"]))
        removed = sum(len(m["drop"]) for m in merges)
        print(f"  {len(merges)} groups, {removed} nodes to merge away" + ("" if a.apply or not merges else "  (dry run; add --apply)"))
        if a.apply and merges:
            json.dump(merges, open(a.log, "w"), indent=2, ensure_ascii=False, default=str)
            apply_merges(run, merges)
            left = len(find_merges(run, introspect(run)))
            print(f"  merged; log written to {a.log}; duplicate groups remaining: {left}")
            info = introspect(run)  # aliases now exist

    print("Indexes")
    pending = ensure_indexes(run, info, a.indexes)
    if pending:
        print("  run again with --indexes to apply")


if __name__ == "__main__":
    main()
