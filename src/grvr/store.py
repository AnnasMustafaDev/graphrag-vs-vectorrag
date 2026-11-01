"""Neo4j access: one driver, the schema every pipeline relies on, and a few helpers.

Graph model (filled in by the indexing stages):
  (:Passage {id, title, text, corpus})              every source passage
  (:Chunk {id, text, corpus, embedding})             vector pipelines' chunks, -[:PART_OF]-> (:Passage)
  (:Entity {id, name, type, description, corpus})    extracted entities
  (:Entity)-[:REL {type, evidence}]->(:Entity)       extracted relations
  (:Passage)-[:MENTIONS]->(:Entity)
  (:Community {id, level, summary, corpus})<-[:IN_COMMUNITY]-(:Entity)
"""

from __future__ import annotations

from neo4j import Driver, GraphDatabase

from grvr.config import Neo4jConfig

SCHEMA = [
    "CREATE CONSTRAINT passage_id IF NOT EXISTS FOR (p:Passage) REQUIRE p.id IS UNIQUE",
    "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
    "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE",
    "CREATE CONSTRAINT community_id IF NOT EXISTS FOR (c:Community) REQUIRE c.id IS UNIQUE",
    "CREATE INDEX entity_name IF NOT EXISTS FOR (e:Entity) ON (e.name)",
]


class Store:
    def __init__(self, cfg: Neo4jConfig):
        if not cfg.password:
            raise RuntimeError("NEO4J_PASSWORD is not set. Copy .env.example to .env and set it.")
        self.database = cfg.database
        self.driver: Driver = GraphDatabase.driver(
            cfg.uri, auth=(cfg.user, cfg.password), connection_timeout=5
        )

    def close(self) -> None:
        self.driver.close()

    def run(self, query: str, **params) -> list[dict]:
        records, _, _ = self.driver.execute_query(query, params, database_=self.database)
        return [r.data() for r in records]

    def ping(self) -> str:
        info = self.run("CALL dbms.components() YIELD name, versions RETURN name, versions[0] AS version")
        return f"{info[0]['name']} {info[0]['version']}"

    def has_gds(self) -> bool:
        try:
            return bool(self.run("RETURN gds.version() AS v"))
        except Exception:
            return False

    def setup_schema(self, embedding_dim: int) -> None:
        for statement in SCHEMA:
            self.run(statement)
        self.run(
            "CREATE VECTOR INDEX chunk_embedding IF NOT EXISTS FOR (c:Chunk) ON (c.embedding) "
            "OPTIONS {indexConfig: {`vector.dimensions`: $dim, `vector.similarity_function`: 'cosine'}}",
            dim=embedding_dim,
        )

    def clear_corpus(self, corpus: str) -> None:
        """Delete everything indexed for one corpus, in batches so large graphs don't exhaust memory."""
        # CALL ... IN TRANSACTIONS needs an auto-commit session, not execute_query's managed transaction
        with self.driver.session(database=self.database) as session:
            session.run(
                "MATCH (n {corpus: $corpus}) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 5000 ROWS",
                corpus=corpus,
            ).consume()
