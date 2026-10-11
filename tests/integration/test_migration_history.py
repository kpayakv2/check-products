"""Every migration file must be recorded in supabase_migrations.schema_migrations.

A migration applied any other way (psycopg2, Studio, a pasted SQL block) changes the DB but leaves the
history blank, so `supabase migration list` lies and `migration up --include-all` re-runs it. Both agents
did exactly that on 2026-10-11. Rule: AGENTS.md § Supabase / Database.
"""
import os
import pathlib

import psycopg2
import pytest

MIGRATIONS_DIR = pathlib.Path(__file__).resolve().parents[2] / "taxonomy-app" / "supabase" / "migrations"
DB_URL = os.getenv("SUPABASE_DB_URL", "postgresql://postgres:postgres@127.0.0.1:54325/postgres")


# Deliberately not marked `db`: pytest.ini deselects that marker by default, which would mean this guard never runs.
def test_every_migration_file_is_recorded_as_applied():
    file_versions = {path.name.split("_", 1)[0] for path in MIGRATIONS_DIR.glob("*.sql")}
    assert file_versions, f"no migration files found under {MIGRATIONS_DIR}"

    try:
        conn = psycopg2.connect(DB_URL, connect_timeout=3)
    except psycopg2.OperationalError as exc:
        pytest.skip(f"local Supabase DB not reachable at {DB_URL}: {exc}")
    try:
        with conn.cursor() as cur:
            cur.execute("select version from supabase_migrations.schema_migrations")
            recorded = {row[0] for row in cur.fetchall()}
    finally:
        conn.close()

    unrecorded = sorted(file_versions - recorded)
    assert unrecorded == [], (
        "migration files not recorded as applied — apply with `npx supabase migration up --local`, "
        f"or if already applied another way, `npx supabase migration repair --status applied <version> --local`: {unrecorded}"
    )
