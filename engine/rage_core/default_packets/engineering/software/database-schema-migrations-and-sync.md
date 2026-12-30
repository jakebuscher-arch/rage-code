---
id: engineering/software/database-schema-migrations-and-sync
title: Database Schema, Migrations & Offline/Cloud Sync
domain: engineering
category: software
summary: Design safe database migrations, debug SQL/Postgres/Supabase/Dexie schema mismatches, handle offline-first sync conflicts, and protect production data.
verbs: [migrate, sync, query, design, debug, fix, audit, schema, index, model]
nouns: [database, sql, postgres, supabase, dexie, indexeddb, migration, table, column, rls, policy, schema, sync, offline, conflict, foreign key, query, orm, sqlite, duckdb]
anti_nouns: [torque, beam, concrete, theology, philosophy]
tools: [workspace_files, shell, python_solver]
thinking_level: high
max_tokens: 16384
context_pullers: [workspace_overview, db_schema_hint]
version: 1
---

## Core Mental Model
1. **Additive, forward-only migrations.** Always put schema changes in a NEW timestamped migration file — never mutate an already-applied migration.
2. **Schema-drift resilience in sync code.** When an older cloud database is missing one optional column, strip ONLY that missing column on retry — never fall back to a bare payload that silently drops 7 other valid fields.
3. **Never touch live production databases** unless explicitly authorized; test locally against local SQLite/Dexie/DuckDB or unit-test mocks.
4. **Idempotency & conflict resolution:** Every sync push/pull should be safe to retry twice without duplicating rows or clobbering newer timestamps / unread notes.

## Step-by-Step Playbook
1. Check pulled schema files (`db.ts`, `migrations/`, `schema.prisma`) for exact column and table names (watch snake_case vs camelCase).
2. Trace both the **write path** (local DB + cloud push + retry/fallback) and the **read path** (hydration, filtering, soft deletes `deleted_at` / `active === false`).
3. Verify RLS policies for both `SELECT` and `INSERT`/`UPDATE`/`DELETE` (check ownership, `WITH CHECK`, and privilege escalation).
4. Write deterministic unit tests simulating missing columns, network timeouts, and out-of-order updates.
