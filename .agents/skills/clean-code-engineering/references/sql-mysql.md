# MySQL 8 — EXPLAIN-first performance

Scope: MySQL 8 / InnoDB only. Every rule here is a review signal, not a
gate with a hard number. **Never change a live index on the basis of this
reference alone** — verify on a copy of the data first.

Label every finding: **MEASURED** (you ran it and saw the numbers),
**ESTIMATED** (reasoned from the plan, not run), **NOT_VERIFIED** (a guess).
Never present an ESTIMATED or NOT_VERIFIED claim as measured.

**Tiering:** MUST only for correctness, security, and data integrity —
the EXPLAIN-first workflow for slow queries (§1), transaction scope and
lock-holding (§6), money types (§7: `DECIMAL`, never floating point for
currency), a missing JOIN condition, which produces wrong results (§3),
and parameterized queries against injection (see `review-gate.md` §10).
Everything else here is SHOULD guidance: index design, query shape,
pagination, and maintenance are heuristics, judged by measurement, not
gates. Index and `EXPLAIN` guidance is diagnostic advice, never an order
to change an index, a fetch strategy, or database configuration.

## 1. EXPLAIN-first workflow (MUST for slow queries)

1. Reproduce the slow query with real parameters, not placeholders.
2. Run `EXPLAIN` on it. For the truth behind the estimate, run
   `EXPLAIN ANALYZE` and **read the actual rows and actual time, not the
   estimates** — the planner's estimates can be wrong by orders of magnitude.
3. Find the dominant cost first: the step that reads the most rows, or the
   step whose actual time dwarfs the rest. Fix that step before touching
   anything else.
4. Change **one thing** (one index, one rewrite), measure again, compare.
   If the measurement did not improve, revert the change.

EXAMPLES:

```sql
EXPLAIN SELECT id, name FROM products WHERE category_id = 3 AND price < 100;

EXPLAIN ANALYZE
SELECT id, name FROM products WHERE category_id = 3 AND price < 100;
```

Warning signs in a plan: full table scan on a large table, a join that
examines far more rows than it returns, `Using filesort` on a large result,
`Using temporary`. Each is a lead, not a verdict — confirm with
`EXPLAIN ANALYZE` actuals before acting.

## 2. Index design

- **Composite index column order matters:** equality columns first, then
  range columns, then sort columns. An index on `(category_id, price)` serves
  `WHERE category_id = ? AND price < ?`; reversed, it serves neither well.
- **Covering indexes:** when a query only needs columns that are all in the
  index, MySQL can answer it from the index alone (shown as `Using index`),
  without touching the table. Prefer covering indexes for hot read paths.
- **Prefix indexes for long strings:** for a long `VARCHAR`/`TEXT` column,
  index a prefix (`col(20)`) instead of the whole value — a full-length
  index on a long string is large and slow to maintain. Pick the shortest
  prefix that still separates most rows.
- **No redundant or duplicate indexes:** an index on `(a, b)` already covers
  lookups on `(a)` — a second index on `(a)` alone is dead weight. Treat
  duplicates as candidates for removal, after verifying on a copy of the
  data; each one is paid for on every write.
- **Over-indexing slows writes:** every index must be updated on INSERT /
  UPDATE / DELETE. Index the queries that matter, not every column.
- **Find unused indexes** with the `sys` schema:

```sql
SELECT * FROM sys.schema_unused_indexes;  -- EXAMPLE
```

- **Find slow queries** with the `sys` schema and the slow query log:

```sql
-- EXAMPLE: queries whose 95th-percentile runtime is worst
SELECT * FROM sys.statements_with_runtimes_in_95th_percentile;
```

## 3. Query rules

- **Parameterized queries are a MUST.** Build no query by string
  concatenation or interpolation — see `review-gate.md` §10.
- **Avoid `SELECT *` in production code.** Name the columns you need. It
  keeps result sets small, lets covering indexes work, and stops a schema
  change from silently changing what your code receives.
- **Keep WHERE sargable** — the index can only be used if the column stands
  alone on one side of the comparison:
  - No function on the indexed column: `WHERE YEAR(created_at) = 2026`
    defeats the index; rewrite as a range on the raw column.
  - No implicit type conversion: comparing an `INT` column to a string
    literal (`WHERE id = '42'`) can force a conversion that kills the index.
    Match the column's type.
  - No leading-wildcard `LIKE` on an indexed column: `LIKE '%shoe'` cannot
    use a B-tree index; `LIKE 'shoe%'` can. For full-text search, use a
    `FULLTEXT` index instead of a leading wildcard.
- **Filter before JOIN:** reduce each side with its WHERE clause before the
  join runs, so the join works on small sets instead of full tables.
- **Never omit the ON condition (MUST):** every join needs one. A missing
  ON turns a join into every row times every row — wrong results, not just
  slow ones. Check row counts in the plan if a query returns far more rows
  than expected.
- **Avoid `OR` that defeats the index:** `WHERE a = 1 OR b = 2` often cannot
  use either index. Where it helps, rewrite as a `UNION` of two indexed
  lookups, and measure both forms before choosing.

## 4. N+1 queries (SQL-side view)

- **Recognize it:** one query per row inside a loop — a list page that runs
  1 query for the list plus 1 query per item to load an association is N+1.
- **Fix it with fewer round trips:** a single JOIN FETCH, a batch fetch, or
  one `IN (...)` query for all the associated rows. Goal: **one round trip
  per association level**, not one per row.
- **Never fix it by raising fetch sizes blindly.** A bigger batch size hides
  the symptom and loads data nobody asked for.
- **Count queries per request** (log them, or watch the slow query log) and
  treat a per-request query count that grows with list size as a defect.
  The JPA-side rules (`open-in-view=false`,
  `fail_on_pagination_over_collection_fetch`, JOIN FETCH) live in
  `java-spring.md` — this file states only the SQL-side view.

## 5. Pagination

- **Keyset (cursor) pagination for large lists:** remember the last seen
  sort key and fetch the next page with `WHERE (sort_key) > ? ORDER BY
  sort_key LIMIT ?`. It stays fast at any depth.
- **Deep `OFFSET` is slow** — `OFFSET 100000` makes the server read and
  discard 100,000 rows before returning the page.
- **Never paginate in memory** after fetching everything: fetching all rows
  and slicing in application code is the worst of both worlds — full table
  scan plus full memory use.

EXAMPLE:

```sql
-- Keyset pagination (EXAMPLE): page after the row with id 5000
SELECT id, name FROM products WHERE id > 5000 ORDER BY id LIMIT 20;
```

## 6. Transactions

- **Keep transactions short.** A transaction should wrap the smallest unit
  of work that must be atomic — open late, commit or roll back early.
- **Right isolation level for the job.** InnoDB's default is
  `REPEATABLE READ`, which means: within one transaction, repeated reads of
  the same rows see the same snapshot, even if another transaction changed
  them meanwhile. Reach for a different level only with a reason written down.
- **Never hold a transaction open across a network call or a user wait.**
  An open transaction holds locks and blocks other writers for as long as it
  lives.
- **Gap-lock awareness for range writes:** under `REPEATABLE READ`, a range
  UPDATE or DELETE can lock the gaps between rows, not just the rows — so
  concurrent inserts into that range can block. Keep range writes narrow and
  short.

## 7. Types and schema

- **Right-sized types:** `INT` vs `BIGINT` (do not pay 8 bytes per row for a
  column that will never exceed 2 billion), `DECIMAL` for money (never
  floating point for currency), `utf8mb4` for text (it stores the full
  Unicode range, including emoji).
- **Normalize with judgment:** start normalized — one fact in one place.
  Denormalize only when a measured read need justifies it, and record the
  reason where the denormalized copy lives so it is not mistaken for the
  source of truth.

## 8. Connection pool

Connection-pool sizing, the slow-query-first rule, and pool measurement
live in `java-spring.md` (sizing) and `performance.md` (measurement);
this file states only the SQL-side rules above.

## 9. Maintenance

- **Run `ANALYZE TABLE` after bulk loads** so the optimizer's statistics
  reflect the new data; stale statistics mean bad plans.
- **Watch table growth:** a table that was fast at 10k rows may need a new
  index, an archive strategy, or a different query at 10M rows. Re-check
  the slow query log as data grows.
- **No index is free.** Each index costs on every write and costs disk and
  memory. Revisit indexes periodically — unused ones found via
  `sys.schema_unused_indexes` are candidates for removal, after verifying
  on a copy of the data.

---

*Sources: PlanetScale `mysql` skill (planetscale/claude-plugin,
`database-skills/skills/mysql`; that directory has its own MIT LICENSE,
© PlanetScale, while the plugin repository root is Apache 2.0); JayRHa `sql-optimizer`
(JayRHa/agent-skills, MIT) — EXPLAIN-first diagnosis, dominant-cost-first,
"measure, change one thing, measure again"; wshobson/agents
`sql-optimization-patterns` (MIT, Copyright (c) 2024 Seth Hobson) — DB-neutral
principles only; all PostgreSQL specifics rewritten for MySQL 8. Content
paraphrased; no long verbatim passages copied. MIT sources used with
attribution; no license text reproduced here.*
