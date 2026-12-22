# From test predictions to grower answers

RipeCount counts detections in photos. A tomato seen in two photos can be counted twice. **All blocks and dates are simulated.** In sorted filename order, photos cycle through blocks 1, 2 and 3. Each group of three advances a day, cycling through June 1–5, 2026. Use the same test set for every comparison because changing the filename list can move photos between groups.

## Try the queries locally

Run from the repository root after evaluation. These commands need only Python and the saved predictions. They build an in-memory SQLite database with the same [daily summary view](../sql/02_summary.sql) as PostgreSQL.

```powershell
python -m ripecount.warehouse --preview
python -m ripecount.assistant --predictions runs/eval/improved.json "How many ripe tomatoes are in block 3?"
python -m ripecount.assistant --predictions runs/eval/improved.json "¿Qué bloques tienen alertas?"
```

To test before running a model, use `python -m unittest discover -s tests -p test_analytics.py -v`. The tests use synthetic detections, execute the summary SQL, and mock Gemini.

## Load PostgreSQL with Docker Desktop

Use a fresh local database for this demo. The following setup creates a local `.env` with three different random passwords. It will refuse to overwrite an existing file. If you already have one, add any missing variables from [the example](../.env.example). Keep secrets out of Git.

```powershell
python -m pip install "psycopg[binary]>=3.2,<4" "python-dotenv>=1,<2"
python -c "import secrets; f = open('.env', 'x'); f.writelines(key + '=' + secrets.token_hex(24) + '\n' for key in ('POSTGRES_PASSWORD','LOADER_PASSWORD','READER_PASSWORD')); f.close()"
docker compose up -d --wait
python -m ripecount.warehouse runs/eval/improved.json
python -m ripecount.assistant "¿Cuántos tomates maduros hay en el bloque 3?"
python -m ripecount.assistant "Any alerts on 2026-06-01?"
```

PostgreSQL listens on loopback port 5433. Set `RIPECOUNT_PORT` in `.env` if another app uses it. Run `docker compose stop` when done. The database persists in a Docker volume. Initialization SQL and the initial passwords apply only when that volume is empty.

The loader validates the JSON before writing. A transaction replaces the demo snapshot, including old detections, so reloading the same predictions gives the same counts. Empty photo entries survive the left join. The view counts only detections, computes the ripe fraction from counts, and flags a block-day when **at least 60%** of detections are ripe. A day with photos but zero detections has an undefined fraction and no alert. This illustrative threshold has no agronomic validation.

To check an answer against SQL, open a client with `docker compose exec db psql -U rc_reader -d ripecount` and run

```sql
SELECT observed_on, photos, unripe, half_ripe, ripe, total, ripe_share, alert
FROM block_daily
WHERE block_id = 3
ORDER BY observed_on;

SELECT sum(ripe) AS ripe, sum(total) AS total,
       sum(ripe) / nullif(sum(total), 0) AS ripe_share
FROM block_daily
WHERE block_id = 3;
```

The second query weights each detection equally. Averaging daily percentages would overemphasize days with very little fruit.

## Use Gemini for natural language

Add `GEMINI_API_KEY` to `.env` or set it in the process environment. Optionally set `GEMINI_MODEL` to another function-calling model available to your project. The default is [Gemini 3.1 Flash-Lite](https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-lite).

```powershell
python -m ripecount.assistant --gemini "What fraction of block 2's tomatoes looked ripe on June 2, 2026?"
python -m ripecount.assistant --gemini "¿Qué bloques alcanzaron el umbral de madurez?"
```

With `--gemini`, the question, instructions and tool definitions go to Google's [Interactions API](https://ai.google.dev/gemini-api/docs/function-calling) with [interaction storage disabled](https://ai.google.dev/gemini-api/docs/interactions#data-storage-retention). Avoid sensitive questions. API usage may incur charges. Photos, credentials for PostgreSQL, predictions and query results stay local. Without the flag a small local grammar recognizes the example formats above for counts and alerts with an optional numeric block and ISO date.

Gemini chooses one call, `read_counts`, `read_alerts` or `unsupported`. Python validates the tool, language, block and date. The assistant binds values to fixed queries and connects as `rc_reader`, which has access only to the summary among project relations. Templates render the answer in English or Spanish using the actual query totals. Check the displayed scope because Gemini can misinterpret a filter. A missing photo group and a measured count of zero produce different answers.
