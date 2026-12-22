# From test predictions to grower answers

RipeCount counts detections in photos. A tomato seen in two photos can be counted twice. **All blocks and dates are simulated.** In sorted filename order, photos cycle through blocks 1, 2 and 3. Each group of three advances a day, cycling through June 1–5, 2026. Use the same test set for every comparison because changing the filename list can move photos between groups.

## Try the queries locally

Run these examples from the repository root with Python and the [saved predictions](../results/improved.json). They use the built-in grammar and create an in-memory SQLite database with the same [daily summary view](../sql/02_summary.sql) as PostgreSQL. To use your own evaluation, substitute `runs/eval/improved.json`.

```powershell
python -m ripecount.warehouse --preview results/improved.json
python -m ripecount.assistant --predictions results/improved.json "How many ripe tomatoes are in block 3?"
python -m ripecount.assistant --predictions results/improved.json "¿Qué bloques tienen alertas?"
```

The saved snapshot has 104 ripe detections out of 651 in block 3 (16.0%) and zero alerts across all 15 simulated block-days. The grammar recognizes questions like these with an optional numeric block and ISO date.

## Ask local Qwen in English or Spanish

On the prepared laptop, use the [portable launcher](local.md#start-ollama) if the server is stopped. The model downloads are already in the project’s ignored `data` folder.

Start [Ollama](https://docs.ollama.com/windows) and download [Qwen3 4B](https://ollama.com/library/qwen3:4b) once. The assistant can then run offline. With the standalone CLI, run `ollama serve` in another terminal first. To [disable cloud features in Ollama](https://docs.ollama.com/faq), set `OLLAMA_NO_CLOUD=1` in the server environment before starting it.

```powershell
ollama pull qwen3:4b
python -m ripecount.assistant --ollama --predictions results/improved.json "What fraction of block 2's tomatoes looked ripe on June 2, 2026?"
python -m ripecount.assistant --ollama --predictions results/improved.json "¿Cuántos tomates maduros hay en el bloque 3?"
```

With `--ollama`, the assistant sends one question, routing instructions and a [JSON schema](https://docs.ollama.com/capabilities/structured-outputs) to `127.0.0.1:11434`. Qwen selects `read_counts`, `read_alerts` or `unsupported`. Photos, database credentials, predictions and query results stay out of this prompt. A missing model or invalid response stops the request. Omit `--ollama` to use the built-in grammar.

Qwen separately identifies the requested action and crop. Python rejects conflicting plans such as a read tool paired with a request to change data or count a different crop. Dates require a four-digit year. The assistant declines a query if the model changes or drops an explicit `block 2`, `bloque 2` or ISO date.

Python validates the tool, language, block and date, binds filters to fixed SQL queries and renders the numbers in English or Spanish. Check the displayed scope because a language model can still misinterpret a question. The first example should show block 2 on 2026-06-02 and **31/149 (20.8%)**. A group without photos and a group with zero detections produce different answers.

Run `python -m unittest discover -s tests -p test_analytics.py -v` to check synthetic data, SQL and mocked model responses. For an additional live check of eight English and Spanish questions, including requests the assistant should decline, run

```powershell
$env:RIPECOUNT_TEST_OLLAMA = "1"
python -m unittest discover -s tests -p test_analytics.py -k live_qwen -v
Remove-Item Env:RIPECOUNT_TEST_OLLAMA
```

## Load PostgreSQL with Docker Desktop

Use a fresh local database for this demo. The following setup creates a local `.env` with three different random passwords. It will refuse to overwrite an existing file. If you already have one, add any missing variables from [the example](../.env.example). Keep secrets out of Git.

```powershell
python -m pip install "psycopg[binary]>=3.2,<4" "python-dotenv>=1,<2"
python -c "import secrets; f = open('.env', 'x'); f.writelines(key + '=' + secrets.token_hex(24) + '\n' for key in ('POSTGRES_PASSWORD','LOADER_PASSWORD','READER_PASSWORD')); f.close()"
docker compose up -d --wait
python -m ripecount.warehouse results/improved.json
python -m ripecount.assistant "¿Cuántos tomates maduros hay en el bloque 3?"
python -m ripecount.assistant "Any alerts on 2026-06-01?"
```

Omit `--predictions` to query PostgreSQL as `rc_reader`, which can read only the summary among project relations. Add `--ollama` to either question above to use Qwen.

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
