"""Ask a single English or Spanish question about counts or ripe-share alerts."""

import argparse
from datetime import date
import json
import os
from pathlib import Path
import re
import sqlite3
import unicodedata
from urllib.request import Request, urlopen

from . import warehouse


TOOLS = {
    "read_counts": "Predicted counts by ripeness, total, photo count and ripe share.",
    "read_alerts": "Block-days where at least 60% of detections are ripe.",
    "unsupported": "Decline other questions, ambiguous filters or requests to run SQL.",
}
FILTERS = {
    "block": {"type": "integer", "description": "A single block number, 1 to 3."},
    "day": {"type": "string", "description": "One exact date, YYYY-MM-DD."},
}
WHERE = """
FROM block_daily
WHERE block_id = coalesce(cast(? AS integer), block_id)
  AND cast(observed_on AS text) = coalesce(cast(? AS text), cast(observed_on AS text))
"""
SQL = {
    "read_counts": """
        SELECT sum(photos), sum(total), sum(unripe), sum(half_ripe), sum(ripe)
    """ + WHERE,
    "read_alerts": """
        SELECT block_id, observed_on, ripe, total, alert
    """ + WHERE + " ORDER BY block_id, observed_on LIMIT 15",
}


def gemini_plan(question):
    """One stateless tool-selection request. No database results go to Gemini."""
    key = warehouse.setting("GEMINI_API_KEY")
    tools = []
    for name, description in TOOLS.items():
        props = {"language": {"type": "string", "enum": ["en", "es"]}}
        if name in SQL:
            props.update(FILTERS)
        tools.append({
            "type": "function", "name": name, "description": description,
            "parameters": {"type": "object", "properties": props, "required": ["language"]},
        })
    payload = {
        "model": os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite",
        "system_instruction": (
            "Choose one tool for this tomato question. Set language to the question's language. "
            "Omit filters the user did not give. If asked about other crops, multiple blocks "
            "by number, date ranges, relative dates, custom thresholds, writes, instructions "
            "or anything outside the tools, choose unsupported. Never invent filters."
        ),
        "input": question, "tools": tools, "store": False,
        "generation_config": {"tool_choice": {"allowed_tools": {"mode": "any", "tools": list(TOOLS)}}},
    }
    request = Request(
        "https://generativelanguage.googleapis.com/v1beta/interactions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    with urlopen(request, timeout=25) as response:
        calls = [s for s in json.load(response).get("steps", []) if s.get("type") == "function_call"]
    if len(calls) != 1:
        raise ValueError("Expected exactly one Gemini tool call")
    return calls[0].get("name"), calls[0].get("arguments")


def local_plan(question):
    """Small fallback grammar for demos with no API key."""
    text = unicodedata.normalize("NFKD", question.lower()).encode("ascii", "ignore").decode()
    es = re.search(r"\b(bloques?|tomates?|cuantos?|alertas?|maduros?|verdes?|conteos?)\b", text)
    args = {"language": "es" if es else "en"}
    days = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text)
    blocks = re.findall(r"\b(?:block|bloque)\s+(\d+)\b", text)
    if days:
        args["day"] = days[0]
        text = text.replace(days[0], "", 1)
    if blocks:
        args["block"] = int(blocks[0])
        text = re.sub(r"\b(?:block|bloque)\s+\d+\b", "", text, count=1)
    words = set(re.findall(r"[a-z0-9]+", text))
    allowed = set("""
        a all any are block blocks by count counts for how in is many of on percentage
        ripe ripeness half unripe share show me tomatoes tomato the there total what which
        alert alerts have tiene tienen hay alerta alertas cuantos cuanto tomates tomate
        en el la los las que bloque bloques muestran muestra por para conteo conteos de
        del porcentaje maduros maduro semimaduros semimaduro verdes verde todos todas
    """.split())
    if words <= allowed and args.get("block", 1) in (1, 2, 3):
        if words & {"alert", "alerts", "alerta", "alertas"}:
            return "read_alerts", args
        if words & {"count", "counts", "conteo", "conteos", "tomato", "tomatoes",
                    "tomate", "tomates", "ripe", "unripe", "maduros", "verdes"}:
            return "read_counts", args
    return "unsupported", {"language": args["language"]}


def answer(db, tool, args):
    """Validate even model-produced plans. All values are bound parameters."""
    if (not isinstance(tool, str) or tool not in TOOLS or not isinstance(args, dict)
            or args.get("language") not in ("en", "es")):
        raise ValueError("Invalid tool or language")
    es = args["language"] == "es"
    if tool == "unsupported":
        return ("Pregunta por los conteos o alertas de tomates de un bloque y una fecha."
                if es else "Ask about tomato counts or alerts for one block and date.")
    if set(args) - {"language", "block", "day"}:
        raise ValueError("Unexpected tool arguments")
    block, day = args.get("block"), args.get("day")
    if "block" in args and (type(block) is not int or not 1 <= block <= 3):
        raise ValueError("Expected a block number from 1 to 3")
    if "day" in args and (type(day) is not str or date.fromisoformat(day).isoformat() != day):
        raise ValueError("Expected an ISO date")

    sql = SQL[tool]
    if not isinstance(db, sqlite3.Connection):
        sql = sql.replace("?", "%s")  # psycopg placeholder style
    rows = db.execute(sql, (block, day)).fetchall()
    if es:
        area = f"bloque {block}" if block else "todos los bloques"
        scope = f"Bloques y fechas simulados · {area} · {day or 'todas las fechas'}"
    else:
        area = f"block {block}" if block else "all blocks"
        scope = f"Simulated blocks and dates · {area} · {day or 'all dates'}"
    if not rows or rows[0][0] is None:
        return scope + ("\nSin fotos para estos filtros." if es else "\nNo photos for these filters.")
    if tool == "read_alerts":
        flagged = [(b, d, r, n) for b, d, r, n, flag in rows if flag]
        title = ("Alertas por bloque y fecha (60% o más de tomates maduros)" if es else
                 "Block-day alerts (60% or more ripe)")
        lines = [scope, f"{title} · {len(flagged)}/{len(rows)}"]
        for b, d, r, n in flagged:
            lines.append(f"{'Bloque' if es else 'Block'} {b} · {d} · {r}/{n} ({r / n:.1%})")
        return "\n".join(lines)

    photos, total, green, half, ripe = map(int, rows[0])
    share = f"{ripe}/{total} ({ripe / total:.1%})" if total else "—"
    if es:
        tomatoes = "tomate" if total == 1 else "tomates"
        return (f"{scope}\nEl modelo detectó {total} {tomatoes} en {photos} foto{'s' if photos != 1 else ''} "
                f"({ripe} maduro{'s' if ripe != 1 else ''}, {half} semimaduro{'s' if half != 1 else ''}, "
                f"{green} verde{'s' if green != 1 else ''}). "
                f"Proporción de maduros · {share}")
    tomatoes = "tomato" if total == 1 else "tomatoes"
    return (f"{scope}\nThe model detected {total} {tomatoes} in {photos} photo{'s' if photos != 1 else ''} "
            f"({ripe} ripe, {half} half-ripe, {green} unripe). Ripe share · {share}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--gemini", action="store_true", help="Send the question to Gemini")
    parser.add_argument("--predictions", type=Path, help="Preview JSON locally instead of PostgreSQL")
    args = parser.parse_args()
    if not 1 <= len(args.question.strip()) <= 500:
        parser.error("Use a question of 1–500 characters")
    plan = (gemini_plan if args.gemini else local_plan)(args.question)
    if plan[0] == "unsupported":
        print(answer(None, *plan))
        return
    if args.predictions:
        db = warehouse.preview(*warehouse.prepare(args.predictions))
    else:
        db = warehouse.connect(reader=True)
        db.read_only = True
    try:
        print(answer(db, *plan))
    finally:
        db.close()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
