"""Validated survey I/O. Survey IDs are join keys, never filenames."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import yaml
from dotenv import load_dotenv


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True)


def digest(obj):
    return hashlib.sha256(dump(obj).encode()).hexdigest()


def save(path, obj, *, lines=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as fp:
        try:
            if lines:
                for item in obj:
                    fp.write(dump(item) + "\n")
            else:
                fp.write(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        except BaseException:
            fp.close()
            Path(fp.name).unlink(missing_ok=True)
            raise
    os.replace(fp.name, path)


def records(path):
    path = Path(path)
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix in (".json", ".jsonl"))
        if not files:
            raise ValueError(f"No JSON/JSONL files in {path}")
        for file in files:
            yield from records(file)
    elif path.suffix == ".jsonl":
        with path.open(encoding="utf-8-sig") as fp:
            for i, line in enumerate(fp, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except ValueError as exc:
                        raise ValueError(f"Invalid JSON at {path}:{i}") from exc
    else:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        yield from data if isinstance(data, list) else [data]


def index(rows):
    result = {}
    for r in rows:
        key = r.get("survey_id")
        if not isinstance(key, str) or not key.strip() or key in result:
            raise ValueError(f"Invalid or duplicate survey_id: {key!r}")
        result[key] = r
    if not result:
        raise ValueError("No records")
    return result


def strings(items):
    return isinstance(items, list) and all(isinstance(x, str) and x.strip() for x in items)


def validate(s):
    for field in ("survey_id", "topic", "content"):
        if not isinstance(s.get(field), str) or not s[field].strip():
            raise ValueError(f"Missing or invalid {field}")
    if not strings(s.get("outline")):
        raise ValueError("outline must be an array of nonempty headings")
    refs = s.get("references")
    if not isinstance(refs, list):
        raise ValueError("references must be a list")
    ids = set()
    for ref in refs:
        if not isinstance(ref, dict) or type(ref.get("id")) not in (str, int):
            raise ValueError("Expected a reference object with a string or integer id")
        key = str(ref["id"]).strip()
        if not key or key in ids or key != str(ref["id"]):
            raise ValueError(f"Missing or duplicate reference ID {key!r}")
        ids.add(key)
    if "claims" in s:
        if not isinstance(s["claims"], list) or not s["claims"]:
            raise ValueError("Supply a non-empty claim list, or omit claims")
        for c in s["claims"]:
            if not strings([c.get("text")]) or not strings(c.get("citations")):
                raise ValueError("claims require text and a list of citation ID strings")
    return s


def surveys(path):
    return index(validate(s) for s in records(path))


def config(path):
    path = Path(path).resolve()
    load_dotenv(Path.cwd() / ".env", interpolate=False)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "evaluation" in cfg:
        cfg["evaluation"] = config(path.parent / cfg["evaluation"])
    else:
        root = path.parent / cfg.get("prompts", "../prompts")
        cfg["prompts"] = {str(p.relative_to(root).as_posix()): p.read_text(encoding="utf-8")
                          for p in sorted(root.rglob("*.txt"))}
    if "evaluation" not in cfg and not cfg.get("judges"):
        raise ValueError("Configure at least one judge")
    for j in cfg.get("judges", []) + ([cfg["writer"]] if "writer" in cfg else []):
        if "model_env" in j:
            var = j["model_env"]
            if not os.getenv(var):
                raise ValueError(f"Set {var} to an available model ID (see .env.example)")
            j["model"] = os.environ[var]
        if not j.get("model"):
            raise ValueError("Judge needs model or model_env")
    return cfg
