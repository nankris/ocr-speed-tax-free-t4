"""Convert Granite DocLang output outside the timed inference region."""
import json
import sys
from pathlib import Path
from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer

path = Path(sys.argv[1])
rows = [json.loads(line) for line in path.read_text().splitlines()]
for row in rows:
    try:
        row["markdown"] = DocLangDocDeserializer().deserialize_str(row["text"]).export_to_markdown()
    except Exception as exc:
        row["markdown"] = None
        row["md_error"] = repr(exc)[:300]
path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
