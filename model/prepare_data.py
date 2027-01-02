"""Prepare a UTF-8 text corpus from permitted plain text or chat JSONL."""
import argparse
import json
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Source .txt or JSONL file")
    parser.add_argument("--output", default="../data/train.txt")
    args = parser.parse_args()
    source = Path(args.input)
    if not source.is_file():
        raise SystemExit(f"Input file not found: {source}")
    raw = source.read_text(encoding="utf-8")
    if source.suffix.lower() == ".jsonl":
        sections = []
        for line_number, line in enumerate(raw.splitlines(), 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Invalid JSON on line {line_number}: {exc}") from exc
            messages = item.get("messages")
            if not isinstance(messages, list):
                raise SystemExit(f"Line {line_number} needs a 'messages' array.")
            for message in messages:
                if not isinstance(message, dict) or message.get("role") not in ("user", "assistant"):
                    raise SystemExit(f"Line {line_number} contains an unsupported message.")
                text = message.get("content")
                if not isinstance(text, str) or not text.strip():
                    continue
                sections.append(f"{message['role'].upper()}: {text.strip()}")
            sections.append("")
        raw = "\n".join(sections)
    cleaned = "\n".join(line.rstrip() for line in raw.replace("\r\n", "\n").replace("\r", "\n").splitlines()).strip()
    if len(cleaned.encode("utf-8")) < 2048:
        raise SystemExit("Prepared corpus is under 2 KB. Add a larger, varied corpus before training.")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(cleaned + "\n", encoding="utf-8")
    print(f"Prepared {len(cleaned):,} characters ({len(cleaned.encode('utf-8')):,} bytes) at {output}")

if __name__ == "__main__":
    main()
