from pathlib import Path

p = Path("backend/app/config.py")
text = p.read_text(encoding="utf-8")

marker = "Respond with ONLY a JSON object:"
idx = text.find(marker)
if idx == -1:
    raise SystemExit("Could not find the JSON block marker in config.py")

head = text[: idx + len(marker)]
tail = text[idx + len(marker):]

def fix_json_block(s: str) -> str:
    out = []
    i = 0
    while i < len(s):
        c = s[i]
        if c == "{":
            if s[i:i+2] == "{{":
                out.append("{{")
                i += 2
                continue
            for name in ("service_lines", "context", "collected", "missing"):
                token = "{" + name + "}"
                if s.startswith(token, i):
                    out.append(token)
                    i += len(token)
                    break
            else:
                out.append("{")
                i += 1
            continue
        if c == "}":
            if s[i:i+2] == "}}":
                out.append("}}")
                i += 2
                continue
            out.append("}")
            i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)

end = tail.find('"""')
if end == -1:
    raise SystemExit("Could not find the closing triple-quote after the JSON block")

block = tail[:end]
fixed = fix_json_block(block)
new_text = head + fixed + tail[end:]
p.write_text(new_text, encoding="utf-8")
print("patched")
