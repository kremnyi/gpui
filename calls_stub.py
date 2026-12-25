# calls_stub.py <call_engine.h> <out.c>: an empty call library, so that programs that link the call engine can be linked and tested without the 40 minutes of WebRTC.
import re, sys
from pathlib import Path
text = re.sub(r"#ifdef __APPLE__.*?#endif", "", Path(sys.argv[1]).read_text(), flags=re.S)
lines = ['#include "call_engine.h"']
for result, name, rest in re.findall(r"^CALL_ENGINE_API (.*?)\b(call_engine_\w+)\((.*)\);$", text, re.M):
    kind = result.strip()
    body = "" if kind == "void" else ' return "";' if "char" in kind else f" return ({kind}){{0}};" if kind == "CallEngineSamples" else " return 0;"
    lines.append(f"{result}{name}({rest}) {{{body} }}")
Path(sys.argv[2]).write_text("\n".join(lines) + "\n")
print(len(lines) - 1, "functions")
