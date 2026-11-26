"""Git clean filter: a notebook without outputs and execution counts (stdin -> stdout).

Notebook outputs hold figures made from the challenge data and local paths, so they are kept out of the
repository; the notebook on disk keeps its outputs. Set up once per clone:
    git config filter.nbstrip.clean "python tools/nbstrip.py"
"""
import io, json, sys

nb = json.load(io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8"))
for cell in nb.get("cells", []):
    if cell.get("cell_type") == "code":
        cell["outputs"] = []
        cell["execution_count"] = None
    cell.get("metadata", {}).pop("execution", None)
out = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", newline="\n")
json.dump(nb, out, indent=1, ensure_ascii=False)
out.write("\n")
out.flush()
