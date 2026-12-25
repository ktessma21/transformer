"""Send local Python source and an optional call to the synced Colab project."""

import ast
import json
import os
from pathlib import Path
import subprocess
import sys

file = os.getenv("FILE")
cell = os.getenv("CELL")
function = os.getenv("FUNCTION")
code = os.getenv("CODE", "")
source = ""

if file and file.endswith(".ipynb"):
    cells = json.loads(Path(file).read_text())["cells"]
    if function:
        if cell:
            sys.exit("Choose either FUNCTION or CELL.")
        matches = []
        for index, item in enumerate(cells):
            if item["cell_type"] != "code":
                continue
            try:
                nodes = ast.parse("".join(item["source"])).body
            except SyntaxError:
                continue  # Skip non-Python cells such as %%bash.
            if any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                   and node.name == function for node in nodes):
                matches.append(index)
        if not matches:
            sys.exit(f"No top-level Python function named {function} found in {file}.")
        if len(matches) > 1:
            sys.exit(f"{function} is defined in cells {matches}. Use CELL instead.")
        cell = str(matches[0])
    if not cell or not cell.isdecimal() or int(cell) >= len(cells):
        sys.exit("Set FUNCTION or a zero-based notebook CELL index.")
    selected = cells[int(cell)]
    if selected["cell_type"] != "code":
        sys.exit("CELL must select a Python code cell.")
    source = "".join(selected["source"])
elif cell or function:
    sys.exit("CELL and FUNCTION require FILE=path/to/notebook.ipynb")
elif file:
    source = Path(file).read_text()
elif not code.strip():
    sys.exit("Provide CODE or FILE to gpu-exec.")

# Compile separately so file-level imports and tracebacks work as expected.
program = f"""%%bash
set -e
if [ -d /content/transformer ]; then
    cd /content/transformer
fi
python -u - <<'PYTHON'
import torch
torch.set_default_device("cuda")
exec(compile({source!r}, {file or '<file>'!r}, "exec"))
exec(compile({code!r}, "<CODE>", "exec"))
PYTHON
"""
sys.exit(subprocess.run(sys.argv[1:], input=program, text=True).returncode)
