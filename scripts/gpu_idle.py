"""Stop Colab after 20 idle minutes, pausing the timer during training."""

from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time

session, target = sys.argv[1:3]
stamp = Path("outputs") / f"gpu-{session}.txt"
stamp.parent.mkdir(exist_ok=True)


def run(name):
    return subprocess.call(["make", f"_{name}", f"SESSION={session}"])


def read_rows():
    lines = stamp.read_text().splitlines() if stamp.exists() else []
    if lines and lines[-1].startswith("CURRENT="):
        current = int(lines.pop().split("=")[1])
        return lines, current
    # Preserve the previous single-record format on the next update.
    if len(lines) == 1 and lines[0].count(",") == 2:
        current = int(lines[0].split(",")[0])
        return [""] * current + lines, current
    return [], 14


def save(number, state, timestamp=None):
    rows, current = read_rows()
    if timestamp is None:
        timestamp = time.time()
    if rows and number != current:
        rows[current] = f"{current}, NOT_RUNNING, {rows[current].split(', ')[-1]}"
    while len(rows) <= number:
        rows.append("")
    rows[number] = f"{number}, {state}, {timestamp}"
    rows.append(f"CURRENT={number}")
    with NamedTemporaryFile("w", dir=stamp.parent, delete=False) as tmp:
        tmp.write("\n".join(rows) + "\n")
    Path(tmp.name).replace(stamp)


def load(number=None):
    rows, current = read_rows()
    if number is None:
        number = current
    if number >= len(rows) or not rows[number]:
        return current, "NOT_RUNNING", 0
    _, state, timestamp = rows[number].split(", ")
    return current, state, float(timestamp)


def watch(number):
    while True:
        time.sleep(60)
        current, state, last = load(number)
        if current != number or state == "NOT_RUNNING":
            return
        if state == "TRAINING":
            continue
        if last and time.time() - last >= 20 * 60:
            if run("gpu-stop") == 0:
                save(number, "NOT_RUNNING")
                return


if target == "timer":
    watch(int(sys.argv[3]))
    sys.exit()

number, state, _ = load()
training = sys.argv[3] == "1"
if target == "gpu-train":
    started = time.time()
    save(number, "TRAINING", started)
    try:
        sys.exit(run(target))
    finally:
        if load(number) == (number, "TRAINING", started):
            save(number, "RUNNING")

if target in ("gpu-benchmark", "gpu-exec") and state == "RUNNING":
    # Zero pauses the idle countdown during inference.
    save(number, "RUNNING", 0)
    try:
        sys.exit(run(target))
    finally:
        if load(number) == (number, "RUNNING", 0):
            save(number, "RUNNING")

status = run(target)
if status:
    sys.exit(status)

if target == "gpu-stop":
    save(number, "NOT_RUNNING")
elif target == "gpu-start":
    number = (number + 1) % 15
    save(number, "TRAINING" if training else "RUNNING")
    subprocess.Popen(
        [sys.executable, __file__, session, "timer", str(number)],
        start_new_session=True, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
