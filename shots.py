# shots.py <folder of the program> <output folder> <folder with shots.txt and the sample files>: takes the pictures of the Linux app that shots.txt asks for,
# one line each: <name> <options of the program>. "@" before the options: without the sample account. Every picture has its own new account, one process per processor.
import concurrent.futures, json, os, shlex, subprocess, sys, tempfile, time
from pathlib import Path
program, out, extra = (Path(x).resolve() for x in sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)
lines = [line for line in (extra / "shots.txt").read_text().splitlines() if line.strip() and not line.startswith("#")]

def shot(line):
    name, _, words = line.partition(" "); words = words.strip(); sample = [] if words.startswith("@") else ["--sample", str(extra)]
    began = time.time()
    with tempfile.TemporaryDirectory() as home:
        env = {**os.environ, "HOME": home, "XDG_CONFIG_HOME": home, "XDG_DATA_HOME": home, "XDG_CACHE_HOME": home}
        options = shlex.split(words.lstrip("@"))
        while options and options[0].startswith("TG_"): key, value = options.pop(0).split("=", 1); env[key] = value
        call = [str(program / "Telegram"), "--root", home + "/root", *sample, *options, "--shot", str(out / f"{name}.png"), "--tree", str(out / f"{name}.json")]
        try: done = subprocess.run(call, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=240); code, log = done.returncode, done.stdout
        except subprocess.TimeoutExpired as late: code, log = "time limit", late.output or b""
    text = log.decode("utf-8", "replace"); (out / f"{name}.log").write_text(text)
    try: texts = len({e.get("text") for e in json.loads((out / f"{name}.json").read_text()) if e.get("text")})
    except Exception: texts = "no tree"
    warnings = [l for l in text.splitlines() if l.strip()]
    return f"SUM {name}: exit {code}, {texts} texts, {time.time() - began:.0f} s" + (f" | {len(warnings)} lines: {warnings[0][:200]}" if warnings else "")

with concurrent.futures.ThreadPoolExecutor(os.cpu_count() or 4) as pool:
    for row in pool.map(shot, lines): print(row, flush=True)
print(f"SUM {len(list(out.glob('*.png')))} of {len(lines)} pictures")
