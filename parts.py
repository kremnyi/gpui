# parts.py <regex> [options of swift ...]: runs the built XCTest tests of the package in this folder, one process per processor,
# then every test that failed or did not finish again alone. Prints lines that start with "SUM ". Exit 0 green, 1 failed, 65 no test ran.
import collections, concurrent.futures, os, re, subprocess, sys, tempfile, threading, time
from pathlib import Path
pattern, options, began = sys.argv[1], sys.argv[2:], time.time()
if os.name == "nt":  # swift test does the same: the program finds XCTest beside the SDK
    folders = [str(p) for p in Path(os.environ["SDKROOT"]).parents[1].glob("Library/*Test*/usr/bin64")]
    os.environ["PATH"] = os.pathsep.join([*folders, os.environ["PATH"]])
def swift(*words): return subprocess.run(["swift", *words, *options], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
bundles = sorted(Path(swift("build", "--show-bin-path").stdout.strip().splitlines()[-1]).glob("*.xctest"), key=lambda x: x.stat().st_mtime)
bundle = next((x for x in bundles if x.name == f"{os.environ.get('P')}PackageTests.xctest"), bundles[-1] if bundles else None)  # the kept build folder can hold the tests of another package
listed = swift("test", "list", "--skip-build")
lines = [line.strip() for line in listed.stdout.splitlines()]
tests = sorted({line for line in lines if re.fullmatch(r"\w+\.\w+/\w+", line) and re.search(pattern, line)})
other = [line for line in lines if line.endswith(")") and "." in line and re.search(pattern, line)]
if not bundle or not tests: print(f"SUM no XCTest test for {pattern}: {listed.stderr[-400:]}"); sys.exit(65)
program = ["xcrun", "xctest", "-XCTest"] if sys.platform == "darwin" else [str(bundle)]
result, slow, lock = {}, {}, threading.Lock()  # test: passed, failed or skipped

def run(names):
    module = names[0].split(".")[0]; classes = collections.defaultdict(list)
    for name in names: classes[name.split("/")[0]].append(name)
    words = [x for c, some in classes.items() for x in ([c] if len(some) == count[c] else some)]
    with tempfile.TemporaryFile() as file:
        try: code = subprocess.run([*program, ",".join(words), *([str(bundle)] if sys.platform == "darwin" else [])], stdout=file, stderr=subprocess.STDOUT, timeout=1500).returncode
        except subprocess.TimeoutExpired: code = "time limit"
        file.seek(0); text = file.read().decode("utf-8", "replace")
    text = re.sub(r"Test Case '-\[\w+\.(\w+) (\w+)\]'", r"Test Case '\1.\2'", text)  # the Mac writes -[Module.Class test]
    found = {f"{module}.{a}/{b}": (kind, float(s)) for a, b, kind, s in re.findall(r"Test Case '(\w+)\.(\w+)' (passed|failed|skipped) \(([\d.]+)", text)}
    begun = [f"{module}.{a}/{b}" for a, b in re.findall(r"Test Case '(\w+)\.(\w+)' started", text)]
    with lock:
        print(text, end="", flush=True)
        for name, (kind, s) in found.items(): result[name] = kind; slow[name] = s
    left = [name for name in names if name not in found]
    if left and begun and begun[-1] in left: left.remove(begun[-1]); print(f"SUM   {begun[-1]} ended its process ({code})", flush=True)  # the others of this part go on
    elif not found: return []
    return left

count = collections.Counter(name.split("/")[0] for name in tests); jobs = os.cpu_count() or 4
units = [[name] for name in tests] if len(tests) < 200 else [[n for n in tests if n.startswith(c + "/")] for c, _ in sorted(count.items(), key=lambda x: ("Fuzz" not in x[0], -x[1]))]
size, parts = len(tests) / (jobs * 6), []
for unit in units:  # a part has tests of one module only, because the output does not name the module
    if parts and len(parts[-1]) + len(unit) <= size and parts[-1][0].split(".")[0] == unit[0].split(".")[0]: parts[-1] += unit
    else: parts.append(list(unit))
with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
    while parts: parts = [left for left in pool.map(run, parts) if left]
together = [name for name in tests if result.get(name, "not finished") in ("failed", "not finished")]
for name in together[:60]: result.pop(name, None); print(f"== again alone: {name}", flush=True); run([name])
bad = [name for name in tests if result.get(name, "not finished") in ("failed", "not finished")]
kinds = collections.Counter(result.values())
print(f"SUM tests: {kinds['passed'] + kinds['failed']} run, {kinds['passed']} passed, {len(bad)} failed, {kinds['skipped']} skipped, {time.time() - began:.0f} s in {jobs} processes")
for name in bad: print(f"SUM   {result.get(name, 'not finished')}: {name}")
for name in together:
    if name not in bad: print(f"SUM   passed only when it ran alone: {name}")
print("SUM   slowest: " + ", ".join(f"{n.split('.', 1)[1]} {s:.0f} s" for n, s in sorted(slow.items(), key=lambda x: -x[1])[:5]))
if other:  # tests of Swift Testing run at the same time inside one process anyway
    begun = time.time(); log = Path(tempfile.gettempdir()) / "other.log"
    with log.open("w") as file: code = subprocess.run(["swift", "test", "--skip-build", "--disable-xctest", *options, *(["--filter", pattern] if pattern != "." else [])], stdout=file, stderr=subprocess.STDOUT).returncode
    print(log.read_text(encoding="utf-8", errors="replace"), flush=True); print(f"SUM {len(other)} tests of Swift Testing:", flush=True)
    if subprocess.run([sys.executable, Path(__file__).with_name("sum.py"), log, str(code), f"{time.time() - begun:.0f}"]).returncode: sys.exit(1)
sys.exit(1 if bad else 0)
