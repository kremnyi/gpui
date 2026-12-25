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
if os.name == "nt" and bundle and "invalid list test JSON" in listed.stderr:  # a long list is cut off in the pipe of swift test: ask the program itself, into a file
    import json
    with tempfile.TemporaryFile() as file:
        subprocess.run([str(bundle), "--dump-tests-json"], stdout=file, stderr=subprocess.DEVNULL, timeout=300)
        file.seek(0); text = file.read().decode("utf-8", "replace")
    try: lines = [f"{c['name']}/{t['name']}" for part in json.loads(text[text.find("{"):])["tests"] for c in part["tests"] for t in c["tests"]]
    except ValueError as error: print(f"SUM the program's own list of {len(text)} characters is broken too: {error}")
tests = sorted({line for line in lines if re.fullmatch(r"\w+\.\w+/\w+", line) and re.search(pattern, line)})
other = [line for line in lines if line.endswith(")") and "." in line and re.search(pattern, line)]
if not bundle or not tests: print(f"SUM no XCTest test for {pattern}: {listed.stderr[-400:]}"); sys.exit(65)
program = ["xcrun", "xctest", "-XCTest"] if sys.platform == "darwin" else [str(bundle)]
result, slow, lock = {}, {}, threading.Lock()  # test: passed, failed or skipped
incomplete = threading.Event()

def run(names):
    module = names[0].split(".")[0]; classes = collections.defaultdict(list)
    for name in names: classes[name.split("/")[0]].append(name)
    words = [x for c, some in classes.items() for x in ([c] if len(some) == whole[c] else some)]
    with tempfile.TemporaryFile() as file:
        try: code = subprocess.run([*program, ",".join(words), *([str(bundle)] if sys.platform == "darwin" else [])], stdout=file, stderr=subprocess.STDOUT, timeout=1500).returncode
        except subprocess.TimeoutExpired: code = "time limit"
        file.seek(0); text = file.read().decode("utf-8", "replace")
    text = re.sub(r"Test Case '-\[\w+\.(\w+) (\w+)\]'", r"Test Case '\1.\2'", text)  # the Mac writes -[Module.Class test]
    found = {f"{module}.{a}/{b}": (kind, float(s)) for a, b, kind, s in re.findall(r"Test Case '(\w+)\.(\w+)' (passed|failed|skipped) \(([\d.]+)", text)}
    begun = [f"{module}.{a}/{b}" for a, b in re.findall(r"Test Case '(\w+)\.(\w+)' started", text)]
    if shard and (set(found) != set(names) or collections.Counter(begun) != collections.Counter(names)
                  or code != (1 if any(k == 'failed' for k, _ in found.values()) else 0)):
        incomplete.set()
    with lock:
        print(text, end="", flush=True)
        for name, (kind, s) in found.items(): result[name] = kind; slow[name] = s
    left = [name for name in names if name not in found]
    if left and begun and begun[-1] in left: left.remove(begun[-1]); print(f"SUM   {begun[-1]} ended its process ({code})", flush=True)  # the others of this part go on
    elif len(left) == len(names): return []  # nothing of this part ended: again would be without end, "again alone" takes it
    return left

whole = collections.Counter(x.split("/")[0] for x in set(lines) if re.fullmatch(r"\w+\.\w+/\w+", x))
count = collections.Counter(name.split("/")[0] for name in tests); jobs = os.cpu_count() or 4
hot = 'ChatUITests.ChatHistoryMediaModeTests'
shard = sys.platform == 'linux' and os.environ.get('P') == 'ChatUI' and count[hot] >= 100 and jobs > 1
if shard:
    # The old single class consumed 97% of a 4-core run. Spread sorted methods
    # over short batches, leaving the other classes intact. No more runners.
    if listed.returncode or bundle.name != 'ChatUIPackageTests.xctest':
        print('SUM ChatUI discovery or bundle mismatch; no partial pass'); sys.exit(1)
    jobs = min(jobs, 4)
    methods = [n for n in tests if n.startswith(hot + '/')]
    groups = min(len(methods), jobs * 6)
    units = [methods[i::groups] for i in range(groups)]
    units.extend([n for n in tests if n.startswith(c + '/')] for c in sorted(count) if c != hot)
    if sorted(n for group in units for n in group) != tests:
        raise SystemExit('ChatUI selection changed while scheduling')
    print(f'SUM scheduler: chat-balanced-v1; {len(methods)} methods in {groups} batches, {jobs} workers', flush=True)
else:
    units = [[name] for name in tests] if len(tests) < 200 else [[n for n in tests if n.startswith(c + "/")] for c, _ in sorted(count.items(), key=lambda x: ("Fuzz" not in x[0], -x[1]))]
size, parts = len(tests) / (jobs * 6), []
for unit in units:  # a part has tests of one module only, because the output does not name the module
    if parts and len(parts[-1]) + len(unit) <= size and parts[-1][0].split(".")[0] == unit[0].split(".")[0]: parts[-1] += unit
    else: parts.append(list(unit))
with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
    while parts:
        parts = [left for left in pool.map(run, parts) if left]
        if shard: break
if incomplete.is_set():
    print('SUM   not finished: unexpected test inventory or process exit')
together = [name for name in tests if result.get(name, "not finished") in ("failed", "not finished")]
# A balanced run reports its first result, never a green retry of a red test.
if not shard:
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
sys.exit(1 if bad or incomplete.is_set() else 0)
