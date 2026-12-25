# sum.py <log of swift test> <exit code> <seconds>: prints the results as lines that start with "SUM ". Exit 0 green, 1 failed, 65 no test ran.
import re, sys
text, code, seconds = open(sys.argv[1], encoding="utf-8", errors="replace").read(), int(sys.argv[2]), sys.argv[3]
done = re.findall(r"Test Case '([^']+)' (passed|failed|skipped) \(", text)
new = r"^\W+Test (?!run |case )(.+?)(?: with \d+ test cases?)? "
done += re.findall(new + r"(passed|failed) after [\d.]+ seconds", text, re.M)
done += [(name, "skipped") for name in re.findall(new + r"skipped[.:]", text, re.M)]
started = re.findall(r"Test Case '([^']+)' started", text) + re.findall(new + r"started\.", text, re.M)
names = {r: sorted(n for n, v in done if v == r) for r in ("passed", "failed", "skipped")}
names["not finished"] = sorted(set(started) - {n for n, _ in done})
run = len(names["passed"]) + len(names["failed"])
print(f"SUM tests: {run} run, " + ", ".join(f"{len(names[r])} {r}" for r in ("passed", "failed", "skipped")) + f", {seconds} s, swift test exit {code}" + " (time limit)" * (code == 124))
for r, most in ("failed", 80), ("not finished", 40), ("skipped", 25):
    for n in names[r][:most]: print(f"SUM   {r}: {n}")
    if len(names[r]) > most: print(f"SUM   {r}: {len(names[r]) - most} more")
for line in sorted(set(re.findall(r"^.*(?:error:|recorded an issue).*$", text, re.M)))[:40]: print("SUM", line.strip()[:500])
sys.exit(1 if code == 124 or names["failed"] or names["not finished"] else 65 if run == 0 else min(code, 1))
