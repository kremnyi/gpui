# times.py <git checkout> ...: gives every file a time that is made from its content. Then a build folder from another machine stays valid,
# and only the files that really changed compile again (swift build compares size and time).
import os, subprocess, sys
n = 0
for root in sys.argv[1:]:
    rows = [row.split(b"\t", 1) for row in subprocess.run(["git", "-C", root, "ls-files", "-s", "-z"], stdout=subprocess.PIPE).stdout.split(b"\0") if row]
    crates = tuple(name[:-10] for _, name in rows if name.endswith(b"/Cargo.toml"))  # cargo looks for files that are newer than its output, so its files keep their time
    for about, name in rows:
        mode, sha, _ = about.split()
        if mode == b"160000" or name.startswith(crates): continue
        when = 1500000000 + int(sha[:7], 16)
        try: os.utime(os.path.join(os.fsencode(root), name), (when, when), **({} if os.name == "nt" else {"follow_symlinks": False})); n += 1
        except OSError: pass
print(f"times of {n} files set")
