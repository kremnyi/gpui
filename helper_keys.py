# helper_keys.py <group>=<package>:<product>,<product> ...   (Linux, in the root of a checkout of telegram-macos)
# Prints "<group> <path> <path> ..." with all that the helper programs of this group are made from: the Swift targets that they
# link (swift package dump-package) and the Rust crates behind the functions that these targets name.
# A group whose inputs are not clear gets no line, then its key keeps the whole of rust/.
import concurrent.futures, functools, json, os, re, subprocess, sys, tomllib

BASE = ["rust/Cargo.lock", "rust/Cargo.toml", "rust/rust-toolchain.toml", "rust/app/Cargo.toml", "rust/app/build.sh", "rust/app/src/lib.rs",
        "core-xprojects/keep-c-functions.sh", "packages/Loom", "packages/TelegramRust"]
ROOT = os.getcwd()
SCRATCH = os.environ.get("RUNNER_TEMP", "/tmp") + "/dump"
rel = lambda *p: os.path.relpath(os.path.join(ROOT, *p), ROOT)
read = functools.lru_cache(None)(lambda p: open(p, encoding="utf-8", errors="replace").read())


@functools.lru_cache(None)
def dump(folder):
    r = subprocess.run(["swift", "package", "--package-path", folder, "--scratch-path", SCRATCH + "/" + folder, "dump-package"], capture_output=True, text=True, timeout=120)
    if r.returncode: raise ValueError(f"no manifest of {folder}: {r.stderr[-300:]}")
    return json.loads(r.stdout)


def used(dependency):
    c = next((x for x in dependency if isinstance(x, dict)), None)
    return not c or not c.get("platformNames") or "linux" in c["platformNames"]


def swift(folder, products):
    """the folders and manifests of all targets of these products, also in other packages of the repository"""
    paths, seen, todo = set(), set(), []
    def product(folder, name):
        p = next((x for x in dump(folder)["products"] if x["name"] == name), None)
        targets = p["targets"] if p else [t["name"] for t in dump(folder)["targets"] if t["name"] == name]
        if not targets: raise ValueError(f"no product {name} in {folder}")
        todo.extend((folder, t) for t in targets)
    for name in products: product(folder, name)
    while todo:
        key = folder, name = todo.pop()
        if key in seen: continue
        seen.add(key)
        manifest = dump(folder)
        targets = {t["name"]: t for t in manifest["targets"]}
        t = targets[name]
        if t["type"] not in ("regular", "executable", "system"): raise ValueError(f"{folder} {name} is a {t['type']}")
        path = rel(folder, t.get("path") or "Sources/" + name)
        if not os.path.isdir(path) or path.startswith(".."): raise ValueError(f"no folder {path}")
        paths |= {path, folder + "/Package.swift"}
        for d in t["dependencies"]:
            kind, v = next(iter(d.items()))
            if not used(v): continue
            if kind == "target" or (kind == "byName" and v[0] in targets): todo.append((folder, v[0])); continue
            near = [next(iter(x.values()))[0] for x in manifest["dependencies"]]
            if any("location" in x for x in near): raise ValueError(f"{folder} needs a package from the network")
            near = {rel(x["path"]): {x["identity"].lower(), (x.get("nameForTargetDependencyResolutionOnly") or "").lower()} for x in near}
            if kind == "product": other = [f for f, names in near.items() if (v[1] or "").lower() in names]
            else: other = [f for f in near if f != "packages/Loom" and any(p["name"] == v[0] for p in dump(f)["products"])]
            if len(other) != 1: raise ValueError(f"{folder} {name}: the package of {v[0]} is not clear")
            if other[0] != "packages/Loom": product(other[0], v[0])  # Loom is a submodule and in every key as a whole
    return paths


def rust(paths):
    """the Rust sources behind the C functions that the files in these folders name"""
    modules = {f[:-3]: read("rust/app/src/" + f) for f in os.listdir("rust/app/src") if f.endswith(".rs") and f != "lib.rs"}
    if any(os.path.isdir("rust/app/src/" + f) for f in os.listdir("rust/app/src")): raise ValueError("rust/app/src has folders")
    owner = {}
    for file, text in {**modules, "lib": read("rust/app/src/lib.rs")}.items():
        for block in re.findall(r"border!\s*\{([^}]*)\}", text):
            for s, m in re.findall(r"(\w+)\s*=\s*(?:(\w+)::)?\w+\s*;", block): owner[s] = m or file
    header = read("packages/TelegramRust/Sources/CTelegramRust/telegram_rust.h")
    functions = set(re.findall(r"\b(?:loom|telegram)_\w+", header)) - {"loom_bridge_free", "loom_bridge_read"}
    names = set()
    for path in paths - {"packages/TelegramRust/Sources/CTelegramRust", "packages/TelegramRust/Sources/TelegramRust"}:
        for folder, _, files in os.walk(path) if os.path.isdir(path) else []:
            for f in files:
                f = os.path.join(folder, f)
                if os.path.islink(f) and rel(os.path.realpath(f)) != rel(f): raise ValueError(f"{f} is a link")
                names |= set(re.findall(r"\b(?:loom|telegram)_\w+", read(f)))
    todo = []
    for s in names & functions:
        if owner.get(s) not in modules: raise ValueError(f"no Rust module for {s}")
        todo.append(owner[s])
    out, seen, crates = set(), set(), []
    known = tomllib.loads(read("rust/app/Cargo.toml"))
    tables = lambda c: [t for x in [c, *c.get("target", {}).values()] for k in ("dependencies", "build-dependencies") for t in [x.get(k, {})]]
    local = lambda folder, c: {n: rel(folder, d["path"]) for t in tables(c) for n, d in t.items() if isinstance(d, dict) and "path" in d}
    if "workspace = true" in read("rust/app/Cargo.toml"): raise ValueError("workspace dependencies")
    always = re.sub(r"border!\s*\{[^}]*\}|(?m:^\s*(?:pub )?mod \w+;)", "", read("rust/app/src/lib.rs"))
    calls = lambda text: [f for n, f in local("rust/app", known).items() if re.search(r"\b" + n.replace("-", "_") + r"\b", text)]
    crates += calls(always)
    while todo:
        m = todo.pop()
        if m in seen: continue
        seen.add(m); out.add(f"rust/app/src/{m}.rs")
        todo += [x for x in modules if re.search(r"\b" + x + r"::|\b(?:crate|super)::(?:\{[^}]*\b)?" + x + r"\b", modules[m])]
        crates += calls(modules[m])
    while crates:
        c = crates.pop()
        if c in out or c.startswith("packages/Loom/"): continue
        if not c.startswith("rust/"): raise ValueError(f"the crate {c} is outside rust")
        out.add(c); text = read(c + "/Cargo.toml")
        if re.search(r"(?<!edition\.)workspace = true", text): raise ValueError(f"{c} has workspace dependencies")
        crates += local(c, tomllib.loads(text)).values()
        for folder, _, files in os.walk(c + "/src"):
            for f in files:
                for x in re.findall(r'include(?:_str|_bytes)?!\(\s*"([^"]+)"', read(os.path.join(folder, f))) if f.endswith(".rs") else []:
                    x = rel(folder, x)
                    if not x.startswith(c + "/"): out.add(x)
    return out


def group(spec):
    name, _, what = spec.partition("=")
    folder, _, products = what.partition(":")
    try:
        found = swift(folder, products.split(","))
        return " ".join([name, *BASE, *sorted((found | rust(found)) - set(BASE))])
    except Exception as e:  # noqa: BLE001  not clear means the wide key, never a red run
        print(f"SUM the helper key of {name} stays wide: {type(e).__name__} {e}", file=sys.stderr)


with concurrent.futures.ThreadPoolExecutor(4) as pool:
    print("\n".join(filter(None, pool.map(group, sys.argv[1:]))))
