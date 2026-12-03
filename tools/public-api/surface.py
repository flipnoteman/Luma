#!/usr/bin/env python3
"""Public API surface of a crate from its rustdoc JSON (the stand-in for `cargo public-api`, which is not installed here).

Prints one sorted line per public item: `path kind signature`, following re-exports, struct fields, enum variants, inherent
methods and the methods and associated items of public traits; auto-trait and blanket impls are left out, trait impls are listed as
`impl Trait for Type`. Two listings diff with `diff` (or `surface.py --diff OLD.json NEW.json`).
Make the JSON with: cargo +nightly rustdoc -p <package> --lib -- -Z unstable-options --output-format json
Usage: surface.py CRATE.json            print the surface
       surface.py --diff OLD.json NEW.json  print `-` removed / `+` added / `~` changed lines
"""
import json
import sys


def ty(t):
    if t is None:
        return "()"
    if not isinstance(t, dict):
        return str(t)
    (k, v), = t.items()
    if k == "primitive":
        return v
    if k == "generic":
        return v
    if k == "resolved_path":
        return v["path"].split("::")[-1] + args(v.get("args"))
    if k == "borrowed_ref":
        lt = (v["lifetime"] + " ") if v.get("lifetime") else ""
        return "&" + lt + ("mut " if v["is_mutable"] else "") + ty(v["type"])
    if k == "raw_pointer":
        return "*" + ("mut " if v["is_mutable"] else "const ") + ty(v["type"])
    if k == "slice":
        return "[" + ty(v) + "]"
    if k == "array":
        return "[" + ty(v["type"]) + "; " + str(v["len"]) + "]"
    if k == "tuple":
        return "(" + ", ".join(ty(x) for x in v) + ")"
    if k == "impl_trait":
        return "impl " + " + ".join(bound(b) for b in v)
    if k == "dyn_trait":
        return "dyn " + " + ".join(ty({"resolved_path": p["trait"]}) for p in v["traits"])
    if k == "qualified_path":
        return f"<{ty(v['self_type'])}>::{v['name']}"
    if k == "function_pointer":
        return "fn(" + ", ".join(ty(i[1]) for i in v["sig"]["inputs"]) + ") -> " + ty(v["sig"]["output"])
    return k


def args(a):
    if not a:
        return ""
    if "angle_bracketed" in a:
        parts = []
        for x in a["angle_bracketed"]["args"]:
            if "type" in x:
                parts.append(ty(x["type"]))
            elif "lifetime" in x:
                parts.append(x["lifetime"])
            elif "const" in x:
                parts.append(str(x["const"].get("expr")))
        for c in a["angle_bracketed"].get("constraints", []):
            parts.append(c["name"] + "=" + (ty(c["binding"].get("equality", {}).get("type")) if "equality" in c["binding"] else "..."))
        return "<" + ", ".join(parts) + ">" if parts else ""
    if "parenthesized" in a:
        p = a["parenthesized"]
        return "(" + ", ".join(ty(x) for x in p["inputs"]) + ")" + (" -> " + ty(p["output"]) if p.get("output") else "")
    return ""


def bound(b):
    if "trait_bound" in b:
        return ty({"resolved_path": b["trait_bound"]["trait"]})
    if "outlives" in b:
        return b["outlives"]
    return "?"


def generics(g):
    ps = [p["name"] for p in g.get("params", []) if not p["name"].startswith("impl ")]
    return "<" + ", ".join(ps) + ">" if ps else ""


def fsig(f):
    s = f["sig"]
    ins = ", ".join(("self" if n == "self" else n + ": " + ty(t)) if n != "self" else ty(t).replace("Self", "self") if ty(t) != "Self" else "self" for n, t in s["inputs"])
    out = s.get("output")
    head = f.get("header", {})
    pre = ("const " if head.get("is_const") else "") + ("async " if head.get("is_async") else "") + ("unsafe " if head.get("is_unsafe") else "")
    return pre + "fn" + generics(f["generics"]) + "(" + ins + ")" + (" -> " + ty(out) if out else "")


class Surface:
    def __init__(self, path):
        self.d = json.load(open(path))
        self.ix = self.d["index"]
        self.lines = set()
        self.seen = set()

    def item(self, i):
        return self.ix.get(str(i))

    def public(self, it):
        return it is not None and it.get("visibility") in ("public", "default")

    def add(self, path, kind, sig="", it=None):
        attrs = it.get("attrs", []) if it else []
        flags = []
        if any("non_exhaustive" in json.dumps(a) for a in attrs):
            flags.append("#[non_exhaustive]")
        if it and it.get("deprecation"):
            flags.append("#[deprecated]")
        hidden = any("doc(hidden)" in json.dumps(a).replace(" ", "") for a in attrs)
        if hidden:
            flags.append("#[doc(hidden)]")
        self.lines.add(f"{path} {kind}{(' ' + sig) if sig else ''}{(' ' + ' '.join(flags)) if flags else ''}")

    def walk(self, i, path):
        it = self.item(i)
        if it is None:
            return
        (k, v), = it["inner"].items()
        if k == "module":
            if (i, path) in self.seen:
                return
            self.seen.add((i, path))
            if not v.get("is_crate"):
                self.add(path, "mod", "", it)
            for c in v["items"]:
                ci = self.item(c)
                if self.public(ci):
                    name = ci["name"] or ""
                    self.walk(c, f"{path}::{name}" if ci["inner"].get("use") is None else path)
        elif k == "use":
            target = v.get("id")
            if v["is_glob"]:
                t = self.item(target)
                if t is not None and "module" in t["inner"]:
                    for c in t["inner"]["module"]["items"]:
                        ci = self.item(c)
                        if self.public(ci):
                            self.walk(c, f"{path}::{ci['name']}")
                return
            if target is None or self.item(target) is None:
                self.add(f"{path}::{v['name']}", "use", v["source"], it)
            else:
                self.walk(target, f"{path}::{v['name']}")
        elif k == "struct":
            self.add(path, "struct", generics(v["generics"]), it)
            kind = v["kind"]
            fields = kind.get("plain", {}).get("fields", []) if isinstance(kind, dict) else []
            if isinstance(kind, dict) and "tuple" in kind:
                fields = [f for f in kind["tuple"] if f is not None]
            for f in fields:
                fi = self.item(f)
                if self.public(fi):
                    self.add(f"{path}.{fi['name']}", "field", ty(fi["inner"]["struct_field"]), fi)
            self.impls(v["impls"], path)
        elif k == "enum":
            self.add(path, "enum", generics(v["generics"]), it)
            for var in v["variants"]:
                vi = self.item(var)
                vk = vi["inner"]["variant"]["kind"]
                if isinstance(vk, dict) and "struct" in vk:
                    fs = [self.item(f) for f in vk["struct"]["fields"]]
                    sig = "{ " + ", ".join(f"{f['name']}: {ty(f['inner']['struct_field'])}" for f in fs) + " }"
                elif isinstance(vk, dict) and "tuple" in vk:
                    sig = "(" + ", ".join(ty(self.item(f)["inner"]["struct_field"]) if f is not None else "_" for f in vk["tuple"]) + ")"
                else:
                    sig = ""
                self.add(f"{path}::{vi['name']}", "variant", sig, vi)
            self.impls(v["impls"], path)
        elif k == "union":
            self.add(path, "union", "", it)
        elif k == "trait":
            self.add(path, "trait", generics(v["generics"]) + (": " + " + ".join(bound(b) for b in v["bounds"]) if v["bounds"] else ""), it)
            for m in v["items"]:
                self.member(m, path)
        elif k == "function":
            self.add(path, "fn", fsig(v["function"] if "function" in v else v), it)
        elif k == "constant":
            self.add(path, "const", ty(v["type"]), it)
        elif k == "static":
            self.add(path, "static", ty(v["type"]), it)
        elif k == "type_alias":
            self.add(path, "type", ty(v["type"]), it)
        elif k == "macro":
            self.add(path, "macro", "", it)
        else:
            self.add(path, k, "", it)

    def member(self, m, path):
        mi = self.item(m)
        if mi is None:
            return
        (k, v), = mi["inner"].items()
        name = f"{path}::{mi['name']}"
        if k == "function":
            self.add(name, "fn", fsig(v), mi)
        elif k == "assoc_const":
            self.add(name, "const", ty(v["type"]), mi)
        elif k == "assoc_type":
            self.add(name, "type", "", mi)

    def impls(self, impls, path):
        for i in impls:
            im = self.item(i)
            if im is None:
                continue
            v = im["inner"]["impl"]
            if v["is_synthetic"] or v.get("blanket_impl"):
                continue
            if v["trait"] is None:
                for m in v["items"]:
                    mi = self.item(m)
                    if self.public(mi):
                        self.member(m, path)
            else:
                self.lines.add(f"{path} impl {'!' if v['is_negative'] else ''}{ty({'resolved_path': v['trait']})}")

    def run(self):
        self.walk(self.d["root"], self.ix[str(self.d["root"])]["name"])
        return sorted(self.lines)


def main():
    if sys.argv[1] == "--diff":
        old, new = Surface(sys.argv[2]).run(), Surface(sys.argv[3]).run()
        key = lambda line: line.split(" ")[0] + " " + line.split(" ")[1]
        om, nm = {}, {}
        for line in old:
            om.setdefault(key(line), []).append(line)
        for line in new:
            nm.setdefault(key(line), []).append(line)
        for k in sorted(set(om) | set(nm)):
            a, b = om.get(k, []), nm.get(k, [])
            if a == b:
                continue
            if a and b and len(a) == 1 and len(b) == 1:
                print(f"~ {a[0]}\n    -> {b[0]}")
            else:
                for line in a:
                    if line not in b:
                        print(f"- {line}")
                for line in b:
                    if line not in a:
                        print(f"+ {line}")
    else:
        for line in Surface(sys.argv[1]).run():
            print(line)


if __name__ == "__main__":
    main()
