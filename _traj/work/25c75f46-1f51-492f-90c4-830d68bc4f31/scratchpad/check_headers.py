"""Check fetched header files (fetch_headers.py) against Maya's DeepSeek-V4.1 rules:
tools/ds4/pack_gguf.py (TYPES, LAYER, GLOBAL, the architecture) and src/ds4/ds4_packinfo.cpp (expert / dense /
embedding types; EXL3 k2 + mul1).  Usage: check_headers.py REPO_ROOT META_DIR > report.json"""
import collections
import json
import pathlib
import re
import struct
import sys

root = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(root / "tools" / "ds4"))
import pack_gguf as pg  # noqa: E402

meta = pathlib.Path(sys.argv[2])

N = {k: v[0] for k, v in pg.TYPES.items()}
# ds4_gguf.cu expert_type_ok: MXFP4 or iq::supported (block_bytes > 0, not Q6_K / Q8_0)
EXPERT_OK = {"MXFP4", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ4_NL", "IQ3_S",
             "IQ2_S", "IQ4_XS", "IQ1_M"}
# ds4_main.cpp kt.dense: not MXFP4, iq::mv_supported (Q8_0, Q6_K + the expert types); vectors in float
DENSE_OK = (EXPERT_OK - {"MXFP4"}) | {"Q8_0", "Q6_K", "BF16", "F16", "F32"}
EMBED_OK = {"BF16", "Q8_0", "Q4_K", "Q5_K", "Q6_K"}          # ds4_packinfo.cpp
ENGRAM_TABLE_OK = {"MXFP8", "Q6_K", "Q5_K", "IQ4_NL"}   # ds4_model.cu Engram reader (+ F8_E4M3 safetensors)
STD_KV = ("general.", "deepseek41.", "tokenizer.", "split.", "quantize.", "GGUF.")


class Hdr(pg.Gguf):
    def _type43(self, align):   # (header-only file: span check done below with the real size)
        pass


def gguf_variants(rd: pathlib.Path):
    tree = {x["path"]: x.get("size", 0) for x in json.loads((rd / "_tree.json").read_text())}
    groups = collections.defaultdict(list)
    for p in sorted(rd.rglob("*.gguf.hdr")):
        rel = p.relative_to(rd).as_posix()[:-4]
        base = re.sub(r"-\d{5}-of-\d{5}\.gguf$", "", rel)
        base = re.sub(r"\.gguf$", "", base)
        groups[base].append((rel, p, tree.get(rel, 0)))
    return groups


def check_gguf(files, side=()):
    r = {"files": len(files), "size_gb": round(sum(s for _, _, s in files) / 1e9, 1), "problems": [], "notes": []}
    gs = []
    for rel, p, size in files:
        try:
            g = Hdr(p)
            g.real_size = size
            gs.append((rel, g))
        except BaseException as e:  # noqa: BLE001
            r["problems"].append("%s: header unreadable (%s)" % (rel, e))
    if not gs:
        return r
    kv = next((g.kv for _, g in gs if "general.architecture" in g.kv), {})
    arch = kv.get("general.architecture")
    r["arch"] = arch
    r["name"] = kv.get("general.name")
    if arch == "deepseek41-engram" or all(g.kv.get("general.architecture") == "deepseek41-engram" for _, g in gs):
        r["notes"].append("Engram-table set only (deepseek41-engram)")
        return r
    if arch != "deepseek41":
        r["problems"].append("architecture %r, pack_gguf takes deepseek41 only" % arch)
    split = int(kv.get("split.count", 1))
    extra = [(rel, g) for rel, g in side if int(g.kv.get("split.count", 0)) == split and split > 1]
    if extra:
        r["notes"].append("shard(s) from side file(s): " + ", ".join(rel for rel, _ in extra))
        gs = gs + extra
    if split != len(gs):
        r["problems"].append("%d of %d shards present in the repo folder" % (len(gs), split))
    odd = sorted({k for _, g in gs for k in g.kv if not k.startswith(STD_KV)})
    if odd:
        r["notes"].append("non-standard metadata keys: " + ", ".join(odd[:15]))
    for k in ("general.base_model.0.repo_url", "general.base_model.0.name", "quantize.imatrix.dataset"):
        if k in kv:
            r.setdefault("lineage", {})[k] = kv[k]
    pg.ple_to_engram(kv)
    for _, g in gs:
        g.tensors = [t for t in g.tensors if t[0] not in pg.HASH_TENSORS]
    exp, dense, emb, eng = collections.Counter(), collections.Counter(), None, collections.Counter()
    unknown, badtype = [], collections.Counter()
    have_engram = False
    for rel, g in gs:
        offs = sorted(t[3] for t in g.tensors)
        for name, typ, dims, off in g.tensors:
            if typ not in pg.TYPES:
                badtype["type %d" % typ] += 1
                continue
            tn = N[typ]
            if typ == 43:   # F8_E4M3 vs unsloth MXFP8 (pack_gguf._type43)
                nel = 1
                for d in dims:
                    nel *= d
                later = [o for o in offs if o > off]
                span = (later[0] if later else g.real_size - g.data_start) - off
                if nel <= span < nel + 64 and span < nel // 32 * 33:
                    badtype["F8_E4M3 (type 43, upstream)"] += 1
                    continue
            m = re.match(r"blk\.(\d+)\.(.+)$", name)
            short = m.group(2) if m else name
            if not ((m and short in pg.LAYER) or name in pg.GLOBAL or name == "per_layer_token_embd.weight"):
                unknown.append(name)
                continue
            if short.endswith("_exps.weight"):
                exp[(short.split("_")[1], tn)] += 1
            elif short.startswith("engram_embd") or name == "per_layer_token_embd.weight":
                eng[tn] += 1
                have_engram = True
            elif name == "token_embd.weight":
                emb = tn
            elif len(dims) >= 2:
                dense[tn] += 1
    if badtype:
        r["problems"].append("tensor types pack_gguf does not read: %s" % dict(badtype))
    if unknown:
        kinds = collections.Counter(re.sub(r"\d+", "N", u) for u in unknown)
        r["problems"].append("tensors pack_gguf does not map (%d): %s" % (len(unknown), ", ".join(
            "%s x%d" % kv_ for kv_ in kinds.most_common(8))))
    r["experts"] = {"%s %s" % k: v for k, v in sorted(exp.items())}
    bad_exp = sorted({t for (_, t) in exp if t not in EXPERT_OK})
    if bad_exp:
        r["problems"].append("routed experts in %s (ds4 kernels take MXFP4 / IQ* / Q2_K-Q5_K)" % bad_exp)
    r["dense"] = dict(dense)
    bad_d = sorted(t for t in dense if t not in DENSE_OK)
    if bad_d:
        r["problems"].append("dense matrices in %s (not a dense GEMV type)" % bad_d)
    r["embedding"] = emb
    if emb and emb not in EMBED_OK:
        r["problems"].append("token embedding in %s (BF16, Q8_0, Q4_K, Q5_K or Q6_K)" % emb)
    r["engram_tables"] = dict(eng) if have_engram else None
    if not have_engram:
        r["notes"].append("no Engram tables: takes Maya's / unsloth's set (--engram)")
    elif any(t not in ENGRAM_TABLE_OK for t in eng):
        own = []
        for rel, g in gs:
            names = [t[0] for t in g.tensors]
            if names and any("engram_embd" in n or n == "per_layer_token_embd.weight" for n in names):
                own.append((rel, all("engram" in n or n == "per_layer_token_embd.weight" for n in names)))
        sep = own and all(o for _, o in own)
        r["problems"].append("Engram tables in %s (engine reads Q6_K/Q5_K/IQ4_NL/MXFP8/FP8)%s" % (sorted(eng),
            "; tables in their own shard(s) %s -> pack_gguf --without them + Maya's Q6_K set" % [x for x, _ in own]
            if sep else "; tables share shards with other weights"))
    r["verdict"] = "OK" if not r["problems"] else "NO"
    return r


def check_exl3(rd: pathlib.Path):
    sts = sorted(rd.rglob("*.safetensors.hdr"))
    if not sts:
        return None
    r = {"files": len(sts), "problems": [], "notes": []}
    allt = {}
    for p in sts:
        b = p.read_bytes()
        (n,) = struct.unpack("<Q", b[:8])
        h = json.loads(b[8:8 + n])
        h.pop("__metadata__", None)
        allt.update(h)
    cfg = rd / "config.json.hdr"
    if cfg.exists():
        c = json.loads(cfg.read_text(encoding="utf-8", errors="replace"))
        r["model_type"] = c.get("model_type")
        q = c.get("quantization_config") or {}
        r["quant"] = {k: q.get(k) for k in ("quant_method", "bits", "head_bits", "calibration") if k in q}
    trel = {k: v for k, v in allt.items() if k.endswith(".trellis")}
    k2s, nomul, badk = collections.Counter(), 0, collections.Counter()
    for k, v in trel.items():
        sh = v["shape"]
        if len(sh) != 3 or sh[2] % 8:
            badk["shape %s" % sh] += 1
            continue
        k2 = sh[2] // 8
        role = "expert" if ".experts." in k else "dense"
        k2s["%s %s" % (role, pg_k(k2))] += 1
        if k[:-len(".trellis")] + ".mul1" not in allt:
            nomul += 1
        if not ((2 <= k2 <= 16 and k2 % 2 == 0) or k2 in (3, 5, 7)):
            badk[pg_k(k2)] += 1
    r["exl3_bits"] = dict(k2s)
    if not trel:
        r["problems"].append("no EXL3 trellis tensors")
    if nomul:
        r["problems"].append("%d matrices without mul1 (ds4 needs the mul1 codebook)" % nomul)
    if badk:
        r["problems"].append("bitrates the kernels do not take: %s" % dict(badk))
    plain = collections.Counter(v["dtype"] for k, v in allt.items()
                                if not k.endswith((".trellis", ".suh", ".svh", ".mul1")))
    r["other_dtypes"] = dict(plain)
    eng = [k for k in allt if "engram" in k]
    r["notes"].append("Engram tensors in repo: %d (else DeepSeek's shards 47/48 needed)" % len(eng))
    r["verdict"] = "OK" if not r["problems"] else "NO"
    return r


def pg_k(k2):
    return "%d" % (k2 // 2) if k2 % 2 == 0 else "%.1f" % (k2 / 2)


out = {}
for rd in sorted(x for x in meta.iterdir() if x.is_dir()):
    repo = rd.name.replace("__", "/", 1)
    ent = {}
    groups = gguf_variants(rd)
    side, main = [], {}
    for base, files in groups.items():
        hs = []
        for rel, p, size in files:
            try:
                g = Hdr(p); g.real_size = size; hs.append((rel, g))
            except BaseException:  # noqa: BLE001
                pass
        archs = {g.kv.get("general.architecture") for _, g in hs}
        is_imx = any(t[0].endswith(".in_sum2") for _, g in hs for t in g.tensors)
        if archs & {"clip"} or is_imx or not hs:
            ent.setdefault("_side", []).append(base + " (%s)" % (archs - {None} or {"no arch"}).pop())
        elif archs <= {None, "deepseek41-engram"} or (len(hs) == 1 and "engram" in base.lower()):
            side += hs
            ent.setdefault("_side", []).append(base + " (Engram tables)")
        else:
            main[base] = files
    for base, files in main.items():
        ent[base] = check_gguf(files, side)
    ex = check_exl3(rd)
    if ex:
        ent["EXL3"] = ex
    out[repo] = ent
json.dump(out, sys.stdout, indent=1, ensure_ascii=False)
