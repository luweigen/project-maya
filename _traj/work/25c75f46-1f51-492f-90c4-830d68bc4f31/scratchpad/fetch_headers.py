"""Fetch only the headers of a HF repo's .gguf / .safetensors files (HTTP Range), into OUT/<owner>__<repo>/<path>.hdr.
No HF cache is used. Usage: fetch_headers.py OUT REPO [REPO ...]"""
import json
import pathlib
import struct
import sys
import urllib.request

TOK_FILE = pathlib.Path.home() / ".cache" / "huggingface" / "token"
TOK = TOK_FILE.read_text().strip() if TOK_FILE.exists() else None


def get(url, start, end):
    req = urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % (start, end)})
    if TOK:
        req.add_header("Authorization", "Bearer " + TOK)
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def gguf_header_len(buf):
    """Bytes the GGUF header spans, or None if buf is too short."""
    try:
        p = 0

        def rd(fmt):
            nonlocal p
            n = struct.calcsize("<" + fmt)
            if p + n > len(buf):
                raise EOFError
            v = struct.unpack_from("<" + fmt, buf, p)
            p += n
            return v

        def rstr():
            nonlocal p
            (n,) = rd("Q")
            if p + n > len(buf):
                raise EOFError
            p += n

        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def rval(t):
            nonlocal p
            if t in sizes:
                p += sizes[t]
            elif t == 8:
                rstr()
            elif t == 9:
                at, n = rd("IQ")
                if at in sizes:
                    p += sizes[at] * n
                else:
                    for _ in range(n):
                        rval(at)
            else:
                raise ValueError("kv type %d" % t)
            if p > len(buf):
                raise EOFError

        if buf[:4] != b"GGUF":
            raise ValueError("not GGUF")
        p = 4
        _, nt, nkv = rd("IQQ")
        for _ in range(nkv):
            rstr()
            (t,) = rd("I")
            rval(t)
        for _ in range(nt):
            rstr()
            (nd,) = rd("I")
            rd("%dQ" % nd)
            rd("IQ")
        return p
    except EOFError:
        return None


def main():
    out = pathlib.Path(sys.argv[1])
    for repo in sys.argv[2:]:
        api = "https://huggingface.co/api/models/%s/tree/main?recursive=1" % repo
        req = urllib.request.Request(api)
        if TOK:
            req.add_header("Authorization", "Bearer " + TOK)
        files = [x for x in json.load(urllib.request.urlopen(req, timeout=60)) if x["type"] == "file"]
        d = out / repo.replace("/", "__")
        d.mkdir(parents=True, exist_ok=True)
        (d / "_tree.json").write_text(json.dumps(files, indent=1))
        for x in files:
            path = x["path"]
            if not path.endswith((".gguf", ".safetensors")) and not path.endswith(("config.json", "README.md")):
                continue
            dst = d / (path + ".hdr")
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() and dst.stat().st_size > 0:
                continue
            url = "https://huggingface.co/%s/resolve/main/%s" % (repo, path)
            try:
                if path.endswith((".json", ".md")):
                    data = get(url, 0, 2_000_000)
                elif path.endswith(".safetensors"):
                    (n,) = struct.unpack("<Q", get(url, 0, 7))
                    data = get(url, 0, 8 + n - 1)
                else:
                    size, data = 1 << 20, b""
                    while True:
                        data = get(url, 0, size - 1)
                        h = gguf_header_len(data)
                        if h is not None:
                            data = data[:h]
                            break
                        if len(data) < size or size >= (64 << 20):
                            raise RuntimeError("header not found in %d bytes" % len(data))
                        size *= 4
                dst.write_bytes(data)
                print("ok  %s/%s %d B" % (repo, path, len(data)), flush=True)
            except Exception as e:  # noqa: BLE001
                print("ERR %s/%s %s" % (repo, path, e), flush=True)


if __name__ == "__main__":
    main()
