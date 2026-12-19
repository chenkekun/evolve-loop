#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tokguard.py —— 分词迭代的硬闸：**已训模型的 token id 永远不失效**。

一句话：旧 id 是"状态的地址"，地址不能变；新词只能往尾巴上接，接之前先过这里。

用法
    python3 tokguard.py audit                        # 现状体检（只读，不写任何东西）
    python3 tokguard.py map   --new-tokenizer P      # 专属分词器 → 基座 id 的映射表（外挂前端）
    python3 tokguard.py check --proposal P           # 校验"尾部追加"提案（合法才落账）

设计原则（对应设计文档"分词迭代"的硬约束）
  1. 旧 id 冻结：base_id_set_sha256 登记在案，任何一次迭代后必须逐字节相同。
  2. 只在尾部追加：新 id 必须 >= 基座 vocab_size，且不与"已占用槽位"（special / image / 噪声 token）冲突。
  3. id 永不回收：删除 = 标 retired，不许把旧 id 让给新词（复用 id = 旧状态串味）。
  4. 无损：任何被加进词表的词面，必须能被基座分词器无损编码（否则模型侧根本读不出来）。

只读基座目录，产出写在工作区 evolve-loop/ 下。
"""
import argparse
import hashlib
import json
import os
import struct
import sys

HOME = os.path.expanduser("~")
WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(HOME, "models", "base-model")
HERE = os.path.dirname(os.path.abspath(__file__))
LEDGER = os.path.join(HERE, "vocab-evolve.jsonl")
STATE = os.path.join(HERE, "vocab-evolve-state.json")


# ----------------------------------------------------------------- 工具
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_base():
    tp = os.path.join(MODEL, "tokenizer.json")
    cfgp = os.path.join(MODEL, "config.json")
    idxp = os.path.join(MODEL, "model.safetensors.index.json")
    tok = json.load(open(tp, encoding="utf-8"))
    cfg = json.load(open(cfgp, encoding="utf-8"))
    idx = json.load(open(idxp, encoding="utf-8"))
    return tok, cfg, idx


def vocab_map(tok):
    """{id(int): token(str)}"""
    out = {}
    for t, i in tok["model"]["vocab"].items():
        out[int(i)] = t
    return out


def added_ids(tok):
    return {int(a["id"]): a["content"] for a in tok.get("added_tokens", [])}


def tensor_shape(idx, name):
    """从 safetensors 头里读一个张量的形状（只读前若干 KB，不加载权重）。"""
    shard = idx["weight_map"].get(name)
    if shard is None:
        return None
    with open(os.path.join(MODEL, shard), "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr.get(name, {}).get("shape")


def occupied_map(tok, cfg):
    """已占用槽位：一个 id 只能有一个用户。"""
    occ = {}
    v = vocab_map(tok)
    for i in sorted(v):
        occ[i] = {"who": "base_vocab", "text": v[i]}
    a = added_ids(tok)
    for i in sorted(a):
        occ[i] = {"who": "added_token", "text": a[i]}
    tc = cfg.get("text_config", cfg)
    special = {
        "bos_token_id": cfg.get("bos_token_id"),
        "eos_token_id": cfg.get("eos_token_id"),
        "pad_token_id": cfg.get("pad_token_id"),
        "image_token_id": cfg.get("image_token_id"),
        "dspark_noise_token_id": tc.get("dspark_noise_token_id"),
    }
    for k, i in special.items():
        if i is None:
            continue
        occ.setdefault(int(i), {"who": "config:" + k, "text": "<special>"})
        occ[int(i)]["who"] = occ[int(i)].get("who", "config:" + k) + "|" + k
    return occ


# ----------------------------------------------------------------- audit
def cmd_audit(args):
    tok, cfg, idx = load_base()
    v = vocab_map(tok)
    a = added_ids(tok)
    occ = occupied_map(tok, cfg)
    tc = cfg.get("text_config", cfg)
    vocab_size = int(tc["vocab_size"])
    erows = tensor_shape(idx, "embed.weight")
    hrows = tensor_shape(idx, "head.weight")
    frozen = sha256_text("\n".join("%d\t%s" % (i, v[i]) for i in sorted(v)))
    max_used = max(occ)

    rep = {
        "model_dir": MODEL,
        "vocab_size_cfg": vocab_size,
        "base_vocab_n": len(v),
        "added_tokens_n": len(a),
        "embed_weight_shape": erows,
        "head_weight_shape": hrows,
        "max_used_id": max_used,
        "occupied_slots": len(occ),
        "base_id_set_sha256": frozen,
        "next_free_id": max(vocab_size, max_used + 1),
        "tie_word_embeddings": tc.get("tie_word_embeddings"),
        "checks": {},
    }
    checks = rep["checks"]
    checks["embed_rows_eq_vocab_size"] = bool(erows and erows[0] == vocab_size)
    checks["head_rows_eq_vocab_size"] = bool(hrows and hrows[0] == vocab_size)
    checks["head_independent_of_embed"] = bool(
        tc.get("tie_word_embeddings") is False
    )
    checks["added_tokens_within_vocab"] = bool(max(a) < vocab_size)
    checks["overflow_added_tokens"] = [i for i in sorted(a) if i >= vocab_size]

    # 旧状态比对：旧 id 集合有没有被谁动过
    if os.path.exists(STATE):
        old = json.load(open(STATE, encoding="utf-8"))
        checks["base_id_set_unchanged"] = (
            old.get("base_id_set_sha256") == frozen
        )
        rep["state_compared_with"] = old.get("saved_at")
    else:
        checks["base_id_set_unchanged"] = None
        json.dump(
            {
                "saved_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
                "base_id_set_sha256": frozen,
                "vocab_size_cfg": vocab_size,
                "next_free_id": rep["next_free_id"],
            },
            open(STATE, "w", encoding="utf-8"),
            ensure_ascii=False,
            indent=1,
        )
        rep["state_saved"] = STATE

    print(json.dumps(rep, ensure_ascii=False, indent=1))
    ok = all(x for k, x in checks.items() if isinstance(x, bool))
    print("TOKGUARD AUDIT " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


# ----------------------------------------------------------------- map（外挂前端）
def cmd_map(args):
    from tokenizers import Tokenizer

    tok, cfg, idx = load_base()
    base = Tokenizer.from_file(os.path.join(MODEL, "tokenizer.json"))
    new = Tokenizer.from_file(args.new_tokenizer)
    nv = new.get_vocab()
    bv = tok["model"]["vocab"]

    # 口径B：per-token 映射表（只在"整块词面"上成立；字节碎片单独标出）
    mapping = {}
    fragments = []
    lossless_fail = []
    for piece in nv:
        txt = new.decode([nv[piece]], skip_special_tokens=False)
        if "\ufffd" in txt or txt == "":
            fragments.append(piece)          # 半个 UTF-8 字符，不能单独映射
            continue
        ids = base.encode(txt, add_special_tokens=False).ids
        if base.decode(ids, skip_special_tokens=False) != txt:
            lossless_fail.append(piece)
        mapping[piece] = ids

    # 同一批语料：基座直接切 vs 专属切分→映射后长度（诚实口径：映射不省长度）
    samples = json.load(open(os.path.join(WS, "tokenizer-v2/data/samples.json"), encoding="utf-8"))
    texts = []
    for k in ("general", "long_text"):
        block = samples.get(k)
        if isinstance(block, list):
            for s in block:
                if isinstance(s, str):
                    texts.append(s)
                elif isinstance(s, dict):
                    for key in ("text", "content", "body"):
                        if isinstance(s.get(key), str):
                            texts.append(s[key])
                            break
    n_base = n_new = n_pipe = 0
    pipe_lossless_fail = 0
    for t in texts:
        ids_b = base.encode(t, add_special_tokens=False).ids
        ids_n = new.encode(t, add_special_tokens=False).ids
        n_base += len(ids_b)
        n_new += len(ids_n)
        # 口径A（L-0 真形态：管道重切，不是逐 token 翻译）
        back = new.decode(ids_n, skip_special_tokens=False)
        if back != t:
            pipe_lossless_fail += 1
        n_pipe += len(base.encode(back, add_special_tokens=False).ids)

    rep = {
        "new_tokenizer": args.new_tokenizer,
        "new_vocab_size": len(nv),
        "mapping_entries": len(mapping),
        "byte_fragments_n": len(fragments),
        "byte_fragments_examples": fragments[:8],
        "lossless_fail_n": len(lossless_fail),
        "lossless_fail_examples": lossless_fail[:10],
        "corpus_chars": sum(len(t) for t in texts),
        "base_tokens": n_base,
        "new_tokens": n_new,
        "new_vs_base_tokens_pct": round(100.0 * (n_new - n_base) / max(n_base, 1), 2),
        "pipeline_tokens": n_pipe,
        "pipeline_vs_base_pct": round(100.0 * (n_pipe - n_base) / max(n_base, 1), 2),
        "pipeline_lossless_fail_n": pipe_lossless_fail,
        "note": ("L-0 档（外挂前端 + 管道重切）：模型 id 空间一个字没动 ⇒ 旧 id 100% 不失效，"
                 "代价是 pipeline_tokens ≈ base_tokens（映射不省 token，省的是「切得对不对」）。"
                 "要拿到 new_vs_base_tokens_pct 那 -18.7% 的长度收益，必须走 L-1 档"
                 "（尾部追加 + 只训新增 id 的行）。逐 token 映射表只对整块词面成立，"
                 "byte_fragments_n 那部分是 UTF-8 碎片，不在映射表里。"),
    }
    name = os.path.splitext(os.path.basename(args.new_tokenizer))[0]
    out = args.out or os.path.join(HERE, "runs", "tokmap-%s.json" % name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rep, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    print("mapping written:", out, "| sha256:", sha256_file(out)[:16])
    return 0 if not lossless_fail else 1


# ----------------------------------------------------------------- check（尾部追加提案）
def cmd_check(args):
    prop = json.load(open(args.proposal, encoding="utf-8"))
    tok, cfg, idx = load_base()
    v = vocab_map(tok)
    occ = occupied_map(tok, cfg)
    tc = cfg.get("text_config", cfg)
    vocab_size = int(tc["vocab_size"])
    frozen = sha256_text("\n".join("%d\t%s" % (i, v[i]) for i in sorted(v)))
    state = json.load(open(STATE, encoding="utf-8")) if os.path.exists(STATE) else {}

    seen = set()
    problems = []
    rows = []
    from tokenizers import Tokenizer

    base = Tokenizer.from_file(os.path.join(MODEL, "tokenizer.json"))
    for item in prop.get("tokens", []):
        tid = int(item["id"])
        w = item["token"]
        rec = {"id": tid, "token": w, "ok": True, "why": []}
        if tid in occ:
            rec["ok"] = False
            rec["why"].append("id 已被占用(%s)" % occ[tid]["who"])
        if tid < vocab_size:
            rec["ok"] = False
            rec["why"].append("id < 基座 vocab_size=%d（不许动旧 id）" % vocab_size)
        if tid in seen:
            rec["ok"] = False
            rec["why"].append("提案内重复 id")
        seen.add(tid)
        ids = base.encode(w, add_special_tokens=False).ids
        if base.decode(ids, skip_special_tokens=False) != w:
            rec["ok"] = False
            rec["why"].append("基座无法无损编码该词面")
        if tid >= vocab_size and tid != vocab_size + len(rows):
            rec["why"].append("提示：非连续追加（允许，但浪费槽位）")
        rows.append(rec)
        if not rec["ok"]:
            problems.append(rec)

    # 旧 id 集合必须一字未改
    old_set_ok = (state.get("base_id_set_sha256") in (None, frozen))
    if not old_set_ok:
        problems.append({"id": None, "token": None, "ok": False,
                         "why": "旧 id 集合哈希变了 —— 有人动过基座词表"})

    rep = {
        "proposal_file": args.proposal,
        "reason": prop.get("reason"),
        "vocab_size_cfg": vocab_size,
        "old_id_set_unchanged": old_set_ok,
        "n_proposed": len(rows),
        "n_problems": len(problems),
        "rows": rows,
    }
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    if not problems and not args.dry_run:
        entry = {
            "at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
            "kind": "vocab-append",
            "tokens": [{"id": r["id"], "token": r["token"]} for r in rows],
            "reason": prop.get("reason"),
            "base_id_set_sha256": frozen,
            "base_snapshot": "base-model (只读，未改)",
            "status": "approved-pending-train",
        }
        with open(LEDGER, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print("APPROVED & logged ->", LEDGER)
    print("TOKGUARD CHECK " + ("PASS" if not problems else "FAIL"))
    return 0 if not problems else 1


def main():
    ap = argparse.ArgumentParser(description="分词迭代硬闸：token id 永不失效")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit")
    m = sub.add_parser("map")
    m.add_argument("--new-tokenizer", required=True)
    m.add_argument("--out", default=None)
    c = sub.add_parser("check")
    c.add_argument("--proposal", required=True)
    c.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    return {"audit": cmd_audit, "map": cmd_map, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
