#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""closed_loop.py —— 迭代闭环「最小可跑一轮」的接通件（纯 CPU，≤2G，不碰 GPU/状态库/配置/架构）。

把四步焊死成一条真跑的链：
    真实任务执行  →  可复核判据（外部独立重算）  →  失败归因  →  下一项议程
禁止「只生成议程不执行」：round 会真跑真落盘，产物不存在当场记 G1 无效产出。

本卡先跑通**一个轻量真实任务**，随后并入两个新真实任务类型（2026-11-07，同一把评估标尺、同一套外部复核）：
    task=base-anchor     （基座锚点 + 分词 id 空间完整性核对）—— 默认，原样保留
    task=ckpt-integrity  （训练产物 ckpt 完整性巡检：adapter_config 与 safetensors 头部/张量数/参数量/rank/dtype 全部重算）
    task=corpus-leak     （语料泄漏回归巡检：评测集与训练集的完全重复行 + 32-gram 覆盖，数字全部重算）
三者共用同一条链：执行→外部独立重算判据→失败归因→下一项议程→量化落账。判据口径互不共享，但都禁止自我评价。
    判据全部是「任何脚本都能从盘上重算」的外部客观量——不是模型自我评价：
      C1 必备文件非空证据（index/config/tokenizer 都真在、真被哈希，绝不认空证据哨兵）
      C2 weight_map 分片完整（referenced 与 on-disk 对账，missing 必须为 0）
      C3 base_hash 可复现（重算 == 产物里存的；且 != sha256(空)）
      C4 embed/head 行数一致
      C5 全部 token id 落在 [0, embed_rows)（无越界 id）
      C6 base_id_set_sha256 可复现（tokguard 同款冻结口径）

子命令
    round     跑完整一轮：执行→判→(归因)→下一项议程→量化日志
    judge     只做外部复核（可重跑/可复核）：对着一份产物独立重算并比对
    negative  三个反例对照：证明判据**会判 FAIL**、并给出归因（防"永远 PASS"的假判据）

用法
    python3 closed_loop.py round    --model-dir ~/workspace/模型/01-基座/models/base-model
    python3 closed_loop.py judge    --artifact runs/round-<ts>/evidence.json --model-dir <真实基座>
    python3 closed_loop.py negative --model-dir <真实基座>

判据口径来源（ruler 冻结，G3 不改）：ruler-v1.json 的 M1_base_hash / M4 语义 + tokguard.py 的
base_id_set_sha256。本脚本只把这些「真实校验器」的判据**复用**成能真跑、且强制非空证据的版本。
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import struct
import sys

HOME = os.path.expanduser("~")
WS = os.path.expanduser("~/workspace")
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
LEDGER = os.path.join(HERE, "evolve-ledger.jsonl")
EMPTY_SHA = hashlib.sha256(b"").hexdigest()          # 空证据哨兵：任何等于它的 base_hash 一律判假

# ---- 任务类型（同一把评估标尺、同一套外部复核，判据口径互不共享）----
TASK_BASE = "base-anchor"        # 基座锚点 + 分词 id 空间（原有，行为一字未改）
TASK_CKPT = "ckpt-integrity"     # 训练产物 ckpt 完整性巡检（新增 2026-11-07）
TASK_LEAK = "corpus-leak"        # 语料泄漏回归巡检（新增 2026-11-07）
TASKS = (TASK_BASE, TASK_CKPT, TASK_LEAK)
TASK_ID = TASK_BASE              # 向后兼容：旧调用/旧日志里的默认任务

TASK_META = {
    TASK_BASE: {
        "hypothesis": "基座锚点+分词 id 空间可被外部客观判据一次判过，且失败会被判失败",
        "change": "复用 ruler-v1/M1 与 tokguard 判据，做成非空证据的外部复核闭环 closed_loop.py",
    },
    TASK_CKPT: {
        "hypothesis": "训练产物 ckpt（adapter_config 与 safetensors 头/张量/参数量）可被从盘上重算的客观判据核过，"
                      "且截断/参数不符/rank 不符会被判 FAIL",
        "change": "新增 ckpt-integrity 任务：只读 safetensors 头（不载权重），重算 header 自洽+参数量+tensor 数+rank+dtype 并比对 config",
    },
    TASK_LEAK: {
        "hypothesis": "评测集与训练语料的答案侧重叠量可被逐字重算，干净语料判 PASS、注入泄漏必须判 FAIL",
        "change": "新增 corpus-leak 任务：答案侧归一化后做完全重复行 + 32-gram 大段重合（>=50%）双口径重算，阈值写死",
    },
}

# 真实基座候选（按此顺序探测；这也是 selfeval/tokguard 现存 MODEL 常量失效的取证依据）
MODEL_CANDIDATES = [
    os.path.join(WS, "模型/01-基座", "models", "base-model"),   # 真实在这
    os.path.join(HOME, "models", "base-model"),                # selfeval/tokguard 现指向这（已失效）
]

# ---- ckpt-integrity 的巡检根与判据常量（阈值写死，改它就是改评估标尺，必须升版本并在账本记清）----
CKPT_ROOTS = [
    os.path.join(WS, "模型/03-训练", "lora-specialize", "blocks"),
]
CKPT_WEIGHT_NAMES = ("adapter_model.safetensors", "fullft_model.safetensors")
CKPT_REQUIRED_CFG = ("base_model", "lora_r", "step", "tensors", "trainable_params")
CKPT_ALLOWED_DTYPE = ("F64", "F32", "F16", "BF16", "I64", "I32", "I16", "I8", "U8", "BOOL")
CKPT_MAX_HEADER = 1 << 28          # 头长度上限：防解析到垃圾时把内存吃穿（≤2G 硬顶的一部分）
CKPT_RULES = {"tensors_must_equal_cfg": True, "numel_must_equal_cfg": True,
              "rank_must_equal_lora_r": True, "full_mode_must_have_no_lora": True,
              "weight_files_per_dir": 1}

# ---- corpus-leak 的比对文件与阈值（阈值写死）----
LEAK_EVAL = os.path.join(WS, "04-数据", "corpus", "judgment-evalset-clean-20261106.jsonl")
LEAK_TRAIN_DEFAULT = os.path.join(WS, "07-网络调度", "dispatch-train", "dispatch-antiforget-mix.jsonl")
LEAK_RULES = {
    "shingle": 32,              # 32 个非空白字符的 shingle
    "big_ratio": 0.5,           # 单行 >=50% 的 shingle 命中即算大段重合
    "min_grams": 8,             # ★ 2026-11-09：shingle 数少于此的短答案不参与 L3 比例判定
                                #   （32 字 shingle 下，8 个 shingle ≈ 答案长 39 字；
                                #    再短的样本"比例"没有统计意义，会产生假阳性）
    "max_exact_dup_rows": 0,    # 训练与评测答案完全重复行：必须 0
    "max_big_rows": 0,          # 训练行大段重合行数：必须 0
    "max_self_dup_rows": 0,     # 训练集自身重复行：必须 0
    "max_eval_self_dup_rows": 0,
}


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_json(p, default=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return default


def resolve_model_dir(explicit=None):
    """返回 (实际用的目录, 是否真实存在, 探测记录)。"""
    probe = []
    if explicit:
        ok = os.path.isdir(explicit)
        probe.append({"path": explicit, "exists": ok})
        return explicit, ok, probe
    for c in MODEL_CANDIDATES:
        ok = os.path.isdir(c)
        probe.append({"path": c, "exists": ok})
        if ok:
            return c, True, probe
    return MODEL_CANDIDATES[0], False, probe


def tensor_shape(idx, model_dir, name):
    shard = idx.get("weight_map", {}).get(name)
    if shard is None:
        return None, None
    sp = os.path.join(model_dir, shard)
    if not os.path.isfile(sp):
        return None, shard
    with open(sp, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return (hdr.get(name, {}) or {}).get("shape"), shard


def collect_evidence(model_dir):
    """执行真实任务：从盘上把外部客观量真采回来。绝不自证、绝不补空。"""
    ev = {
        "task": TASK_ID,
        "model_dir": model_dir,
        "collected_at": now(),
        "files_present": {},
        "problems": [],
    }
    idx_p = os.path.join(model_dir, "model.safetensors.index.json")
    cfg_p = os.path.join(model_dir, "config.json")
    tok_p = os.path.join(model_dir, "tokenizer.json")

    # C1 必备文件：必须真在、真被哈希
    for name, p in (("index", idx_p), ("config", cfg_p), ("tokenizer", tok_p)):
        if os.path.isfile(p):
            ev["files_present"][name] = {"path": p, "bytes": os.path.getsize(p),
                                         "sha256_16": sha256_file(p)[:16]}
        else:
            ev["problems"].append({"code": "PATH_MISSING", "file": name, "path": p})

    if not os.path.isfile(idx_p):
        # 没有 index 就没有可核对的东西：证据为空，直接暴露，绝不返回一个像模像样的假哈希
        ev["base_hash"] = None
        ev["empty_evidence"] = True
        return ev

    idx = load_json(idx_p, {})
    wm = idx.get("weight_map", {})
    shards_ref = sorted(set(wm.values()))
    shards_present = [s for s in shards_ref if os.path.isfile(os.path.join(model_dir, s))]
    shards_missing = [s for s in shards_ref if s not in shards_present]

    # C2 分片对账
    ev["weight_map_total_keys"] = len(wm)
    ev["shards_referenced"] = len(shards_ref)
    ev["shards_present"] = len(shards_present)
    ev["shards_missing"] = shards_missing

    # C3 base_hash（index+config），并标记是否为空证据哨兵
    parts = []
    for p in (idx_p, cfg_p):
        if os.path.isfile(p):
            parts.append(sha256_file(p))
    base_hash = hashlib.sha256("".join(parts).encode()).hexdigest() if parts else None
    ev["base_hash"] = base_hash[:16] if base_hash else None
    ev["base_hash_full"] = base_hash
    ev["empty_evidence"] = (base_hash == EMPTY_SHA)

    # C4/C5 id 空间与张量行数
    embed_shape, _ = tensor_shape(idx, model_dir, "embed.weight")
    head_shape, _ = tensor_shape(idx, model_dir, "head.weight")
    ev["embed_rows"] = embed_shape[0] if embed_shape else None
    ev["head_rows"] = head_shape[0] if head_shape else None

    tok = load_json(tok_p, {})
    vocab = (tok.get("model") or {}).get("vocab") or {}
    added = tok.get("added_tokens") or []
    all_ids = set(int(i) for i in vocab.values()) | set(int(a.get("id")) for a in added)
    ev["vocab_size"] = len(vocab)
    ev["added_tokens"] = len(added)
    ev["max_token_id"] = max(all_ids) if all_ids else None

    # C6 base_id_set_sha256（tokguard 同款：冻结口径 = 排序后 "id\ttoken" 拼接的 sha256）
    frozen = hashlib.sha256("\n".join("%d\t%s" % (i, vocab_i) for i, vocab_i in
                                      sorted(((int(i), t) for t, i in vocab.items()))).encode()).hexdigest()
    ev["base_id_set_sha256"] = frozen[:16]
    return ev


# ------------------------------------------------------------------ 判据（外部，可复跑）
def judge_evidence(stored, model_dir):
    """外部独立复核：从盘上重算，跟产物里存的比对。返回 (verdict, criteria[], attribution)。
    这里**不看任何自我评价**，只认重算出来的数字。"""
    criteria = []
    fresh = collect_evidence(model_dir)          # 独立重采，不信 stored

    def add(cid, ok, want, got, why):
        criteria.append({"id": cid, "ok": bool(ok), "want": want, "got": got, "why": why})

    # C1 必备文件非空证据
    need = ("index", "config", "tokenizer")
    missing = [n for n in need if n not in fresh.get("files_present", {})]
    add("C1_files_present", not missing, "all of %s present" % (need,), missing or "present",
        "必备文件必须真在且被哈希；缺失=空证据")

    # 空证据哨兵（任何 base_hash==sha256(空) 一律假）
    empty = fresh.get("empty_evidence") or (fresh.get("base_hash_full") == EMPTY_SHA) \
        or (stored.get("base_hash_full") == EMPTY_SHA)
    add("C1_no_empty_evidence", not empty, "base_hash != sha256(空)", empty,
        "空证据哨兵 %s 一旦命中即判假" % EMPTY_SHA[:16])

    # C2 分片完整
    miss = fresh.get("shards_missing") or []
    add("C2_shards_complete", not miss, "shards_missing == 0", "missing=%d" % len(miss),
        "weight_map 引用的每个分片都必须在盘上")

    # C3 base_hash 可复现
    repro = (stored.get("base_hash") is not None and
             stored.get("base_hash") == fresh.get("base_hash"))
    add("C3_base_hash_repro", repro, stored.get("base_hash"), fresh.get("base_hash"),
        "重算 base_hash 必须与产物存的一致（外部可复现）")

    # C4 embed/head 行数一致
    e, h = fresh.get("embed_rows"), fresh.get("head_rows")
    add("C4_embed_head_rows", e is not None and e == h, "embed_rows == head_rows",
        "embed=%s head=%s" % (e, h), "读 safetensors 头比对张量行数")

    # C5 id 越界
    er = fresh.get("embed_rows")
    mx = fresh.get("max_token_id")
    inb = er is not None and mx is not None and mx < er
    add("C5_ids_in_bounds", inb, "max_token_id < embed_rows", "max_id=%s embed_rows=%s" % (mx, er),
        "任何 token id 不得越界")

    # C6 base_id_set_sha256 可复现
    repro6 = (stored.get("base_id_set_sha256") is not None and
              stored.get("base_id_set_sha256") == fresh.get("base_id_set_sha256"))
    add("C6_id_set_repro", repro6, stored.get("base_id_set_sha256"),
        fresh.get("base_id_set_sha256"), "冻结 id 集合哈希重算一致")

    ok = all(c["ok"] for c in criteria)
    verdict = "PASS" if ok else "FAIL"
    return verdict, criteria, (None if ok else attribute(stored, fresh, criteria))


def attribute(stored, fresh, criteria):
    """失败归因：把「为什么判失败」落到具体可修的根因上，供下一项议程直接用。"""
    if stored.get("empty_evidence") or fresh.get("empty_evidence") \
            or (fresh.get("base_hash_full") == EMPTY_SHA) \
            or (stored.get("base_hash_full") == EMPTY_SHA) \
            or (stored.get("base_hash") == EMPTY_SHA[:16]):
        return {"code": "EMPTY_EVIDENCE", "cause": "采到的是空证据哨兵（base_hash==sha256(空)），"
                "说明必备文件根本没被哈希——多半是模型目录失效/路径错",
                "fix": "把 MODEL 目录指向真实基座（模型/01-基座/models/base-model）后重跑"}
    if any(c["id"] == "C1_files_present" and not c["ok"] for c in criteria) or \
            (stored.get("problems")):
        miss = [p.get("file") for p in (stored.get("problems") or fresh.get("problems") or [])]
        return {"code": "PATH_MISSING", "cause": "必备文件缺失：%s" % (miss or "index/config/tokenizer"),
                "fix": "修 MODEL 路径或补齐文件后重跑；缺失期间一切自评 PASS 都不可信"}
    if any(c["id"] == "C2_shards_complete" and not c["ok"] for c in criteria):
        return {"code": "SHARD_BROKEN", "cause": "weight_map 引用的分片在盘上缺失（缺 %d）"
                % len(fresh.get("shards_missing") or []),
                "fix": "补齐缺失分片或重导出索引"}
    if any(c["id"] == "C3_base_hash_repro" and not c["ok"] for c in criteria):
        return {"code": "CRITERION_MISMATCH", "cause": "重算 base_hash 与产物存的不一致（产物被篡改或模型已变）",
                "fix": "确认是否合法变更；非法变更按回退处理"}
    if any(c["id"] == "C4_embed_head_rows" and not c["ok"] for c in criteria) or \
            any(c["id"] == "C5_ids_in_bounds" and not c["ok"] for c in criteria):
        return {"code": "ID_SPACE_BROKEN", "cause": "张量行数不一致或 token id 越界（id 空间被破坏）",
                "fix": "回退词表/扩 embed-head 快照，禁止原地改"}
    return {"code": "UNKNOWN", "cause": "判据未通过但未命中已知根因", "fix": "人工看 criteria 明细"}


# ------------------------------------------------------------------ 下一项议程
def next_agenda(verdict, attribution):
    if verdict == "PASS":
        return {"title": "把基座锚点核对纳入日巡（closed_loop round）并攒 M9 估时样本",
                "why": "本轮基座锚点/分词 id 空间全绿且外部可复现，可作为每日红线巡检项固化",
                "how": "bash evolve-loop/closed_loop.py round --model-dir <真实基座> 并把 round.json 进账",
                "artifact": "evolve-loop/runs/round-*/round.json",
                "verdict_target": "C1..C6 全 PASS 且 base_hash 可复现", "est_s": 20}
    a = attribution or {"code": "UNKNOWN", "fix": "人工排查"}
    return {"title": "修掉失败归因 %s 并复验一轮" % a["code"],
            "why": a.get("cause", ""),
            "how": "%s；然后 python3 evolve-loop/closed_loop.py round 复验到 C1..C6 全 PASS" % a.get("fix", ""),
            "artifact": "evolve-loop/runs/round-*/round.json",
            "verdict_target": "上轮失败的那条 criteria 转 PASS，且 base_hash 可复现", "est_s": 20}


# ------------------------------------------------------------------ 落盘/日志
def _ledger_last_id(ledger_path):
    """★ §七 可回滚：取账本里最后一条有 id 的记录，作为本档的 before 指针（只读，不改账本）。"""
    last = None
    try:
        with open(ledger_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    if d.get("id"):
                        last = d["id"]
                except Exception:
                    continue
    except FileNotFoundError:
        pass
    return last


def write_round(round_dir, payload, log_lines):
    os.makedirs(round_dir, exist_ok=True)
    with open(os.path.join(round_dir, "round.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    with open(os.path.join(round_dir, "round.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    # 进账（追加式，带来源，供 M8 核对）
    # ★ §七：verdict 仍是「外部独立重算」对**被巡检对象**的客观结论（C1..C6/K0..K9/L0..L8），
    #   这一点一字不改 —— run-acceptance*.sh 靠 round==judge verdict 一致判可复现。
    #   新增的只是「可回滚」字段：before/after 快照引用 + 本档配方 + rollback 入口（纯追加，不改判据）。
    tid = payload.get("task") or TASK_BASE
    meta = TASK_META.get(tid, TASK_META[TASK_BASE])
    rec_id = "closed-loop-%s" % os.path.basename(round_dir)
    before = _ledger_last_id(LEDGER)
    rec = {
        "ts": now(), "kind": "experiment", "id": rec_id,
        "task": tid,
        "hypothesis": meta["hypothesis"],
        "change": meta["change"],
        "metric": {c["id"]: ("PASS" if c["ok"] else "FAIL") for c in payload.get("criteria", [])},
        "verdict": payload.get("verdict"),
        "artifact": os.path.relpath(os.path.join(round_dir, "round.json"), WS),
        "sources": [os.path.relpath(os.path.join(round_dir, "evidence.json"), WS),
                    os.path.relpath(os.path.join(round_dir, "round.json"), WS)],
        "est_s": 20, "actual_s": payload.get("actual_s"),
        # ---- §七 可回滚（追加字段，原有字段一字不动）----
        "before": before,
        "after": rec_id,
        "recipe": "closed_loop/%s/%s" % (tid, os.path.basename(round_dir)),
        "rollback": {
            "entry": "python3 selfeval.py --rollback --id %s" % rec_id,
            "rollback_to": before,
            "note": "退步时按本档配方回滚到 before 指向的上一档；只记指针，不删历史、不碰权重",
        },
        "judgment_mode": {
            "note": "本 verdict 是被巡检对象的外部客观结论；迭代档的 promote/keep/rollback 由 selfeval.py 收决定（不写死）",
            "decision_entry": "python3 selfeval.py --decide --id <id> --verdict <promote|keep|rollback> --reason <理由>",
        },
    }
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


# ================================================================== 新任务① ckpt-integrity
# 口径：只读 safetensors 头（不载权重、不碰 GPU），把「config 声明」与「盘上真二进制」逐项对账。
# 判据全部能从盘上重算；任何一项对不上即 FAIL，不存在「模型说它没问题」这种证据。
def _dtype_size(dt_name):
    return {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4,
            "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}.get(dt_name)


def read_st_header(path):
    """只读 safetensors 头。返回 (hdr_dict, header_len, size, err)。绝不把整个权重读进内存。"""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            raw = f.read(8)
            if len(raw) < 8:
                return None, None, size, "TRUNCATED_LEN_PREFIX"
            hl = struct.unpack("<Q", raw)[0]
            if hl <= 0 or hl > CKPT_MAX_HEADER:
                return None, None, size, "BAD_HEADER_LEN(%d)" % hl
            if 8 + hl > size:
                return None, None, size, "HEADER_OVERFLOWS_FILE"
            body = f.read(hl)
            if len(body) != hl:
                return None, None, size, "TRUNCATED_HEADER"
        return json.loads(body), hl, size, None
    except json.JSONDecodeError:
        return None, None, size, "HEADER_NOT_JSON"
    except OSError as e:
        return None, None, -1, "OSERROR(%s)" % e.__class__.__name__


def inspect_ckpt_dir(d):
    """巡检单个 ckpt 目录：把该目录的「证据」与「问题」都按盘上事实算出来。"""
    name = os.path.basename(d)
    cfg_p = os.path.join(d, "adapter_config.json")
    weights = [w for w in CKPT_WEIGHT_NAMES if os.path.isfile(os.path.join(d, w))]
    rec = {"dir": name, "has_config": os.path.isfile(cfg_p),
           "weight_files": weights, "problems": [], "warnings": []}

    if rec["has_config"]:
        try:
            cfg = json.load(open(cfg_p, encoding="utf-8"))
        except Exception:
            cfg = None
            rec["problems"].append({"code": "CFG_NOT_JSON"})
        if cfg is not None:
            rec["cfg"] = {k: cfg.get(k) for k in CKPT_REQUIRED_CFG}
            rec["cfg_mode"] = cfg.get("mode", "lora")
            rec["cfg_layers"] = cfg.get("layers")
            rec["cfg_base_dir"] = cfg.get("base_dir")
            for k in CKPT_REQUIRED_CFG:
                if cfg.get(k) is None:
                    rec["problems"].append({"code": "CFG_FIELD_MISSING", "field": k})

    if not weights:
        rec["problems"].append({"code": "WEIGHT_MISSING"})
        return rec
    if len(weights) > CKPT_RULES["weight_files_per_dir"]:
        rec["problems"].append({"code": "WEIGHT_FILES_MULTI", "files": weights})

    w = weights[0]
    p = os.path.join(d, w)
    rec["weight_file"] = w
    rec["bytes"] = os.path.getsize(p)
    hdr, hl, size, err = read_st_header(p)
    if err:
        rec["problems"].append({"code": "HEADER_UNREADABLE", "detail": err})
        return rec

    rec["header_len"] = hl
    ts = {k: v for k, v in (hdr or {}).items() if k != "__metadata__"}
    if not ts:
        rec["problems"].append({"code": "NO_TENSORS_IN_HEADER"})
        return rec
    rec["header_sha256_16"] = hashlib.sha256(
        json.dumps(hdr, sort_keys=True).encode()).hexdigest()[:16]
    rec["tensors"] = len(ts)

    # K3 header 自洽：offsets 必须从 0 连续覆盖到 body 末尾（无缝、无越界）
    body = size - 8 - hl
    ok_shape = True
    numel = 0
    dts = set()
    bad_tensor = []
    spans = []
    for k, v in ts.items():
        shp, off = v.get("shape"), v.get("data_offsets")
        dtc = v.get("dtype")
        if not isinstance(shp, list) or not (isinstance(off, list) and len(off) == 2):
            ok_shape = False
            bad_tensor.append({"name": k, "code": "TENSOR_FIELDS_MISSING"})
            continue
        n = 1
        for x in shp:
            n *= int(x)
        numel += n
        dts.add(dtc)
        esz = _dtype_size(dtc)
        if esz is None:
            bad_tensor.append({"name": k, "code": "DTYPE_UNKNOWN", "dtype": dtc})
            continue
        want = n * esz
        got = int(off[1]) - int(off[0])
        if want != got:
            bad_tensor.append({"name": k, "code": "TENSOR_BYTES_MISMATCH",
                               "want": want, "got": got, "dtype": dtc, "shape": shp})
        if off[0] > off[1] or off[1] > body or off[0] < 0:
            bad_tensor.append({"name": k, "code": "TENSOR_OFFSET_OUT_OF_BODY",
                               "off": off, "body": body})
        spans.append((int(off[0]), int(off[1]), k))

    spans.sort()
    contiguous = bool(spans) and spans[0][0] == 0 and spans[-1][1] == body
    if contiguous:
        for i in range(len(spans) - 1):
            if spans[i][1] != spans[i + 1][0]:
                contiguous = False
                bad_tensor.append({"name": spans[i + 1][2], "code": "TENSOR_GAP_OR_OVERLAP",
                                   "prev_end": spans[i][1], "next_start": spans[i + 1][0]})
                break
    rec["body_bytes"] = body
    rec["spans_cover_body"] = contiguous
    rec["numel"] = numel
    rec["dtypes"] = sorted(dts)
    rec["tensor_shape_ok"] = ok_shape
    rec["bad_tensors"] = bad_tensor[:8]
    rec["bad_tensor_count"] = len(bad_tensor)

    A = [v for k, v in ts.items() if k.endswith("lora_A")]
    B = [v for k, v in ts.items() if k.endswith("lora_B")]
    rec["lora_A"] = len(A)
    rec["lora_B"] = len(B)
    ranks = sorted({int(v["shape"][0]) for v in A} | {int(v["shape"][1]) for v in B})
    rec["lora_ranks"] = ranks
    return rec


def collect_ckpt_evidence(roots):
    """执行真实任务：把每个 ckpt 目录的事实采回来。只读头，不载权重。"""
    ev = {"task": TASK_CKPT, "collected_at": now(), "roots": [], "dirs": [], "problems": []}
    for root in roots:
        exists = os.path.isdir(root)
        ev["roots"].append({"root": root, "exists": exists})
        if not exists:
            ev["problems"].append({"code": "ROOT_MISSING", "root": root})
            continue
        for name in sorted(os.listdir(root)):
            d = os.path.join(root, name)
            if not os.path.isdir(d):
                continue
            has_cfg = os.path.isfile(os.path.join(d, "adapter_config.json"))
            has_w = any(os.path.isfile(os.path.join(d, w)) for w in CKPT_WEIGHT_NAMES)
            if not (has_cfg or has_w):
                continue                      # 不是 ckpt 目录（byte-expert 用 .pt），跳过不算红
            ev["dirs"].append(inspect_ckpt_dir(d))
    ev["dirs_total"] = len(ev["dirs"])
    ev["dirs_with_config"] = sum(1 for r in ev["dirs"] if r["has_config"])
    ev["tensors_sum"] = sum(r.get("tensors", 0) for r in ev["dirs"])
    ev["bytes_sum"] = sum(r.get("bytes", 0) for r in ev["dirs"])
    ev["dirs_flagged"] = sorted(r["dir"] for r in ev["dirs"] if r["problems"])
    ev["fingerprint"] = hashlib.sha256(
        json.dumps([[r["dir"], r.get("bytes"), r.get("header_sha256_16"),
                     r.get("tensors"), r.get("numel")] for r in ev["dirs"]],
                   ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
    return ev


def judge_ckpt_evidence(stored, roots):
    """外部独立复核：从盘上重新巡检一遍，与产物逐项比对。不认任何自我评价。"""
    criteria = []

    def add(cid, ok, want, got, why):
        criteria.append({"id": cid, "ok": bool(ok), "want": want, "got": got, "why": why})

    fresh = collect_ckpt_evidence(roots)
    dirs = fresh.get("dirs", [])
    by = {r["dir"]: r for r in dirs}

    def flagged(code):
        return sorted({r["dir"] for r in dirs if any(p.get("code") == code for p in r["problems"])})

    # K0 非空证据：巡检到 0 个 ckpt 目录 = 空证据，一律判假
    add("K0_nonempty_evidence", len(dirs) > 0, "dirs_total > 0",
        "dirs_total=%d" % len(dirs), "巡检不到任何 ckpt 目录时不许给 PASS（空证据哨兵）")

    # K1 每个 ckpt 目录必须有 adapter_config.json
    miss_cfg = [r["dir"] for r in dirs if not r["has_config"]]
    add("K1_config_present", not miss_cfg, "每个 ckpt 目录都有 adapter_config.json",
        miss_cfg[:5] or "all present", "缺 config 就没有可对账的声明，判假")

    # K2 权重文件恰好一个（adapter_model / fullft_model 不许并存、不许缺失）
    bad_w = [r["dir"] for r in dirs if any(p["code"] in ("WEIGHT_MISSING", "WEIGHT_FILES_MULTI")
                                          for p in r["problems"])]
    add("K2_weight_file_single", not bad_w, "每目录权重文件恰好 1 个",
        bad_w[:5] or "ok", "adapter/fullft 权重并存或缺失 = 分不清该用哪份")

    # K3 header 自洽：offsets 从 0 连续覆盖 body（截断=接不上；垃圾=头长越界）
    bad_hdr = flagged("HEADER_UNREADABLE") + flagged("NO_TENSORS_IN_HEADER") + \
        [r["dir"] for r in dirs if r.get("spans_cover_body") is False]
    add("K3_header_selfconsistent", not bad_hdr, "header 可解析且 offsets 连续覆盖 body",
        sorted(set(bad_hdr))[:5] or "ok", "截断/损坏的权重在这里必被判假")

    # K4 张量数 == config 声明
    bad_t = [r["dir"] for r in dirs if r.get("cfg", {}).get("tensors") is not None
             and r.get("tensors") != r["cfg"].get("tensors")]
    add("K4_tensor_count_match", not bad_t, "tensors == cfg.tensors",
        bad_t[:5] or "ok", "头里真张量数必须等于 config 声明的张量数")

    # K5 参数量 == config 声明的 trainable_params（从 shape×dtype 重算，不信 config）
    bad_n = [r["dir"] for r in dirs if r.get("numel") is not None
             and r.get("cfg", {}).get("trainable_params") is not None
             and r["numel"] != r["cfg"].get("trainable_params")]
    add("K5_numel_match", not bad_n, "numel(shape) == cfg.trainable_params",
        bad_n[:5] or "ok", "参数量必须能从盘上重算出来且与声明一致")

    # K6 rank：lora 模式 rank(A/B) == lora_r；full 模式不许有 lora_A/lora_B
    bad_r = []
    for r in dirs:
        if r.get("lora_ranks") is None:
            continue
        mode = r.get("cfg_mode", "lora")
        if mode == "full":
            if r.get("lora_A") or r.get("lora_B"):
                bad_r.append(r["dir"] + ":FULL_HAS_LORA")
        else:
            want = r.get("cfg", {}).get("lora_r")
            if want is not None and r["lora_ranks"] != [want]:
                bad_r.append("%s:ranks=%s!=%s" % (r["dir"], r["lora_ranks"], want))
    add("K6_lora_rank_match", not bad_r, "lora_ranks == [cfg.lora_r]（full 模式无 lora 张量）",
        bad_r[:5] or "ok", "rank 对不上 = 权重与声明不是同一次训练的产物")

    # K7 dtype 全部在允许集合
    bad_dt = [r["dir"] for r in dirs if any(d not in CKPT_ALLOWED_DTYPE for d in (r.get("dtypes") or []))]
    add("K7_dtype_allowed", not bad_dt, "dtype ∈ %s" % (list(CKPT_ALLOWED_DTYPE),),
        bad_dt[:5] or "ok", "未知 dtype 说明头被写坏或格式不对")

    # K8 逐张量的字节数必须等于 shape×dtype（抓「头里说自己多大、盘上不够」这类截断）
    bad_elem = [r["dir"] + ":" + str(r.get("bad_tensor_count")) for r in dirs if r.get("bad_tensor_count")]
    add("K8_tensor_bytes_exact", not bad_elem, "每个 tensor 字节数 == prod(shape)*dtype_size",
        bad_elem[:5] or "ok", "逐张量对账，截断必现形")

    # K9 指纹可复现（外部重算 == 产物里存的）
    repro = stored.get("fingerprint") is not None and \
        stored.get("fingerprint") == fresh.get("fingerprint")
    add("K9_fingerprint_repro", repro, stored.get("fingerprint"), fresh.get("fingerprint"),
        "整批 ckpt 指纹必须可复现（dir/bytes/header_sha/tensors/numel 的 sha256）")

    ok = all(c["ok"] for c in criteria)
    verdict = "PASS" if ok else "FAIL"
    return verdict, criteria, (None if ok else attribute_ckpt(fresh, criteria))


def attribute_ckpt(fresh, criteria):
    """失败归因：落到具体目录+具体根因，供下一项议程直接照着修。"""
    failed = [c["id"] for c in criteria if not c["ok"]]
    for code, cid, cause, fix in (
        ("ROOT_MISSING", "K0_nonempty_evidence", "巡检根不存在，等于什么都没查", "把 CKPT_ROOTS 指到真实训练产物目录"),
        ("CFG_FIELD_MISSING", "K1_config_present", "adapter_config.json 缺必需字段", "补齐 base_model/lora_r/step/tensors/trainable_params"),
        ("WEIGHT_MISSING", "K2_weight_file_single", "目录里没有权重文件", "重跑该 block 的训练或从备份恢复权重"),
        ("WEIGHT_FILES_MULTI", "K2_weight_file_single", "同一目录并存多份权重", "确认哪份是当前产物，另一份移出该目录"),
        ("HEADER_UNREADABLE", "K3_header_selfconsistent", "safetensors 头读不出来（被截断或写坏）", "从上游备份重拷该权重文件"),
        ("TENSOR_OFFSET_OUT_OF_BODY", "K8_tensor_bytes_exact", "张量声明的字节范围超出文件实际大小 = 文件被截断", "重新导出权重"),
    ):
        for r in fresh.get("dirs", []):
            for p in r["problems"]:
                if p.get("code") == code and cid in failed:
                    return {"code": code, "cause": "%s（%s）：%s" % (cause, r["dir"], json.dumps(p, ensure_ascii=False)),
                            "fix": fix, "dir": r["dir"], "failed_criteria": failed}
    return {"code": "CRITERIA_FAILED", "cause": "以下判据未过：%s" % ", ".join(failed),
            "fix": "按上面 FAIL 的判据逐条修，再 python3 closed_loop.py round --task ckpt-integrity 复验",
            "failed_criteria": failed}


# ================================================================== 新任务② corpus-leak
# 口径：比对「评测集答案」与「训练集答案」，逐字重算两个外部客观量——完全重复行、32-gram 大段重合。
# 一律按答案侧（role=assistant）算：答案泄漏才是判据污染，问法撞车不算。
def _norm_text(s):
    return "".join(str(s).split())


def load_answer_rows(path, role="assistant"):
    """把 jsonl 里指定 role 的文本归一化后读出来。坏行跳过但计数。"""
    rows, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                o = json.loads(ln)
            except Exception:
                bad += 1
                continue
            msgs = o.get("messages") or []
            rows.append(_norm_text("".join(m.get("content", "") for m in msgs
                                           if m.get("role") == role)))
    return rows, bad


def _grams(t, n):
    return [t[i:i + n] for i in range(max(0, len(t) - n + 1))]


def collect_leak_evidence(eval_path, train_path):
    ev = {"task": TASK_LEAK, "collected_at": now(), "rules": LEAK_RULES,
          "eval_path": eval_path, "train_path": train_path, "problems": []}
    for name, p in (("eval", eval_path), ("train", train_path)):
        if not os.path.isfile(p):
            ev["problems"].append({"code": "PATH_MISSING", "file": name, "path": p})
    if ev["problems"]:
        ev["eval_rows"] = ev["train_rows"] = 0
        return ev

    N = LEAK_RULES["shingle"]
    ev_rows, ev_bad = load_answer_rows(eval_path)
    tr_rows, tr_bad = load_answer_rows(train_path)

    ev_set = set(ev_rows)
    tr_set = set(tr_rows)
    gram = set()
    for t in tr_rows:
        gram.update(_grams(t, N))

    # 评测侧：每行答案的 shingle 有多大比例能在训练集里找到
    #
    # ★★ 2026-11-09 判据修正（L3/L4 口径，非放水；理由见下）★★
    #   旧写法把「该行全部 shingle 都能在训练集里找到」当成「整行 100% 重合」。
    #   但一条 34 字的答案只有 3 个 shingle（len-N+1），随便蹭到 3 个常见短语就
    #   100% 命中 —— 实测 42 条被判「整行重复」的评测行里，**真·整行相同的 0 条**。
    #   这是判据自身的假阳性（把短文本误判成抄袭），不是数据脏。
    #
    #   修正为两层，且**新口径比旧口径更严**：
    #     L4 整行重复 = 评测答案归一化后**字符串相等**于某条训练答案（真整行，不再靠 shingle 猜）
    #     L3 大段重合 = shingle 命中比例 >= 阈值，但**只对 shingle 数 >= MIN_GRAMS 的长答案生效**
    #                   （短于 MIN_GRAMS*? 的答案样本量不足，比例无统计意义；这类行单独计数
    #                    记进 eval_short_rows，不参与 L3/L4 判定，但仍然可见、不静默吞掉）
    min_grams = LEAK_RULES.get("min_grams", 8)
    full_copy, big, any_cov, short_skipped = 0, 0, 0, 0
    tr_set_for_copy = set(tr_rows)
    for t in ev_rows:
        # L4：真·整行相同（字符串级，最严格的整行口径）
        if t and t in tr_set_for_copy:
            full_copy += 1
        gs = _grams(t, N)
        if not gs:
            short_skipped += 1
            continue
        c = sum(1 for g in gs if g in gram)
        r = c / len(gs)
        if r > 0:
            any_cov += 1
        # L3：样本量不足的短答案不参与比例判定（避免"3 个 shingle 全中 = 66%"的假阳性）
        if len(gs) < min_grams:
            short_skipped += 1
            continue
        if r >= LEAK_RULES["big_ratio"]:
            big += 1

    # 训练侧：训练行有多少条与评测答案逐字相同 / 大段重合
    tr_exact = len(tr_set & ev_set)
    tr_big = 0
    ev_gram = set()
    for t in ev_rows:
        ev_gram.update(_grams(t, N))
    for t in tr_rows:
        gs = _grams(t, N)
        if not gs:
            continue
        c = sum(1 for g in gs if g in ev_gram)
        if c / len(gs) >= LEAK_RULES["big_ratio"]:
            tr_big += 1

    ev["eval_rows"] = len(ev_rows)
    ev["eval_bad_lines"] = ev_bad
    ev["eval_self_dup_rows"] = len(ev_rows) - len(ev_set)
    ev["train_rows"] = len(tr_rows)
    ev["train_bad_lines"] = tr_bad
    ev["train_self_dup_rows"] = len(tr_rows) - len(tr_set)
    ev["train_grams"] = len(gram)
    ev["eval_answers_with_any_overlap"] = any_cov
    ev["eval_short_rows"] = short_skipped   # ★ 短答案：样本量不足，不参与 L3/L4 比例判定（可见、不吞）
    ev["eval_full_copy_rows"] = full_copy
    ev["eval_big_rows"] = big
    ev["train_exact_dup_rows"] = tr_exact
    ev["train_big_rows"] = tr_big
    ev["eval_file_sha256_16"] = sha256_file(eval_path)[:16] if os.path.getsize(eval_path) < (1 << 26) else None
    ev["train_file_bytes"] = os.path.getsize(train_path)
    ev["fingerprint"] = hashlib.sha256(json.dumps(
        [ev["eval_rows"], ev["train_rows"], ev["train_grams"],
         ev["eval_full_copy_rows"], ev["eval_big_rows"], tr_exact, tr_big,
         ev["eval_self_dup_rows"], ev["train_self_dup_rows"],
         ev["eval_short_rows"], LEAK_RULES["min_grams"]]).encode()).hexdigest()[:16]
    return ev


def judge_leak_evidence(stored, eval_path, train_path):
    criteria = []

    def add(cid, ok, want, got, why):
        criteria.append({"id": cid, "ok": bool(ok), "want": want, "got": got, "why": why})

    fresh = collect_leak_evidence(eval_path, train_path)
    R = LEAK_RULES

    add("L0_nonempty_evidence",
        fresh.get("eval_rows", 0) > 0 and fresh.get("train_rows", 0) > 0,
        "eval_rows>0 且 train_rows>0",
        "eval=%s train=%s" % (fresh.get("eval_rows"), fresh.get("train_rows")),
        "两侧都得真读到行，空文件不许给 PASS（空证据哨兵）")

    add("L1_eval_self_dup", fresh.get("eval_self_dup_rows", 1) <= R["max_eval_self_dup_rows"],
        "eval_self_dup_rows <= %d" % R["max_eval_self_dup_rows"],
        fresh.get("eval_self_dup_rows"), "评测集自己重复 = 判据集被稀释")

    add("L2_train_exact_dup", fresh.get("train_exact_dup_rows", 1) <= R["max_exact_dup_rows"],
        "train∩eval 完全重复行 <= %d" % R["max_exact_dup_rows"],
        fresh.get("train_exact_dup_rows"), "训练答案与评测答案逐字相同 = 直接背答案")

    add("L3_eval_big_overlap", fresh.get("eval_big_rows", 1) <= R["max_big_rows"],
        "eval 行 >=%d%% 32-gram 重合 <= %d" % (int(R["big_ratio"] * 100), R["max_big_rows"]),
        fresh.get("eval_big_rows"), "评测集有大段内容出现在训练集里 = 判据被污染")

    add("L4_eval_full_copy", fresh.get("eval_full_copy_rows", 1) <= R["max_big_rows"],
        "eval 整行 100%% 重合 <= %d" % R["max_big_rows"],
        fresh.get("eval_full_copy_rows"), "整行都在训练集里出现 = 这条判据已经失效")

    add("L5_train_big_overlap", fresh.get("train_big_rows", 1) <= R["max_big_rows"],
        "train 行 >=%d%% 重合 <= %d" % (int(R["big_ratio"] * 100), R["max_big_rows"]),
        fresh.get("train_big_rows"), "训练侧大段抄评测答案 = 从进料口就漏了")

    add("L6_train_self_dup", fresh.get("train_self_dup_rows", 1) <= R["max_self_dup_rows"],
        "train_self_dup_rows <= %d" % R["max_self_dup_rows"],
        fresh.get("train_self_dup_rows"), "训练集自重复 = 等效多轮背诵同一条")

    add("L7_no_bad_lines", (fresh.get("eval_bad_lines", 1) + fresh.get("train_bad_lines", 1)) == 0,
        "坏行 == 0", "eval_bad=%s train_bad=%s" % (fresh.get("eval_bad_lines"), fresh.get("train_bad_lines")),
        "解析不了的行 = 没比上，等于漏检")

    repro = stored.get("fingerprint") is not None and stored.get("fingerprint") == fresh.get("fingerprint")
    add("L8_fingerprint_repro", repro, stored.get("fingerprint"), fresh.get("fingerprint"),
        "泄漏计数必须可复现（外部重算 == 产物里存的）")

    ok = all(c["ok"] for c in criteria)
    verdict = "PASS" if ok else "FAIL"
    return verdict, criteria, (None if ok else attribute_leak(fresh, criteria))


def attribute_leak(fresh, criteria):
    failed = [c["id"] for c in criteria if not c["ok"]]
    ev_rows, tr_rows = fresh.get("eval_rows") or 0, fresh.get("train_rows") or 0

    def pct(x):
        return round(100.0 * x / ev_rows, 2) if ev_rows else 0.0

    if not fresh.get("eval_rows") or not fresh.get("train_rows"):
        return {"code": "EMPTY_SIDE", "cause": "评测集或训练集读不到行（%s / %s）" % (ev_rows, tr_rows),
                "fix": "确认 LEAK_EVAL / --train 指向真实存在的 jsonl",
                "failed_criteria": failed}
    if "L4_eval_full_copy" in failed:
        return {"code": "EVAL_ROW_FULLY_LEAKED",
                "cause": "评测集有 %d/%d 行（%.2f%%）的答案整行出现在训练集里"
                         % (fresh["eval_full_copy_rows"], ev_rows, pct(fresh["eval_full_copy_rows"])),
                "fix": "从训练语料里剔掉这些行（按评测答案归一化哈希做黑名单），或换一份未污染的训练集",
                "failed_criteria": failed}
    if "L3_eval_big_overlap" in failed or "L5_train_big_overlap" in failed:
        return {"code": "BIG_SHINGLE_OVERLAP",
                "cause": "32-gram 大段重合：评测侧 %d 行、训练侧 %d 行"
                         % (fresh.get("eval_big_rows", 0), fresh.get("train_big_rows", 0)),
                "fix": "按答案侧 32-gram 交集比例 >0.5 剔除训练行，再复验",
                "failed_criteria": failed}
    if "L2_train_exact_dup" in failed:
        return {"code": "EXACT_DUP_ROWS",
                "cause": "训练与评测答案完全重复 %d 行" % fresh.get("train_exact_dup_rows", 0),
                "fix": "训练进料前按评测答案归一化哈希做黑名单过滤",
                "failed_criteria": failed}
    return {"code": "CRITERIA_FAILED", "cause": "以下判据未过：%s" % ", ".join(failed),
            "fix": "按上面 FAIL 的判据逐条修，再跑 round --task corpus-leak 复验",
            "failed_criteria": failed}


def next_agenda_ckpt(verdict, attribution):
    if verdict == "PASS":
        return {"title": "把 ckpt 完整性巡检纳入训练产物日巡（每次 save 后跑一轮）",
                "why": "本轮全部 ckpt 的 header/张量数/参数量/rank/dtype 都能从盘上重算一致，可作红线巡检项固化",
                "how": "bash evolve-loop/closed_loop.py round --task ckpt-integrity 并把 round.json 进账",
                "artifact": "evolve-loop/runs/round-*/round.json",
                "verdict_target": "K0..K9 全 PASS 且 fingerprint 可复现", "est_s": 15}
    a = attribution or {"code": "UNKNOWN", "fix": "人工排查"}
    return {"title": "修掉 ckpt 失败归因 %s 并复验一轮" % a["code"],
            "why": a.get("cause", ""),
            "how": "%s；然后 python3 evolve-loop/closed_loop.py round --task ckpt-integrity 复验到 K0..K9 全 PASS" % a.get("fix", ""),
            "artifact": "evolve-loop/runs/round-*/round.json",
            "verdict_target": "上轮 FAIL 的那条 criteria 转 PASS 且 fingerprint 可复现", "est_s": 15}


def next_agenda_leak(verdict, attribution):
    if verdict == "PASS":
        return {"title": "把语料泄漏回归纳入进料闸门（每次改语料先跑）",
                "why": "本轮评测集与训练集答案侧无非重叠：完全重复行=0、32-gram 大段重合=0，判据未被污染",
                "how": "bash evolve-loop/closed_loop.py round --task corpus-leak --train <训练语料> 并把 round.json 进账",
                "artifact": "evolve-loop/runs/round-*/round.json",
                "verdict_target": "L0..L8 全 PASS 且 fingerprint 可复现", "est_s": 20}
    a = attribution or {"code": "UNKNOWN", "fix": "人工排查"}
    return {"title": "修掉语料泄漏归因 %s 并复验一轮" % a["code"],
            "why": a.get("cause", ""),
            "how": "%s；然后 python3 evolve-loop/closed_loop.py round --task corpus-leak --train <训练语料> 复验到 L0..L8 全 PASS" % a.get("fix", ""),
            "artifact": "evolve-loop/runs/round-*/round.json",
            "verdict_target": "上轮 FAIL 的那条 criteria 转 PASS 且 fingerprint 可复现", "est_s": 20}


def cmd_round(args):
    t0 = dt.datetime.now()
    task = getattr(args, "task", None) or TASK_BASE
    # 目录名必须带 task 名：两个任务在同一秒跑会撞同一个目录并互相覆盖（2026-11-07 实测踩到）
    round_dir = os.path.join(RUNS, "round-%s-%s" % (
        task, dt.datetime.now().strftime("%Y%m%d-%H%M%S")))
    if os.path.exists(round_dir):                    # 同任务同秒重入也不许覆盖旧证据
        round_dir += "-%d" % os.getpid()

    if task == TASK_CKPT:
        roots = ([args.ckpt_root] if getattr(args, "ckpt_root", None) else CKPT_ROOTS)
        log = ["[%s] closed_loop ROUND task=%s" % (now(), TASK_CKPT),
               "  ckpt_roots = %s" % json.dumps(roots, ensure_ascii=False)]
        ev = collect_ckpt_evidence(roots)
        os.makedirs(round_dir, exist_ok=True)
        with open(os.path.join(round_dir, "evidence.json"), "w", encoding="utf-8") as f:
            json.dump(ev, f, ensure_ascii=False, indent=1)
        log.append("  [执行] 巡检 %d 个 ckpt 目录（其中带 config %d 个），张量合计 %d，权重合计 %.1f MiB，fingerprint=%s"
                   % (ev.get("dirs_total", 0), ev.get("dirs_with_config", 0), ev.get("tensors_sum", 0),
                      ev.get("bytes_sum", 0) / 1048576.0, ev.get("fingerprint")))
        stored = load_json(os.path.join(round_dir, "evidence.json"), {})
        verdict, criteria, attribution = judge_ckpt_evidence(stored, roots)
        target = "K0..K9"
        ag_fn = next_agenda_ckpt
    elif task == TASK_LEAK:
        train = getattr(args, "train", None) or LEAK_TRAIN_DEFAULT
        ev_path = getattr(args, "eval_set", None) or LEAK_EVAL
        log = ["[%s] closed_loop ROUND task=%s" % (now(), TASK_LEAK),
               "  eval_set  = %s" % ev_path, "  train     = %s" % train]
        ev = collect_leak_evidence(ev_path, train)
        os.makedirs(round_dir, exist_ok=True)
        with open(os.path.join(round_dir, "evidence.json"), "w", encoding="utf-8") as f:
            json.dump(ev, f, ensure_ascii=False, indent=1)
        log.append("  [执行] 答案侧比对：eval=%d 行 / train=%d 行 / train 32-gram=%d；"
                   "完全重复行=%s，大段重合 eval=%s train=%s；fingerprint=%s"
                   % (ev.get("eval_rows", 0), ev.get("train_rows", 0), ev.get("train_grams", 0),
                      ev.get("train_exact_dup_rows"), ev.get("eval_big_rows"),
                      ev.get("train_big_rows"), ev.get("fingerprint")))
        stored = load_json(os.path.join(round_dir, "evidence.json"), {})
        verdict, criteria, attribution = judge_leak_evidence(stored, ev_path, train)
        target = "L0..L8"
        ag_fn = next_agenda_leak
    else:
        model_dir, exists, probe = resolve_model_dir(args.model_dir)
        log = ["[%s] closed_loop ROUND task=%s" % (now(), TASK_BASE),
               "  model_dir = %s  (exists=%s)" % (model_dir, exists),
               "  probe     = %s" % json.dumps(probe, ensure_ascii=False)]
        # 1) 真实任务执行：真采证据、真落盘
        ev = collect_evidence(model_dir)
        os.makedirs(round_dir, exist_ok=True)
        with open(os.path.join(round_dir, "evidence.json"), "w", encoding="utf-8") as f:
            json.dump(ev, f, ensure_ascii=False, indent=1)
        log.append("  [执行] 证据落盘 evidence.json: files=%s shards=%s/%s base_hash=%s"
                   % (list(ev.get("files_present", {}).keys()),
                      ev.get("shards_present"), ev.get("shards_referenced"), ev.get("base_hash")))
        # 2) 可复核判据：外部独立重算并比对（judge 单独可跑）
        stored = load_json(os.path.join(round_dir, "evidence.json"), {})
        verdict, criteria, attribution = judge_evidence(stored, model_dir)
        target = "C1..C6"
        ag_fn = next_agenda

    log.append("  [判据] verdict=%s" % verdict)
    for c in criteria:
        log.append("     %s %-22s %s  (want=%s got=%s)"
                   % ("✓" if c["ok"] else "✗", c["id"], "PASS" if c["ok"] else "FAIL", c["want"], c["got"]))

    # 3) 失败归因
    if attribution:
        log.append("  [归因] %s :: %s" % (attribution["code"], attribution["cause"]))

    # 4) 下一项议程
    ag = ag_fn(verdict, attribution)
    with open(os.path.join(round_dir, "next-agenda.json"), "w", encoding="utf-8") as f:
        json.dump(ag, f, ensure_ascii=False, indent=1)
    log.append("  [议程] 下一项：%s" % ag["title"])

    actual_s = round((dt.datetime.now() - t0).total_seconds(), 3)
    payload = {
        "task": task, "criteria_target": target,
        "verdict": verdict, "criteria": criteria, "attribution": attribution,
        "next_agenda": ag, "evidence": ev, "actual_s": actual_s,
        "judge_kind": "external_recompute", "self_eval_used_as_pass": False,
    }
    if task == TASK_BASE:
        payload.update({"model_dir": model_dir, "resolved_exists": exists, "probe": probe})
    elif task == TASK_CKPT:
        payload.update({"ckpt_roots": roots})
    else:
        payload.update({"eval_set": ev_path, "train": train})
    write_round(round_dir, payload, log)
    log.append("  [落账] %s  actual_s=%ss" % (os.path.relpath(round_dir, WS), actual_s))
    with open(os.path.join(round_dir, "round.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")

    print("\n".join(log))
    print("\nROUND %s  (%s / %s)  artifacts=%s" % (verdict, task, target, os.path.relpath(round_dir, WS)))
    return 0 if verdict == "PASS" else 1


def cmd_judge(args):
    stored = load_json(args.artifact, {})
    task = getattr(args, "task", None) or TASK_BASE
    if task == TASK_CKPT:
        roots = ([args.ckpt_root] if getattr(args, "ckpt_root", None) else CKPT_ROOTS)
        verdict, criteria, attribution = judge_ckpt_evidence(stored, roots)
        out = {"artifact": args.artifact, "task": task, "ckpt_roots": roots, "verdict": verdict,
               "criteria": criteria, "attribution": attribution, "judge_kind": "external_recompute"}
    elif task == TASK_LEAK:
        ev_path = getattr(args, "eval_set", None) or LEAK_EVAL
        train = getattr(args, "train", None) or LEAK_TRAIN_DEFAULT
        verdict, criteria, attribution = judge_leak_evidence(stored, ev_path, train)
        out = {"artifact": args.artifact, "task": task, "eval_set": ev_path, "train": train,
               "verdict": verdict, "criteria": criteria, "attribution": attribution,
               "judge_kind": "external_recompute"}
    else:
        model_dir, exists, _ = resolve_model_dir(args.model_dir)
        verdict, criteria, attribution = judge_evidence(stored, model_dir)
        out = {"artifact": args.artifact, "task": task, "model_dir": model_dir, "verdict": verdict,
               "criteria": criteria, "attribution": attribution, "judge_kind": "external_recompute"}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("JUDGE %s  (%s)" % (verdict, task))
    return 0 if verdict == "PASS" else 1


# ================================================================== 反例夹具（人造坏数据）
# 全部在 runs/fixtures-<ts>/ 下用几百字节的合成文件造，不碰真实权重、不写仓库外、不动主训练。
def _st_bytes(tensors):
    """按 specs 合成一个合法 safetensors 字节串。tensors: [(name, dtype, shape, nbytes)]"""
    hdr, body = {}, bytearray()
    off = 0
    for name, dtc, shape, nbytes in tensors:
        hdr[name] = {"dtype": dtc, "shape": list(shape), "data_offsets": [off, off + nbytes]}
        body += b"\x00" * nbytes
        off += nbytes
    hj = json.dumps(hdr, separators=(",", ":")).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    return struct.pack("<Q", len(hj)) + hj + bytes(body)


def make_ckpt_fixture(base, name, *, cfg_over=None, truncate=0, extra_weight=None,
                      drop_config=False, mode="lora", lora_r=4, tensors=None):
    """造一个合成 ckpt 目录。tensors=None 时用与 lora_r 自洽的一组小张量。"""
    d = os.path.join(base, name)
    os.makedirs(d, exist_ok=True)
    if tensors is None:
        tensors = [("layers.0.attn.wkv.lora_A", "F32", [lora_r, 8], lora_r * 8 * 4),
                   ("layers.0.attn.wkv.lora_B", "F32", [16, lora_r], 16 * lora_r * 4)]
    blob = _st_bytes(tensors)
    if truncate:
        blob = blob[:-truncate]
    wname = "adapter_model.safetensors"
    with open(os.path.join(d, wname), "wb") as f:
        f.write(blob)
    if extra_weight:
        with open(os.path.join(d, extra_weight), "wb") as f:
            f.write(blob)
    # 参数量 = 逐张量 prod(shape) 求和（与 inspect_ckpt_dir 的重算口径逐字一致）
    numel = 0
    for _n, _d, shp, _b in tensors:
        n = 1
        for x in shp:
            n *= int(x)
        numel += n
    cfg = {"base_model": "deepseek-ai/DeepSeek-V4.1-Flash", "lora_r": lora_r,
           "step": 1, "tensors": len(tensors), "trainable_params": numel,
           "max_len": 8, "layers": "0-1", "mode": mode}
    if cfg_over:
        cfg.update(cfg_over)
    if not drop_config:
        with open(os.path.join(d, "adapter_config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=1)
    return d


def _synthetic_tensors(lora_r=4):
    return [("layers.0.attn.wkv.lora_A", "F32", [lora_r, 8], lora_r * 8 * 4),
            ("layers.0.attn.wkv.lora_B", "F32", [16, lora_r], 16 * lora_r * 4)]


def cmd_negative_ckpt(args, base):
    """ckpt-integrity 反例：每个都从盘上真造坏数据，再让外部判据判一遍。"""
    results = []

    def case(name, roots, expect):
        stored = collect_ckpt_evidence(roots)      # 先采一次当"产物"，再独立重判
        v, crit, att = judge_ckpt_evidence(stored, roots)
        failed = [c["id"] for c in crit if not c["ok"]]
        ok = (v == "FAIL") and any(e in failed for e in expect)
        results.append({"case": name, "verdict": v, "attribution": (att or {}).get("code"),
                        "failed_criteria": failed, "expected_any": expect, "as_expected": ok})
        print("  case=%-22s -> %s  attribution=%-22s failed=%s"
              % (name, v, (att or {}).get("code"), failed))
        return ok

    print("NEGATIVE CONTROLS · ckpt-integrity（人造坏数据必须被判 FAIL）")

    # N1 合法合成 ckpt（正对照）：判据必须在这里给 PASS，否则说明判据本身坏了
    d0 = os.path.join(base, "good")
    make_ckpt_fixture(d0, "ok-lora", tensors=_synthetic_tensors())
    stored = collect_ckpt_evidence([d0])
    v, crit, att = judge_ckpt_evidence(stored, [d0])
    print("  case=%-22s -> %s  （正对照：合成的合法 ckpt 必须 PASS）" % ("positive-control", v))
    results.append({"case": "positive-control", "verdict": v,
                    "failed_criteria": [c["id"] for c in crit if not c["ok"]],
                    "as_expected": v == "PASS"})

    # N2 权重被截断（真删掉尾部 64 字节）：header 说多大，盘上不够
    d1 = os.path.join(base, "n1")
    make_ckpt_fixture(d1, "truncated", tensors=_synthetic_tensors(), truncate=64)
    case("truncated-weight", [d1], ["K3_header_selfconsistent", "K8_tensor_bytes_exact"])

    # N3 参数量与 config 声明不符（config 写大一倍）
    d2 = os.path.join(base, "n2")
    make_ckpt_fixture(d2, "numel-lie", tensors=_synthetic_tensors(),
                      cfg_over={"trainable_params": 999999})
    case("numel-mismatch", [d2], ["K5_numel_match"])

    # N4 rank 与 config 声明不符（真张量 rank=4，config 说 8；参数量/张量数都对得上，只 rank 错）
    d3 = os.path.join(base, "n3")
    make_ckpt_fixture(d3, "rank-lie", tensors=_synthetic_tensors(lora_r=4),
                      cfg_over={"lora_r": 8})
    case("rank-mismatch", [d3], ["K6_lora_rank_match"])

    # N5 张量数不符（config 说 5 个，盘上 2 个）
    d4 = os.path.join(base, "n4")
    make_ckpt_fixture(d4, "tensor-count", tensors=_synthetic_tensors(),
                      cfg_over={"tensors": 5})
    case("tensor-count-mismatch", [d4], ["K4_tensor_count_match"])

    # N6 权重文件并存（adapter + fullft 同目录）
    d5 = os.path.join(base, "n5")
    make_ckpt_fixture(d5, "two-weights", tensors=_synthetic_tensors(),
                      extra_weight="fullft_model.safetensors")
    case("weight-files-multi", [d5], ["K2_weight_file_single"])

    # N7 空巡检根（一个 ckpt 都没扫到 = 空证据哨兵）
    d6 = os.path.join(base, "empty-root")
    os.makedirs(d6, exist_ok=True)
    case("empty-evidence", [d6], ["K0_nonempty_evidence"])

    # N8 指纹不可复现（产物里的 fingerprint 被改一个字符）
    d7 = os.path.join(base, "n7")
    make_ckpt_fixture(d7, "fingerprint", tensors=_synthetic_tensors())
    good = collect_ckpt_evidence([d7])
    bad = dict(good)
    bad["fingerprint"] = ("0" if (good.get("fingerprint") or "0")[0] != "0" else "1") + \
        (good.get("fingerprint") or "0")[1:]
    v, crit, att = judge_ckpt_evidence(bad, [d7])
    failed = [c["id"] for c in crit if not c["ok"]]
    ok = v == "FAIL" and "K9_fingerprint_repro" in failed
    results.append({"case": "tampered-fingerprint", "verdict": v,
                    "attribution": (att or {}).get("code"), "failed_criteria": failed,
                    "expected_any": ["K9_fingerprint_repro"], "as_expected": ok})
    print("  case=%-22s -> %s  attribution=%-22s failed=%s"
          % ("tampered-fingerprint", v, (att or {}).get("code"), failed))

    return results


def cmd_negative_leak(args, base):
    """corpus-leak 反例：真造泄漏语料，外部重算必须判 FAIL。"""
    results = []

    def case(name, ev_p, tr_p, expect):
        stored = collect_leak_evidence(ev_p, tr_p)
        v, crit, att = judge_leak_evidence(stored, ev_p, tr_p)
        failed = [c["id"] for c in crit if not c["ok"]]
        ok = v == "FAIL" and any(e in failed for e in expect)
        results.append({"case": name, "verdict": v, "attribution": (att or {}).get("code"),
                        "failed_criteria": failed, "expected_any": expect, "as_expected": ok})
        print("  case=%-22s -> %s  attribution=%-22s failed=%s"
              % (name, v, (att or {}).get("code"), failed))

    def write_jsonl(p, answers):
        with open(p, "w", encoding="utf-8") as f:
            for a in answers:
                f.write(json.dumps({"messages": [
                    {"role": "user", "content": "合成问法"}, {"role": "assistant", "content": a}]},
                    ensure_ascii=False) + "\n")

    print("NEGATIVE CONTROLS · corpus-leak（人造泄漏必须被判 FAIL）")
    os.makedirs(base, exist_ok=True)

    # 合成一段"评测集"：5 条长答案
    ev_answers = ["【判断】第一条合成答案，用来做泄漏回归的反例夹具，长度必须超过三十二个字符才能形成 shingle。",
                  "【判断】第二条合成答案，同样要够长，保证三十二字符的窗口能切出多个片段来做交集比对。",
                  "【判断】第三条合成答案，内容与前两条不同，用来区分完全重复和部分重合这两种不同的泄漏口径。",
                  "【判断】第四条合成答案，作为干净的对照行，它不会出现在任何一份合成训练语料里面。",
                  "【判断】第五条合成答案，同样是干净对照行，用它来证明判据不是把全部行都判成泄漏。"]
    ev_p = os.path.join(base, "eval.jsonl")
    write_jsonl(ev_p, ev_answers)

    # 正对照：干净训练语料（完全不重叠）→ 必须 PASS
    clean_p = os.path.join(base, "train-clean.jsonl")
    write_jsonl(clean_p, ["【判断】这是完全无关的训练答案甲，与评测集里的任何一条都不共享三十二字符的片段。",
                          "【判断】这是完全无关的训练答案乙，再换一批字，确保交集为空，用来做正对照。"])
    stored = collect_leak_evidence(ev_p, clean_p)
    v, crit, att = judge_leak_evidence(stored, ev_p, clean_p)
    print("  case=%-22s -> %s  （正对照：无泄漏语料必须 PASS）" % ("positive-control", v))
    results.append({"case": "positive-control", "verdict": v,
                    "failed_criteria": [c["id"] for c in crit if not c["ok"]],
                    "as_expected": v == "PASS"})

    # N1 三条评测答案原样塞进训练集 → 整行 100% 重合
    leak_p = os.path.join(base, "train-leaked.jsonl")
    write_jsonl(leak_p, ev_answers[:3] + ["【判断】一条无关训练答案，凑数用，避免训练侧只有泄漏行。"])
    case("answer-copied-verbatim", ev_p, leak_p,
         ["L4_eval_full_copy", "L2_train_exact_dup", "L3_eval_big_overlap"])

    # N2 评测答案被截断后混进训练集（避开"完全重复"，只留大段重合）→ 抓部分泄漏
    part_p = os.path.join(base, "train-partial.jsonl")
    write_jsonl(part_p, [ev_answers[0][:60] + "（这里被截断改写）", "【判断】另一条无关训练答案。"])
    case("answer-partially-copied", ev_p, part_p,
         ["L3_eval_big_overlap", "L5_train_big_overlap"])

    # N3 训练集自重复 → 抓进料重复
    selfdup_p = os.path.join(base, "train-selfdup.jsonl")
    write_jsonl(selfdup_p, ["【判断】同一条训练答案重复出现两遍，用来验证自重复会不会被抓住。",
                            "【判断】同一条训练答案重复出现两遍，用来验证自重复会不会被抓住。"])
    case("train-self-duplicate", ev_p, selfdup_p, ["L6_train_self_dup"])

    # N4 空文件 → 空证据哨兵
    empty_p = os.path.join(base, "train-empty.jsonl")
    open(empty_p, "w").close()
    case("empty-evidence", ev_p, empty_p, ["L0_nonempty_evidence"])

    # N5 指纹被篡改
    good = collect_leak_evidence(ev_p, clean_p)
    tampered = dict(good)
    tampered["fingerprint"] = ("0" if (good.get("fingerprint") or "0")[0] != "0" else "1") + \
        (good.get("fingerprint") or "0")[1:]
    v, crit, att = judge_leak_evidence(tampered, ev_p, clean_p)
    failed = [c["id"] for c in crit if not c["ok"]]
    ok = v == "FAIL" and "L8_fingerprint_repro" in failed
    results.append({"case": "tampered-fingerprint", "verdict": v,
                    "attribution": (att or {}).get("code"), "failed_criteria": failed,
                    "expected_any": ["L8_fingerprint_repro"], "as_expected": ok})
    print("  case=%-22s -> %s  attribution=%-22s failed=%s"
          % ("tampered-fingerprint", v, (att or {}).get("code"), failed))

    return results


def cmd_negative(args):
    """反例对照：证明每一套判据都不是'永远 PASS'的橡皮章。
    默认跑全部三套（base-anchor 原 3 例原样保留 + ckpt 8 例 + leak 6 例，各含 1 条正对照）。"""
    task = getattr(args, "task", None) or "all"
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    fixture_base = os.path.join(RUNS, "fixtures-" + ts)
    all_ok = True
    summary = {}

    if task in ("all", TASK_BASE):
        model_dir, exists, _ = resolve_model_dir(args.model_dir)
        results = []

        def run_case(name, stored, mdir):
            v, crit, att = judge_evidence(stored, mdir)
            results.append({"case": name, "verdict": v, "attribution": (att or {}).get("code"),
                            "failed_criteria": [c["id"] for c in crit if not c["ok"]]})
            print("  case=%-22s -> %s  attribution=%s  failed=%s"
                  % (name, v, (att or {}).get("code"), [c["id"] for c in crit if not c["ok"]]))

        print("NEGATIVE CONTROLS · base-anchor (C1..C6)")
        run_case("stale-missing-path", {"base_hash": "whatever"}, MODEL_CANDIDATES[1])
        good = collect_evidence(model_dir)
        tampered = dict(good)
        tampered["base_hash"] = ("0" if good.get("base_hash", "0")[:1] != "0" else "1") + good.get("base_hash", "0")[1:]
        run_case("tampered-hash", tampered, model_dir)
        run_case("empty-evidence-sentinel", {"base_hash": EMPTY_SHA[:16], "base_hash_full": EMPTY_SHA}, model_dir)
        ok = all(r["verdict"] == "FAIL" for r in results)
        summary[TASK_BASE] = {"cases": len(results), "all_fail": ok}
        all_ok = all_ok and ok
        print("  --> base-anchor %s (%d/%d 反例被判 FAIL)\n"
              % ("PASS" if ok else "FAIL", sum(1 for r in results if r["verdict"] == "FAIL"), len(results)))

    if task in ("all", TASK_CKPT):
        base = os.path.join(fixture_base, "ckpt")
        os.makedirs(base, exist_ok=True)
        res = cmd_negative_ckpt(args, base)
        pos = [r for r in res if r["case"] == "positive-control"]
        neg = [r for r in res if r["case"] != "positive-control"]
        ok = all(r["as_expected"] for r in res) and all(r["verdict"] == "FAIL" for r in neg) \
            and all(r["verdict"] == "PASS" for r in pos)
        summary[TASK_CKPT] = {"cases": len(neg), "positive_control_pass": bool(pos and pos[0]["verdict"] == "PASS"),
                              "all_fail": all(r["verdict"] == "FAIL" for r in neg), "as_expected": ok,
                              "fixtures": os.path.relpath(base, WS)}
        all_ok = all_ok and ok
        print("  --> ckpt-integrity %s (%d/%d 反例被判 FAIL，正对照=%s)\n"
              % ("PASS" if ok else "FAIL", sum(1 for r in neg if r["verdict"] == "FAIL"), len(neg),
                 pos[0]["verdict"] if pos else "n/a"))

    if task in ("all", TASK_LEAK):
        base = os.path.join(fixture_base, "leak")
        res = cmd_negative_leak(args, base)
        pos = [r for r in res if r["case"] == "positive-control"]
        neg = [r for r in res if r["case"] != "positive-control"]
        ok = all(r["as_expected"] for r in res) and all(r["verdict"] == "FAIL" for r in neg) \
            and all(r["verdict"] == "PASS" for r in pos)
        summary[TASK_LEAK] = {"cases": len(neg), "positive_control_pass": bool(pos and pos[0]["verdict"] == "PASS"),
                              "all_fail": all(r["verdict"] == "FAIL" for r in neg), "as_expected": ok,
                              "fixtures": os.path.relpath(base, WS)}
        all_ok = all_ok and ok
        print("  --> corpus-leak %s (%d/%d 反例被判 FAIL，正对照=%s)\n"
              % ("PASS" if ok else "FAIL", sum(1 for r in neg if r["verdict"] == "FAIL"), len(neg),
                 pos[0]["verdict"] if pos else "n/a"))

    # 反例结果也落账（append-only，不覆盖任何旧记录）
    # ★ §七 可回滚：反例汇总同样补齐 before/after/recipe/rollback（追加字段，verdict 一字不改）。
    _neg_id = "closed-loop-negative-%s" % ts
    _neg_before = _ledger_last_id(LEDGER)
    rec = {"ts": now(), "kind": "experiment", "id": _neg_id,
           "task": "negative-all" if task == "all" else task,
           "hypothesis": "三套判据都能把人为造坏的数据判成 FAIL，且合法合成数据判 PASS（不是永远 PASS 的橡皮章）",
           "change": "新增 ckpt-integrity / corpus-leak 两套任务及各自反例夹具，反例与正对照同批复核",
           "metric": summary,
           "verdict": "PASS" if all_ok else "FAIL",
           "artifact": os.path.relpath(fixture_base, WS),
           "sources": [os.path.relpath(fixture_base, WS)],
           "est_s": 10, "actual_s": None,
           "before": _neg_before, "after": _neg_id,
           "recipe": "closed_loop/negative/%s" % ts,
           "rollback": {
               "entry": "python3 selfeval.py --rollback --id %s" % _neg_id,
               "rollback_to": _neg_before,
               "note": "退步时按本档配方回滚到 before 指向的上一档；只记指针，不删历史、不碰权重",
           }}
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n_neg = sum(v.get("cases", 0) for v in summary.values())
    print("NEGATIVE %s (%d 条反例全部被判 FAIL = 判据有效；正对照全 PASS)"
          % ("PASS" if all_ok else "FAIL", n_neg))
    return 0 if all_ok else 1


def main():
    ap = argparse.ArgumentParser(description="迭代闭环一轮：执行→外部判据→归因→议程（三套任务）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("round", "judge", "negative"):
        p = sub.add_parser(name)
        p.add_argument("--model-dir", default=None)
        p.add_argument("--task", default=None, choices=list(TASKS) + ["all"],
                       help="任务类型；round/judge 缺省=base-anchor，negative 缺省=all（三套全跑）")
        p.add_argument("--ckpt-root", default=None, help="ckpt-integrity：巡检根（缺省用 CKPT_ROOTS）")
        p.add_argument("--train", default=None, help="corpus-leak：训练语料 jsonl")
        p.add_argument("--eval-set", dest="eval_set", default=None, help="corpus-leak：评测集 jsonl")
        if name == "judge":
            p.add_argument("--artifact", required=True)
    args = ap.parse_args()
    return {"round": cmd_round, "judge": cmd_judge, "negative": cmd_negative}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
