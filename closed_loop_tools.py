#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""closed_loop_tools.py —— 把「评测泄漏检查」与「四份文件快照对比」接进迭代闭环。

与 closed_loop.py / closed_loop_ext.py / closed_loop_audit.py 的关系：
**独立模块，不改那三个文件一个字节**，只 import closed_loop 拿公共小件（WS/RUNS/LEDGER/now/load_json），
复用同一条闭环链：真实任务执行 → 外部独立重算判据 → 失败归因 → 下一项议程 → 量化落账。

被接入的两个工具（已存在，只读，一字未改）：
   09-运维工具/评测泄漏检查.py <评估标尺> <语料>   退出码 0=无泄漏 / 1=有 LEAK
   09-运维工具/四份文件快照对比.sh save|check   退出码 0=结构无损失 / 1=有结构变化 / 2=没快照

为什么这两个必须进闭环（不是"再跑一遍"，是"证明它真会报警"）：
  · 两个工具都是**闸门**性质：它们说"没问题"的时候，如果它其实是个橡皮章，比没有闸门更危险。
  · 所以本模块的判据不是"工具退出码 == 0"，而是**反例必须被抓且点名**：
    在 /tmp 副本上人造违规，工具必须判红、必须指出是哪一条/哪一个文件，正对照必须判绿。
  · 归因：工具不报警 = 评估标尺坏（PAPER_STAMP），不是"运气好"。

判据（写死，改它就是改评估标尺）
    A0 工具真跑出可解析结论（泄漏检查吐 json / 快照检查吐逐文件行），退出码在允许集合内
    A1 工具自洽：逐条结论与汇总行/退出码对得上（不是嘴上说 LEAK 但列表空空）
    A2 双实现交叉：本模块独立实现同一口径重算，逐项与工具结论一致
    A3 正对照通过：干净副本必须判绿（否则工具是"永远红"，同样是坏闸门）
    A4 **反例必须被抓且点名**：每个反例判定工具抓到了、且指向预期的那一项
    A5 指纹可复现 / 真文件未被触碰：跑完真文件 sha256 与跑前一致

子命令
    round --task <task>    跑一轮：执行工具 → 判据 → 归因 → 下一项议程 → 落账
    judge  --artifact ...  只做外部复核（从盘上重算并比对）
    negative               反例对照（/tmp 副本；每个工具 ≥2 个反例 + 正对照）
    tasks                  列出本模块注册的任务（含判据说明）

用法
    python3 closed_loop_tools.py tasks
    python3 closed_loop_tools.py round --task eval-leak-check
    python3 closed_loop_tools.py round --task docs-snapshot-check
    python3 closed_loop_tools.py negative

硬边界：纯 CPU（不 import torch / 不起任何 CUDA 进程 / 不联网）、只读真文件、
反例夹具一律落 /tmp 并在跑完删除（账本与 round 目录里留结论与夹具清单）。
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import closed_loop as cl

WS = cl.WS
RUNS = cl.RUNS
LEDGER = cl.LEDGER
now = cl.now
load_json = cl.load_json
sha256_file = cl.sha256_file

# ---------------------------------------------------------------- 任务常量（写死）
TASK_LEAK = "eval-leak-check"
TASK_SNAP = "docs-snapshot-check"
TOOLS_TASKS = (TASK_LEAK, TASK_SNAP)

LEAK_SCRIPT_REL = os.path.join("09-运维工具", "评测泄漏检查.py")
LEAK_SCRIPT = os.path.join(WS, LEAK_SCRIPT_REL)
SNAP_SCRIPT_REL = os.path.join("09-运维工具", "四份文件快照对比.sh")
SNAP_SCRIPT = os.path.join(WS, SNAP_SCRIPT_REL)

# 真评估标尺 / 真语料（生产口径：m3 干净评估标尺 vs 字节训练混合语料）
REAL_RULER_REL = os.path.join("07-网络调度", "dispatch-train", "m3-ruler-clean-n40-dedup-20261108.jsonl")
REAL_CORPUS_REL = os.path.join("07-网络调度", "dispatch-train", "byte-train-mix.jsonl")
REAL_RULER = os.path.join(WS, REAL_RULER_REL)
REAL_CORPUS = os.path.join(WS, REAL_CORPUS_REL)

# 快照对比要盯的四份文件（与巡检脚本同一份名单；两边不一致就是评估标尺裂了）
SNAP_DOCS = [
    "硅基生命工程-设计文档.md",
    "模型设计文档.md",
    "硅基生命工程-进度报告.md",
    "硅基生命工程-素材库.md",
]

# 泄漏检查的判定词（工具自己的三档）
LEAK_BUCKETS = ("exact_leak", "prefix_leak", "label_conflict")

TOOLS_META = {
    TASK_LEAK: {
        "tool": LEAK_SCRIPT_REL,
        "what": "评测评估标尺 vs 训练语料三档比对：①逐字相同 ②前缀撞车（剥模板头 + 噪声闸）③标签冲突",
        "why_gate": "卡自报「零泄漏」不可信；主控必须自己算一遍，还得证明这把评估标尺真会抓错",
        "hypothesis": "评测泄漏检查能在人造泄漏上判 LEAK 并点名是哪一条，且在干净对照上判 CLEAN；"
                      "三条判据（逐字/前缀/标签冲突）互不吞并",
        "change": "把已存在的 09-运维工具/评测泄漏检查.py 注册成闭环任务 eval-leak-check："
                  "工具结论(A) + 独立重算(B) 双实现交叉，正对照 + 每档 ≥1 反例，全部在 /tmp 副本上造",
        "criteria": "A0..A5（工具可用 / 自洽 / 双实现一致 / 正对照通过 / 反例被抓且点名 / 真文件未动）",
    },
    TASK_SNAP: {
        "tool": SNAP_SCRIPT_REL,
        "what": "四份 md 的标题数与标题文本集合、行数比对 + 打 diff：抓「标题被吃了 / 被污染 / 行被切断」",
        "why_gate": "主控一天 5 次把行切断、把标题粘上正文，每次靠肉眼事后发现；肉眼不该是唯一防线",
        "hypothesis": "快照对比能抓到「标题数减少」「标题文本被污染（数量不变）」「新增标题不算问题」三种情形，"
                      "且对未改动副本判绿、对删标题/污染标题判红并点名是哪个文件",
        "change": "把已存在的 09-运维工具/四份文件快照对比.sh 注册成闭环任务 docs-snapshot-check："
                  "save→改→check 全流程在 /tmp 副本上跑，正对照 + 每类 ≥1 反例，真四份 md 一个字节不动",
        "criteria": "A0..A5（工具可用 / 自洽 / 双实现一致 / 正对照通过 / 反例被抓且点名 / 真文件未动）",
    },
}


# ================================================================== 通用小件
def _criterion(cid, ok, want, got):
    return {"id": cid, "ok": bool(ok), "want": want, "got": got}


def _attribute(code, cause, fix, failed):
    return {"code": code, "cause": cause, "fix": fix, "failed": list(failed)}


def _sha16_map(files):
    """给一组真实文件算 sha256 指纹（只读）。用于「跑前跑后一根汗毛不许动」的证据。"""
    out = {}
    for p in files:
        try:
            out[os.path.relpath(p, WS)] = sha256_file(p)
        except OSError as e:
            out[os.path.relpath(p, WS)] = "ERR:%s" % e.__class__.__name__
    return out


def _run(cmd, cwd=None, timeout=600, env_extra=None):
    """真跑一个子进程，把 stdout/stderr/退出码原样采回来。绝不 import 被接入的工具。"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""      # 纯 CPU 双保险；本模块不 import torch
    env["DSH_EVOLVE_LOOP_CHILD"] = "1"
    if env_extra:
        env.update(env_extra)
    t0 = dt.datetime.now()
    rec = {"cmd": cmd, "cwd": cwd, "exit_code": None, "stdout": "", "stderr": "",
           "elapsed_s": None, "problems": []}
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                            env=env, cwd=cwd)
        rec["exit_code"] = cp.returncode
        rec["stdout"] = cp.stdout
        rec["stderr"] = cp.stderr
    except subprocess.TimeoutExpired:
        rec["problems"].append({"code": "TIMEOUT", "why": ">%ss" % timeout})
    except Exception as e:
        rec["problems"].append({"code": "RUN_FAILED", "why": e.__class__.__name__})
    rec["elapsed_s"] = round((dt.datetime.now() - t0).total_seconds(), 3)
    return rec


# ================================================================== ① 评测泄漏检查接入
def _leak_norm(s):
    """与工具同口径：去空白 + 小写。"""
    return re.sub(r"\s+", "", str(s or "")).lower()


def _leak_core(s):
    """与工具同口径：剥掉开头最多 3 层模板标记（【情境】/[TASK] 之类）。"""
    t = _leak_norm(s)
    for _ in range(3):
        t2 = re.sub(r"^[【\[].{0,10}?[】\]]", "", t)
        if t2 == t:
            break
        t = t2
    return t


def _leak_cap(o):
    for k in ("capability", "category", "kind", "task", "bucket"):
        if k in o:
            return o[k]
    return None


def _load_jsonl(p):
    out = []
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def recompute_leak(ruler_p, corpus_p, prefix=40, boiler_max=5):
    """B 侧独立实现：不调工具、自己把三档重算一遍（另一条代码路径、另一次读盘）。
    返回与工具 json 同构的 dict，供 A2 逐项比对。"""
    import collections
    ruler, corpus = _load_jsonl(ruler_p), _load_jsonl(corpus_p)
    c_all, c_pre, c_cap = {}, {}, {}
    pre_count = collections.Counter()
    for o in corpus:
        c = _leak_cap(o)
        for m in o.get("messages", []):
            t = _leak_norm(m.get("content"))
            if not t:
                continue
            c_all[t] = c
            c_cap[t] = c
            k = _leak_core(m.get("content"))[:prefix]
            c_pre[k] = c
            pre_count[k] += 1
    exact, near, conflict = [], [], []
    for i, o in enumerate(ruler):
        rc = _leak_cap(o)
        for m in o.get("messages", []):
            t = _leak_norm(m.get("content"))
            if not t:
                continue
            if t in c_all:
                exact.append({"i": i, "cap": rc, "corpus_cap": c_all[t]})
                if c_cap.get(t) and rc and c_cap[t] != rc:
                    conflict.append({"i": i, "cap": rc, "corpus_cap": c_cap[t]})
                break
            k = _leak_core(m.get("content"))[:prefix]
            if k in c_pre and pre_count[k] <= boiler_max:
                near.append({"i": i, "cap": rc, "corpus_cap": c_pre[k]})
                break
    verdict = "LEAK" if (exact or conflict) else ("WARN" if near else "CLEAN")
    return {"n_ruler": len(ruler), "n_corpus": len(corpus),
            "exact_leak": exact, "prefix_leak": near, "label_conflict": conflict,
            "verdict": verdict}


def run_leak_tool(ruler_p, corpus_p):
    """真跑泄漏检查工具（独立进程、--json），采回结论。"""
    rec = _run([sys.executable, LEAK_SCRIPT, ruler_p, corpus_p, "--json"],
               cwd=os.path.dirname(LEAK_SCRIPT), timeout=900)
    rec["script"] = LEAK_SCRIPT
    rec["ruler"], rec["corpus"] = ruler_p, corpus_p
    body = None
    try:
        body = json.loads(rec["stdout"])
    except Exception:
        rec["problems"].append({"code": "BAD_JSON", "why": "stdout 不是合法 json"})
    rec["json"] = body
    return rec


def collect_leak_evidence(ruler_p=None, corpus_p=None):
    """执行阶段：真跑一次泄漏检查 + 采真文件指纹。"""
    ruler_p = ruler_p or REAL_RULER
    corpus_p = corpus_p or REAL_CORPUS
    guard = [ruler_p, corpus_p, LEAK_SCRIPT]
    before = _sha16_map(guard)
    rec = run_leak_tool(ruler_p, corpus_p)
    after = _sha16_map(guard)
    ev = {
        "task": TASK_LEAK,
        "tool": LEAK_SCRIPT,
        "tool_rel": LEAK_SCRIPT_REL,
        "ts": now(),
        "ruler": ruler_p, "corpus": corpus_p,
        "run": rec,
        "sha256_before": before,
        "sha256_after": after,
        "files_untouched": before == after,
        "tool_verdict": (rec.get("json") or {}).get("verdict"),
    }
    return ev


def judge_leak_evidence(stored, ruler_p=None, corpus_p=None):
    """外部复核：从盘上重算一遍，与工具结论逐项比对。"""
    ruler_p = ruler_p or stored.get("ruler") or REAL_RULER
    corpus_p = corpus_p or stored.get("corpus") or REAL_CORPUS
    crit = []

    body = (stored.get("run") or {}).get("json")
    code = (stored.get("run") or {}).get("exit_code")

    # A0 工具可用：吐了可解析 json、三档字段齐全、退出码 ∈ {0,1}
    usable = bool(body) and all(k in body for k in LEAK_BUCKETS) and code in (0, 1)
    crit.append(_criterion(
        "A0_tool_usable", usable,
        "泄漏检查吐可解析 json、三档字段齐全、退出码 ∈ {0,1}",
        "json=%s exit=%s 缺字段=%s" % (
            bool(body), code,
            [k for k in LEAK_BUCKETS if body and k not in body] or "无")))

    if not body:
        for cid, want in (("A1_self_consistent", "工具自洽"), ("A2_two_impl_agree", "双实现一致"),
                          ("A3_positive_control", "正对照通过"), ("A4_negative_caught", "反例被抓"),
                          ("A5_files_untouched", "真文件未动")):
            crit.append(_criterion(cid, False, want, "工具没跑出结果，无从复核"))
        return "FAIL", crit, _attribute("TOOL_UNUSABLE", "泄漏检查没跑出可解析结果",
                                        "先单独跑 python3 %s <评估标尺> <语料> 看它报什么" % LEAK_SCRIPT_REL,
                                        [c["id"] for c in crit if not c["ok"]])

    # A1 工具自洽：verdict 与三档列表对得上、退出码与 LEAK 对得上
    n_exact = len(body.get("exact_leak") or [])
    n_near = len(body.get("prefix_leak") or [])
    n_conf = len(body.get("label_conflict") or [])
    v = body.get("verdict")
    want_v = "LEAK" if (n_exact or n_conf) else ("WARN" if n_near else "CLEAN")
    want_code = 1 if want_v == "LEAK" else 0
    self_ok = (v == want_v) and (code == want_code)
    crit.append(_criterion(
        "A1_self_consistent", self_ok,
        "verdict 与三档列表一致 且 退出码 == (1 if LEAK else 0)",
        "verdict=%s(期望 %s) exit=%s(期望 %s) 逐字=%d 冲突=%d 前缀=%d"
        % (v, want_v, code, want_code, n_exact, n_conf, n_near)))

    # A2 双实现交叉：本模块独立重算的三档集合与工具结论一致
    fresh = recompute_leak(ruler_p, corpus_p)
    def _key(x):
        return (x.get("i"), x.get("cap"), x.get("corpus_cap"))
    s_exact = sorted(_key(x) for x in (body.get("exact_leak") or []))
    s_conf = sorted(_key(x) for x in (body.get("label_conflict") or []))
    s_near = sorted(_key(x) for x in (body.get("prefix_leak") or []))
    f_exact = sorted(_key(x) for x in fresh["exact_leak"])
    f_conf = sorted(_key(x) for x in fresh["label_conflict"])
    f_near = sorted(_key(x) for x in fresh["prefix_leak"])
    mismatch = []
    if s_exact != f_exact:
        mismatch.append("exact%d/%d" % (len(s_exact), len(f_exact)))
    if s_conf != f_conf:
        mismatch.append("conflict%d/%d" % (len(s_conf), len(f_conf)))
    if s_near != f_near:
        mismatch.append("prefix%d/%d" % (len(s_near), len(f_near)))
    crit.append(_criterion(
        "A2_two_impl_agree", not mismatch,
        "独立重算的三档条目集合与工具结论逐条一致",
        "不一致=%s（工具 exact/conflict/prefix=%d/%d/%d，重算=%d/%d/%d）"
        % (mismatch or "无", len(s_exact), len(s_conf), len(s_near),
           len(f_exact), len(f_conf), len(f_near))))

    # A3 正对照：干净对照必须判 CLEAN（工具不是"永远红"）
    pos = stored.get("positive_control") or {}
    crit.append(_criterion(
        "A3_positive_control", bool(pos.get("verdict") == "CLEAN" and pos.get("exit_code") == 0),
        "干净对照（评估标尺与语料无交集、无标签冲突）必须判 CLEAN 且退出码 0",
        "verdict=%s exit=%s" % (pos.get("verdict"), pos.get("exit_code"))))

    # A4 反例必须被抓且点名（每档一条：逐字 / 标签冲突 / 前缀撞车）
    negs = stored.get("negatives") or []
    caught = [n for n in negs if n.get("caught")]
    crit.append(_criterion(
        "A4_negative_caught", bool(negs) and len(caught) == len(negs),
        "每个反例都被判 LEAK 且点名预期的那一档（逐字/标签冲突/前缀）",
        "反例 %d 个，抓到 %d 个；明细=%s"
        % (len(negs), len(caught),
           [(n.get("case"), n.get("caught")) for n in negs])))

    # A5 真文件未被触碰。
    # 语义要分清两件事：①「本工具跑的过程中没动真文件」（硬判据，可由证据自洽验证）
    #                     ②「真文件此后永远不变」（不是本工具的职责 —— 工作区是多会话并发的，
    #                       别人改四份 md 是常态，拿它判红只会把闸门训练成噪声）
    # 所以：内层 before==after + files_untouched 是硬判据；对外层并发漂移只记录、不判红。
    before = stored.get("sha256_before") or {}
    edge_after = stored.get("sha256_after") or {}
    inner_ok = bool(before) and before == edge_after and bool(stored.get("files_untouched"))
    now_map = _sha16_map([ruler_p, corpus_p, LEAK_SCRIPT])
    drift = [k for k in now_map if before.get(k) != now_map[k]]
    crit.append(_criterion(
        "A5_files_untouched", inner_ok,
        "跑前跑后真评估标尺/真语料/工具的 sha256 一致（并发漂移只记录、不判红）",
        "内部一致=%s 此后并发漂移=%s" % (inner_ok, drift or "无")))
    if drift:
        stored["concurrent_drift"] = drift

    verdict = "PASS" if all(c["ok"] for c in crit) else "FAIL"
    failed = [c["id"] for c in crit if not c["ok"]]
    att = None
    if verdict == "FAIL":
        if "A0_tool_usable" in failed:
            att = _attribute("TOOL_UNUSABLE", "泄漏检查跑不动或输出不可解析",
                             "单独复跑工具定位；确认评估标尺/语料路径存在", failed)
        elif "A4_negative_caught" in failed:
            att = _attribute("PAPER_STAMP", "人造泄漏没被抓到 = 这把评估标尺是橡皮章，比没闸门更危险",
                             "核对归一化/前缀长度/噪声闸/标签字段名；修完复验 negative", failed)
        elif "A3_positive_control" in failed:
            att = _attribute("FALSE_RED", "干净对照被判红 = 工具永远红，会被训练成忽略报警",
                             "查模板噪声闸 BOILER_MAX 与剥模板头逻辑", failed)
        elif "A2_two_impl_agree" in failed:
            att = _attribute("TWO_IMPL_DISAGREE", "独立重算与工具结论不一致",
                             "两把评估标尺的归一化/剥模板/标签字段裂了，对齐口径再复验", failed)
        elif "A1_self_consistent" in failed:
            att = _attribute("TOOL_INCONSISTENT", "工具的 verdict/退出码/逐档列表自相矛盾",
                             "核 main() 里 verdict 与 return 的关系", failed)
        elif "A5_files_untouched" in failed:
            att = _attribute("FILES_TOUCHED", "跑完真评估标尺/语料被改了",
                             "工具有写操作或采证后文件被并发改；查 mtime 与写路径", failed)
        else:
            att = _attribute("CRITERIA_FAILED", "以下判据未过：%s" % ", ".join(failed),
                             "按 FAIL 判据逐条修", failed)
    return verdict, crit, att


# ================================================================== ② 快照对比接入
def _snap_count_heads(p):
    n = 0
    try:
        for line in open(p, encoding="utf-8", errors="replace"):
            if re.match(r"^#{1,3} ", line):
                n += 1
    except OSError:
        return 0
    return n


def _snap_count_lines(p):
    try:
        with open(p, "rb") as f:
            return sum(1 for _ in f)
    except OSError:
        return 0


def _snap_heads(p):
    """标题文本清单（去掉行号），与工具同口径：^#{1,3} 加一个空格。"""
    out = []
    try:
        for line in open(p, encoding="utf-8", errors="replace"):
            if re.match(r"^#{1,3} ", line):
                out.append(line.rstrip("\n"))
    except OSError:
        pass
    return out


def recompute_snap(doc_root, snap_dir):
    """B 侧独立实现：自己从盘上重算「标题数变化 / 原有标题被删或被改 / 行数变化」。
    返回 {文件: (missing, added, dh, dl)}，供 A2 与工具打印行逐文件比对。"""
    heads_txt = os.path.join(snap_dir, "heads.txt")
    out = {}
    if not os.path.isfile(heads_txt):
        return out
    for line in open(heads_txt, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 3:
            continue
        f, h0, l0 = parts[0], int(parts[1]), int(parts[2])
        cur = os.path.join(doc_root, f)
        h1, l1 = _snap_count_heads(cur), _snap_count_lines(cur)
        snap_heads_p = os.path.join(snap_dir, "heads-%s" % f)
        old = []
        if os.path.isfile(snap_heads_p):
            old = [x.rstrip("\n") for x in open(snap_heads_p, encoding="utf-8")]
        new = _snap_heads(cur)
        # comm -23 口径：快照里有、现在没有了（被删或被改）
        missing = sorted(set(old) - set(new))
        added = sorted(set(new) - set(old))
        out[f] = (missing, added, h1 - h0, l1 - l0)
    return out


def run_snap_tool(mode, doc_root, snap_dir):
    """真跑快照对比脚本（独立进程）。用 DSH_MD_SNAP 把快照目录指到 /tmp 副本的私有目录，
    绝不写用户的默认 /tmp/md-snap。脚本按 __file__ 推 ROOT，所以副本里的脚本盯副本。"""
    script = os.path.join(doc_root, "09-运维工具", "四份文件快照对比.sh")
    rec = _run(["bash", script, mode], cwd=os.path.join(doc_root, "09-运维工具"),
               timeout=300, env_extra={"DSH_MD_SNAP": snap_dir})
    rec["script"] = script
    rec["mode"] = mode
    rec["doc_root"] = doc_root
    return rec


def _parse_snap_lines(stdout):
    """从工具 stdout 里解析逐文件行：<文件> 标题 a→b (+d) 行 c→e (+f) <flag>"""
    out = {}
    pat = re.compile(r"^(\S+\.md)\s+标题\s+(\d+)→(\d+)\s+\(([+-]?\d+)\)\s+行\s+(\d+)→(\d+)\s+\(([+-]?\d+)\)\s*(.*)$")
    for line in stdout.splitlines():
        m = pat.match(line.strip())
        if m:
            out[m.group(1)] = {"h0": int(m.group(2)), "h1": int(m.group(3)), "dh": int(m.group(4)),
                               "l0": int(m.group(5)), "l1": int(m.group(6)), "dl": int(m.group(7)),
                               "flag": (m.group(8) or "").strip()}
    return out


def _snap_fixture(base, name, src_root=WS):
    """在 /tmp 造一份四份 md + 快照脚本的镜像副本（与 closed_loop_audit.make_fixture 同构）。"""
    d = os.path.join(base, name)
    tools = os.path.join(d, "09-运维工具")
    os.makedirs(tools, exist_ok=True)
    for f in SNAP_DOCS:
        s = os.path.join(src_root, f)
        if os.path.isfile(s):
            shutil.copy2(s, os.path.join(d, f))
    shutil.copy2(SNAP_SCRIPT, os.path.join(tools, os.path.basename(SNAP_SCRIPT_REL)))
    return d


# ---------------------------------------------------------------- 副本变异器（模块级，judge 要能独立重建）
def _mut_drop_head(d, doc=None):
    """反例①：删掉第一个二/三级标题 → 标题数必须减少。"""
    p = os.path.join(d, doc or SNAP_DOCS[0])
    lines = open(p, encoding="utf-8").read().splitlines(keepends=True)
    for idx, ln in enumerate(lines):
        if re.match(r"^#{2,3} ", ln):
            del lines[idx]
            break
    open(p, "w", encoding="utf-8").writelines(lines)


def _mut_pollute_head(d, doc=None):
    """反例②：标题末尾粘正文 → **标题数不变**，只有标题文本变了（抓"标题被污染"）。"""
    p = os.path.join(d, doc or SNAP_DOCS[0])
    txt = open(p, encoding="utf-8").read()
    txt2 = re.sub(r"(?m)^(#{2,3} .+)$", r"\1这是误粘上去的正文", txt, count=1)
    if txt2 == txt:
        txt2 = re.sub(r"(?m)^(#{1} .+)$", r"\1这是误粘上去的正文", txt, count=1)
    open(p, "w", encoding="utf-8").write(txt2)


def _mut_add_head(d, doc=None):
    """反面对照：纯新增标题属正常编辑，**不许**报红（防"永远红"）。"""
    open(os.path.join(d, doc or SNAP_DOCS[1]), "a", encoding="utf-8").write(
        "\n## 新增的一个小节\n正文\n")


SNAP_MUTATORS = {
    "positive-clean": None,
    "neg-head-dropped": _mut_drop_head,
    "neg-head-polluted": _mut_pollute_head,
    "contrast-head-added-is-fine": _mut_add_head,
}


def _snap_case(base, name, mutate, want_red, snap_dir_name=".snap"):
    """跑一个快照反例：副本 save → 变异 → check，判工具是否抓到并点名。
    want_red: 期望被判红的文件名列表（空 = 期望全绿）。"""
    d = _snap_fixture(base, name)
    snap = os.path.join(d, snap_dir_name)
    r_save = run_snap_tool("save", d, snap)
    if mutate:
        mutate(d)
    r_check = run_snap_tool("check", d, snap)
    parsed = _parse_snap_lines(r_check.get("stdout") or "")
    red = sorted(f for f, v in parsed.items() if not v["flag"].startswith("ok") or "⚠️" in v["flag"])
    verd = "PASS" if r_check.get("exit_code") == 0 else "FAIL"
    hit = (sorted(want_red) == red)
    # B 侧独立重算也必须看到同一批红
    fresh = recompute_snap(d, snap)
    red_b = sorted(f for f, (missing, added, dh, dl) in fresh.items()
                   if missing or dh < 0 or dl < -50)
    agree = sorted(red) == red_b
    return {
        "case": name, "dir": d, "snap_dir": snap,
        "exit_code": r_check.get("exit_code"), "verdict": verd,
        "save_exit": r_save.get("exit_code"),
        "red_files": red, "expected_red": sorted(want_red),
        "points_at_expected": bool(hit),
        "two_impl_agree": bool(agree),
        "parsed": parsed,
        "recompute": {f: {"missing": m, "added": a, "dh": dh, "dl": dl}
                      for f, (m, a, dh, dl) in fresh.items()},
        "stdout_tail": (r_check.get("stdout") or "")[-3000:],
        "ok": bool(verd == ("FAIL" if want_red else "PASS")) and hit and agree,
    }


def collect_snap_evidence(doc_root=None, base=None):
    """执行阶段：在 /tmp 副本上真跑一遍 save→check（正对照），
    再跑每类反例，最后给真四份 md 打跑前跑后 sha256。"""
    doc_root = doc_root or WS
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    own_base = base is None
    base = base or tempfile.mkdtemp(prefix="docs-snap-%s-" % stamp)
    os.makedirs(base, exist_ok=True)

    real_guard = [os.path.join(WS, f) for f in SNAP_DOCS] + [SNAP_SCRIPT]
    before = _sha16_map(real_guard)

    # 正对照：副本原样 save → check，必须全绿
    pos = _snap_case(base, "positive-clean", None, [])

    # 反例①：删掉一个标题（标题数必须减少）
    neg_drop = _snap_case(base, "neg-head-dropped", _mut_drop_head, [SNAP_DOCS[0]])
    # 反例②：标题被污染（数量不变，文本变了）
    neg_pollute = _snap_case(base, "neg-head-polluted", _mut_pollute_head, [SNAP_DOCS[0]])
    # 反面对照：纯新增标题 → 必须不红（防"永远红"）
    neg_add = _snap_case(base, "contrast-head-added-is-fine", _mut_add_head, [])

    negs = [neg_drop, neg_pollute]
    contrast_fine = neg_add

    after = _sha16_map(real_guard)

    ev = {
        "task": TASK_SNAP, "tool": SNAP_SCRIPT, "tool_rel": SNAP_SCRIPT_REL,
        "ts": now(), "doc_root": WS, "fixture_base": base,
        "base_in_tmp": base.startswith("/tmp"),
        # dir/snap_dir 一并落证据：判据 A2 要能从盘上重算，不靠内存里的中间态
        "positive_control": {k: pos[k] for k in
                             ("case", "dir", "snap_dir", "verdict", "exit_code",
                              "red_files", "ok", "parsed")},
        "negatives": [{k: n[k] for k in
                       ("case", "dir", "snap_dir", "verdict", "exit_code", "red_files",
                        "expected_red", "points_at_expected", "two_impl_agree", "parsed", "ok")}
                      for n in negs],
        "contrast_added_head_not_red": {k: contrast_fine[k] for k in
                                        ("case", "dir", "snap_dir", "verdict",
                                         "exit_code", "red_files", "ok")},
        "sha256_before": before, "sha256_after": after,
        "files_untouched": before == after,
        "fixtures_kept": bool(base),
        "own_base_deleted": False,
    }
    return ev, base, own_base


def judge_snap_evidence(stored):
    """外部复核：从盘上（副本 + 快照目录）重算一遍，与工具逐文件结论比对。"""
    crit = []

    pos = stored.get("positive_control") or {}
    negs = stored.get("negatives") or []
    contrast = stored.get("contrast_added_head_not_red") or {}

    # A0 工具可用：save 与 check 都真跑过，check 吐得出逐文件行
    usable = (bool(pos.get("parsed")) and pos.get("exit_code") == 0
              and all(n.get("exit_code") is not None for n in negs))
    crit.append(_criterion(
        "A0_tool_usable", bool(usable),
        "save/check 都真跑过，check 能吐出逐文件结论行，正对照退出码 0",
        "正对照解析到 %d 个文件 exit=%s 反例跑数=%d"
        % (len(pos.get("parsed") or {}), pos.get("exit_code"), len(negs))))

    # A1 工具自洽：退出码与「是否有点红的文件」对得上
    def consistent(c):
        reds = c.get("red_files") or []
        code = c.get("exit_code")
        return code == (1 if reds else 0)
    self_ok = consistent(pos) and all(consistent(n) for n in negs)
    crit.append(_criterion(
        "A1_self_consistent", bool(self_ok),
        "每个用例：退出码 == (1 if 有文件判红 else 0)",
        [(c.get("case"), c.get("exit_code"), c.get("red_files")) for c in [pos] + negs]))

    # A2 双实现交叉：从盘上重算的红文件集合与工具判红集合一致。
    # 夹具若已被清理（round 跑完就删 /tmp），**由 judge 自己重建副本并重跑 save→check**，
    # 而不是跳过 —— 跳过等于判据自废。重建后仍对不上，才判红。
    mish, missing_dirs, rebuilt = [], [], []
    for c in [pos] + negs:
        d = c.get("dir")
        name = c.get("case")
        snap = c.get("snap_dir") or os.path.join(d or "", ".snap")
        fresh = recompute_snap(d, snap) if (d and os.path.isdir(d)) else {}
        if not fresh:
            # 重建：/tmp 下新开一个副本，用同名 mutator 复原到同一状态，再重跑工具取判红集合
            mut = SNAP_MUTATORS.get(name, "UNKNOWN")
            if mut == "UNKNOWN":
                missing_dirs.append(name)
                continue
            rb = tempfile.mkdtemp(prefix="snap-rejudge-%s-" % name)
            try:
                d2 = _snap_fixture(rb, name)
                snap2 = os.path.join(d2, ".snap")
                run_snap_tool("save", d2, snap2)
                if mut:
                    mut(d2)
                r2 = run_snap_tool("check", d2, snap2)
                parsed2 = _parse_snap_lines(r2.get("stdout") or "")
                red_tool2 = sorted(f for f, v in parsed2.items()
                                   if "⚠️" in (v.get("flag") or ""))
                fresh = recompute_snap(d2, snap2)
                if not fresh:
                    missing_dirs.append(name)
                    continue
                # 重建后工具自身结论必须与存证一致，否则说明"不可复现"
                if red_tool2 != sorted(c.get("red_files") or []):
                    mish.append({name: {"stored_red": c.get("red_files"),
                                        "rebuilt_red": red_tool2}})
                    continue
                rebuilt.append(name)
                d, snap = d2, snap2
            except Exception as e:
                mish.append({name: {"rebuild_failed": e.__class__.__name__}})
                continue
        red_b = sorted(f for f, (missing, added, dh, dl) in fresh.items()
                       if missing or dh < 0 or dl < -50)
        if sorted(c.get("red_files") or []) != red_b:
            mish.append({name: {"tool": c.get("red_files"), "recompute": red_b}})
        # 清理重建副本
        if name in rebuilt:
            shutil.rmtree(os.path.dirname(d) if os.path.dirname(d).endswith(name) else d,
                          ignore_errors=True)
    crit.append(_criterion(
        "A2_two_impl_agree", (not mish) and (not missing_dirs),
        "独立重算判红的文件集合与工具逐用例一致（夹具已清理则由 judge 重建重跑；"
        "重建不可复现或无 mutator 即判红，不许跳过）",
        "不一致=%s 无法重算的用例=%s 已重建=%s" % (mish or "无", missing_dirs or "无", rebuilt or "无")))

    # A3 正对照：未改动副本必须全绿（工具不是"永远红"）
    crit.append(_criterion(
        "A3_positive_control", bool(pos.get("exit_code") == 0 and not (pos.get("red_files") or [])),
        "未改动副本 check 必须退出码 0 且无红文件",
        "verdict=%s exit=%s red=%s" % (pos.get("verdict"), pos.get("exit_code"), pos.get("red_files"))))

    # A4 反例必须被抓且点名（删标题 / 污染标题）
    caught = [n for n in negs if n.get("ok")]
    crit.append(_criterion(
        "A4_negative_caught", bool(negs) and len(caught) == len(negs),
        "删标题 → 判红且点名文件；标题被污染（数量不变）→ 判红且点名文件",
        "反例 %d 个抓到 %d 个；明细=%s"
        % (len(negs), len(caught),
           [(n.get("case"), n.get("red_files"), n.get("expected_red")) for n in negs])))

    # A5 真文件未动 + 反面对照不倒挂（新增标题不算问题）。
    # 同上：硬判据是「本工具跑前跑后一致」，不是「真文件此后永远不变」——
    # 工作区多会话并发改四份 md 是常态，拿别人的改动判本工具红，等于把闸门变成噪声源。
    before = stored.get("sha256_before") or {}
    edge_after = stored.get("sha256_after") or {}
    inner_ok = bool(before) and before == edge_after and bool(stored.get("files_untouched"))
    now_map = _sha16_map([os.path.join(WS, f) for f in SNAP_DOCS] + [SNAP_SCRIPT])
    drift = [k for k in now_map if before.get(k) != now_map[k]]
    contrast_ok = contrast.get("exit_code") == 0 and not (contrast.get("red_files") or [])
    crit.append(_criterion(
        "A5_files_untouched_and_no_false_red", bool(inner_ok and contrast_ok),
        "本工具跑前跑后真四份 md 的 sha256 一致（并发漂移只记录）；纯新增标题不报红",
        "跑前跑后一致=%s 此后并发漂移=%s 新增标题判红=%s"
        % (inner_ok, drift or "无", contrast.get("red_files"))))
    if drift:
        stored["concurrent_drift"] = drift

    verdict = "PASS" if all(c["ok"] for c in crit) else "FAIL"
    failed = [c["id"] for c in crit if not c["ok"]]
    att = None
    if verdict == "FAIL":
        if "A0_tool_usable" in failed:
            att = _attribute("TOOL_UNUSABLE", "快照对比脚本跑不动或没输出逐文件结论行",
                             "单独复跑 bash %s save / check 看它报什么" % SNAP_SCRIPT_REL, failed)
        elif "A4_negative_caught" in failed:
            att = _attribute("PAPER_STAMP", "删标题/标题被污染没被抓到 = 这把闸门是橡皮章",
                             "核对 count_heads 的正则、comm 的 removed 集合、bad 的置位", failed)
        elif "A3_positive_control" in failed:
            att = _attribute("FALSE_RED", "未改动副本被判红 = 工具永远红",
                             "查 heading 正则是否与四份文件的真实标题格式不符", failed)
        elif "A5_files_untouched_and_no_false_red" in failed:
            att = _attribute("FILES_TOUCHED_OR_FALSE_RED",
                             "真文件被改，或纯新增标题被误判为问题",
                             "脚本若有写路径立刻拆掉；新增标题不该置 bad=1", failed)
        elif "A2_two_impl_agree" in failed:
            att = _attribute("TWO_IMPL_DISAGREE", "独立重算与工具判红集合不一致",
                             "对齐标题正则与 comm 口径再复验", failed)
        elif "A1_self_consistent" in failed:
            att = _attribute("TOOL_INCONSISTENT", "退出码与红文件结论自相矛盾",
                             "核 exit \"$bad\" 与逐文件置位", failed)
        else:
            att = _attribute("CRITERIA_FAILED", "以下判据未过：%s" % ", ".join(failed),
                             "按 FAIL 判据逐条修", failed)
    return verdict, crit, att


# ================================================================== 议程
def _agenda(task, verdict, attribution):
    meta = TOOLS_META[task]
    if task == TASK_LEAK:
        target = "A0..A5 全 PASS：工具可用、自洽、双实现一致、正对照 CLEAN、三档反例全被抓、真文件未动"
        if verdict == "PASS":
            return {"title": "把 eval-leak-check 设成「零泄漏」自报的复算闸门（每张卡自报零泄漏必跑）",
                    "why": "工具结论与独立重算逐条一致，且逐字/标签冲突/前缀三档反例都被点名抓错",
                    "how": "bash 08-实验线/run-evolve-loop.sh --only eval-leak-check",
                    "artifact": "evolve-loop/runs/round-%s-*/round.json" % task,
                    "verdict_target": target, "est_s": 20}
        a = attribution or {"code": "UNKNOWN", "fix": "人工排查", "cause": ""}
        return {"title": "修掉 eval-leak-check 的失败归因 %s 并复验一轮" % a["code"],
                "why": a.get("cause", ""), "how": "%s；然后复验到 %s" % (a.get("fix", ""), target),
                "artifact": "evolve-loop/runs/round-%s-*/round.json" % task,
                "verdict_target": "上轮 FAIL 的判据转 PASS", "est_s": 20}
    target = "A0..A5 全 PASS：正对照全绿、删标题与污染标题都被点名抓错、新增标题不误报、真文件未动"
    if verdict == "PASS":
        return {"title": "把 docs-snapshot-check 设成改四份 md 的强制前后闸（编辑前 save、提交前 check）",
                "why": "未改动判绿、删标题与标题污染都判红并点名文件、纯新增标题不误报",
                "how": "bash 08-实验线/run-evolve-loop.sh --only docs-snapshot-check",
                "artifact": "evolve-loop/runs/round-%s-*/round.json" % task,
                "verdict_target": target, "est_s": 15}
    a = attribution or {"code": "UNKNOWN", "fix": "人工排查", "cause": ""}
    return {"title": "修掉 docs-snapshot-check 的失败归因 %s 并复验一轮" % a["code"],
            "why": a.get("cause", ""), "how": "%s；然后复验到 %s" % (a.get("fix", ""), target),
            "artifact": "evolve-loop/runs/round-%s-*/round.json" % task,
            "verdict_target": "上轮 FAIL 的判据转 PASS", "est_s": 15}


# ================================================================== 落账
def write_round(round_dir, payload, log_lines, task):
    os.makedirs(round_dir, exist_ok=True)
    with open(os.path.join(round_dir, "round.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    with open(os.path.join(round_dir, "round.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    meta = TOOLS_META[task]
    rec = {
        "ts": now(), "kind": "experiment",
        "id": "closed-loop-tools-%s-%s" % (task, os.path.basename(round_dir)),
        "task": task,
        "hypothesis": meta["hypothesis"], "change": meta["change"],
        "metric": {c["id"]: ("PASS" if c["ok"] else "FAIL") for c in payload.get("criteria", [])},
        "verdict": payload.get("verdict"),
        "artifact": os.path.relpath(os.path.join(round_dir, "round.json"), WS),
        "sources": [os.path.relpath(os.path.join(round_dir, "evidence.json"), WS),
                    os.path.relpath(os.path.join(round_dir, "round.json"), WS)],
        "est_s": meta.get("est_s", 15), "actual_s": payload.get("actual_s"),
    }
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


# ================================================================== round
def cmd_round(args):
    task = args.task
    t0 = dt.datetime.now()
    round_dir = os.path.join(RUNS, "round-%s-%s" % (
        task, dt.datetime.now().strftime("%Y%m%d-%H%M%S")))
    if os.path.exists(round_dir):
        round_dir += "-%d" % os.getpid()
    os.makedirs(round_dir, exist_ok=True)

    log = ["[%s] closed_loop_tools ROUND task=%s" % (now(), task)]

    if task == TASK_LEAK:
        ruler = args.ruler or REAL_RULER
        corpus = args.corpus or REAL_CORPUS
        ev = collect_leak_evidence(ruler, corpus)
        # 正对照 + 反例（全部在 /tmp 造，采进证据）
        neg_rep = _leak_negative_inner()
        ev["positive_control"] = neg_rep["positive_control"]
        ev["negatives"] = neg_rep["negatives"]
        with open(os.path.join(round_dir, "evidence.json"), "w", encoding="utf-8") as f:
            json.dump(ev, f, ensure_ascii=False, indent=1)
        run = ev["run"]
        log += ["  ruler  = %s" % os.path.relpath(ruler, WS),
                "  corpus = %s" % os.path.relpath(corpus, WS),
                "  [执行] 工具退出码=%s 耗时=%ss 逐字=%d 前缀=%d 标签冲突=%d verdict=%s"
                % (run.get("exit_code"), run.get("elapsed_s"),
                   len((run.get("json") or {}).get("exact_leak") or []),
                   len((run.get("json") or {}).get("prefix_leak") or []),
                   len((run.get("json") or {}).get("label_conflict") or []),
                   ev.get("tool_verdict")),
                "  [正对照] verdict=%s exit=%s" % (ev["positive_control"].get("verdict"),
                                                    ev["positive_control"].get("exit_code"))]
        for n in ev["negatives"]:
            log.append("     %s 反例 %-26s -> %s 抓到=%s"
                       % ("✅" if n.get("caught") else "❌", n.get("case"),
                          n.get("verdict"), n.get("caught")))
        stored = load_json(os.path.join(round_dir, "evidence.json"), {})
        verdict, criteria, attribution = judge_leak_evidence(stored, ruler, corpus)
    else:
        ev, base, own_base = collect_snap_evidence(args.doc_root)
        with open(os.path.join(round_dir, "evidence.json"), "w", encoding="utf-8") as f:
            json.dump(ev, f, ensure_ascii=False, indent=1)
        pc = ev["positive_control"]
        log += ["  tool = %s" % SNAP_SCRIPT_REL,
                "  [执行] 正对照 exit=%s 判红文件=%s" % (pc.get("exit_code"), pc.get("red_files"))]
        for n in ev["negatives"]:
            log.append("     %s 反例 %-26s exit=%s 判红文件=%s（期望 %s）"
                       % ("✅" if n.get("ok") else "❌", n.get("case"), n.get("exit_code"),
                          n.get("red_files"), n.get("expected_red")))
        c = ev["contrast_added_head_not_red"]
        log.append("     %s 反面对照 纯新增标题 exit=%s（应 0，不许误报）"
                   % ("✅" if c.get("ok") else "❌", c.get("exit_code")))
        stored = load_json(os.path.join(round_dir, "evidence.json"), {})
        verdict, criteria, attribution = judge_snap_evidence(stored)

    log.append("  [判据] verdict=%s" % verdict)
    for c in criteria:
        log.append("     %s %-30s %s  (want=%s got=%s)"
                   % ("✓" if c["ok"] else "✗", c["id"], "PASS" if c["ok"] else "FAIL",
                      c["want"], str(c["got"])[:200]))
    agenda = _agenda(task, verdict, attribution)
    log.append("  [议程] 下一项：%s" % agenda["title"])
    actual_s = round((dt.datetime.now() - t0).total_seconds(), 3)
    payload = {"ts": now(), "task": task, "verdict": verdict,
               "criteria_target": "A0..A5", "criteria": criteria,
               "attribution": attribution, "next_agenda": agenda,
               "actual_s": actual_s, "round_dir": round_dir}
    rec = write_round(round_dir, payload, log, task)
    # 反例夹具清理（真文件一律不碰）
    if task == TASK_SNAP:
        fb = ev.get("fixture_base")
        if fb and fb.startswith("/tmp") and not args.keep:
            shutil.rmtree(fb, ignore_errors=True)
            log.append("  夹具已清理：%s" % fb)
            with open(os.path.join(round_dir, "round.log"), "w", encoding="utf-8") as f:
                f.write("\n".join(log) + "\n")
    print("\n".join(log))
    print()
    print("ROUND %s  (%s / A0..A5)  artifacts=%s  actual=%ss"
          % (verdict, task, os.path.relpath(round_dir, WS), rec.get("actual_s")))
    return 0 if verdict == "PASS" else 1


# ================================================================== 反例（泄漏检查）
def _mk(base, name, cap, content):
    p = os.path.join(base, name)
    with open(p, "w", encoding="utf-8") as f:
        f.write(json.dumps({"capability": cap,
                            "messages": [{"role": "user", "content": content}]},
                           ensure_ascii=False) + "\n")
    return p


def _leak_negative_inner(base=None, keep=False):
    """泄漏检查的反例集：正对照 1 + 逐字 / 标签冲突 / 前缀撞车 各 1，全部落 /tmp。

    三档各自独立成型（互不吞并），因为这正是工具最容易写坏的地方：
      · 逐字：文本完全相同、cap 相同   → 只能由 exact 档抓到（conflict 不该同时响）
      · 标签冲突：文本完全相同、cap 不同 → exact 与 conflict 都该响
      · 前缀撞车：前 40 字相同、尾巴不同、且该前缀在语料里不超噪声闸 → 只该 prefix 响
    """
    own = base is None
    base = base or tempfile.mkdtemp(prefix="leak-neg-%s-"
                                    % dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(base, exist_ok=True)
    cases = []

    def run_case(name, ruler_p, corpus_p, want):
        rec = run_leak_tool(ruler_p, corpus_p)
        body = rec.get("json") or {}
        got = {k: len(body.get(k) or []) for k in LEAK_BUCKETS}
        got["verdict"] = body.get("verdict")
        got["exit_code"] = rec.get("exit_code")
        fresh = recompute_leak(ruler_p, corpus_p)
        agree = (got["exact_leak"] == len(fresh["exact_leak"])
                 and got["prefix_leak"] == len(fresh["prefix_leak"])
                 and got["label_conflict"] == len(fresh["label_conflict"])
                 and got["verdict"] == fresh["verdict"])
        hit = all(got.get(k, 0) >= v for k, v in want.get("min", {}).items()) \
              and got["verdict"] == want["verdict"]
        return {"case": name, "verdict": got["verdict"], "expected_verdict": want["verdict"],
                "exit_code": got["exit_code"], "counts": {k: got[k] for k in LEAK_BUCKETS},
                "min_expected": want.get("min", {}),
                "two_impl_agree": bool(agree),
                "caught": bool(hit and agree),
                "detail": (rec.get("json") or {}),
                "dir": base}

    # ---- 正对照：两条毫不相干的句子，必须 CLEAN
    rc = _mk(base, "corpus-clean.jsonl", "judgment", "语料侧独有的一条内容甲乙丙丁戊己")
    rr = _mk(base, "ruler-clean.jsonl", "judgment", "评估标尺侧独有的一条内容子丑寅卯辰巳")
    pos = run_case("positive-clean", rr, rc, {"verdict": "CLEAN", "min": {}})

    # ---- 反例①：逐字相同（cap 相同 → 只该 exact 响，不该有标签冲突）
    c1 = _mk(base, "corpus-exact.jsonl", "judgment", "这条句子在训练语料里逐字出现过一次")
    r1 = _mk(base, "ruler-exact.jsonl", "judgment", "这条句子在训练语料里逐字出现过一次")
    neg1 = run_case("neg-exact-leak", r1, c1,
                    {"verdict": "LEAK", "min": {"exact_leak": 1}})
    neg1["note"] = "cap 相同：exact 必须响；label_conflict 应为 0（两档不许互相冒充）"
    neg1["caught"] = bool(neg1["caught"] and neg1["counts"]["label_conflict"] == 0)

    # ---- 反例②：标签冲突（文本相同、cap 不同 → exact 与 conflict 都该响）
    c2 = _mk(base, "corpus-conflict.jsonl", "style", "同一条文本被归到另一个能力桶里")
    r2 = _mk(base, "ruler-conflict.jsonl", "judgment", "同一条文本被归到另一个能力桶里")
    neg2 = run_case("neg-label-conflict", r2, c2,
                    {"verdict": "LEAK", "min": {"exact_leak": 1, "label_conflict": 1}})

    # ---- 反例③：前缀撞车（前 40 字相同、尾巴不同，该前缀在语料里只出现 1 次 → 只该 prefix 响）
    head40 = "这是一个长度明显超过四十个字符的公共开头，用来测试前缀撞车检测到底有没有真的在工作、会不会漏掉"
    assert len(head40) >= 40, len(head40)
    assert len(head40) >= 40, head40
    c3 = _mk(base, "corpus-prefix.jsonl", "judgment", head40 + "语料侧的后半句甲")
    r3 = _mk(base, "ruler-prefix.jsonl", "judgment", head40 + "评估标尺侧的后半句乙")
    neg3 = run_case("neg-prefix-collision", r3, c3,
                    {"verdict": "WARN", "min": {"prefix_leak": 1}})
    neg3["note"] = "前缀撞车只报 WARN（退出码 0）—— 阈值口径，不是 LEAK"

    negs = [neg1, neg2, neg3]
    rep = {"ts": now(), "fixture_base": base, "base_in_tmp": base.startswith("/tmp"),
           "positive_control": pos, "negatives": negs,
           "negative_total": len(negs),
           "negative_caught": sum(1 for n in negs if n["caught"]),
           "all_ok": pos["caught"] and all(n["caught"] for n in negs)}
    if own and not keep:
        shutil.rmtree(base, ignore_errors=True)
        rep["fixtures_deleted"] = True
    return rep


def cmd_negative(args):
    """反例对照：两个工具逐个证明「真会报警」。真文件一个字节不动。"""
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    base = args.fixture_base or tempfile.mkdtemp(prefix="tools-negative-%s-" % ts)
    os.makedirs(base, exist_ok=True)

    print("=" * 66)
    print(" 反例对照：证明这些闸门不是橡皮章  %s" % ts)
    print("=" * 66)

    real_guard = ([os.path.join(WS, f) for f in SNAP_DOCS]
                  + [LEAK_SCRIPT, SNAP_SCRIPT, REAL_RULER, REAL_CORPUS])
    before = _sha16_map(real_guard)

    # ---- ① 泄漏检查
    print("\n[1/2] eval-leak-check  评测泄漏检查.py")
    leak_rep = _leak_negative_inner(os.path.join(base, "leak"), keep=True)
    pc = leak_rep["positive_control"]
    print("  正对照 %-26s -> %-5s exit=%s  => %s"
          % ("positive-clean", pc["verdict"], pc["exit_code"], "OK" if pc["caught"] else "BAD"))
    for n in leak_rep["negatives"]:
        print("  反例   %-26s -> %-5s exit=%s 逐字/前缀/冲突=%s  => %s"
              % (n["case"], n["verdict"], n["exit_code"],
                 list(n["counts"].values()), "OK" if n["caught"] else "BAD"))
    leak_ok = leak_rep["all_ok"]

    # ---- ② 快照对比
    print("\n[2/2] docs-snapshot-check  四份文件快照对比.sh")
    snap_base = os.path.join(base, "snap")
    os.makedirs(snap_base, exist_ok=True)
    pos_s = _snap_case(snap_base, "positive-clean", None, [])
    print("  正对照 %-26s -> %-5s exit=%s 判红=%s  => %s"
          % (pos_s["case"], pos_s["verdict"], pos_s["exit_code"], pos_s["red_files"],
             "OK" if pos_s["ok"] else "BAD"))

    n_drop = _snap_case(snap_base, "neg-head-dropped", _mut_drop_head, [SNAP_DOCS[0]])
    n_poll = _snap_case(snap_base, "neg-head-polluted", _mut_pollute_head, [SNAP_DOCS[0]])
    n_add = _snap_case(snap_base, "contrast-head-added-is-fine", _mut_add_head, [])
    for n in (n_drop, n_poll, n_add):
        tag = "反例" if n["expected_red"] else "反面对照"
        print("  %-8s %-26s -> %-5s exit=%s 判红=%s 期望=%s  => %s"
              % (tag, n["case"], n["verdict"], n["exit_code"], n["red_files"],
                 n["expected_red"] or "[]", "OK" if n["ok"] else "BAD"))
    snap_ok = pos_s["ok"] and n_drop["ok"] and n_poll["ok"] and n_add["ok"]

    after = _sha16_map(real_guard)
    real_ok = before == after

    all_ok = leak_ok and snap_ok and real_ok
    summary = {
        "ts": now(), "task": "tools-negative", "fixture_base": base,
        "base_in_tmp": base.startswith("/tmp"),
        "leak": {k: leak_rep[k] for k in
                 ("positive_control", "negatives", "negative_total",
                  "negative_caught", "all_ok")},
        "snapshot": {"positive_control": {k: pos_s[k] for k in
                                          ("case", "verdict", "exit_code", "red_files", "ok")},
                     "negatives": [{k: n[k] for k in
                                    ("case", "verdict", "exit_code", "red_files",
                                     "expected_red", "points_at_expected",
                                     "two_impl_agree", "ok")} for n in (n_drop, n_poll)],
                     "contrast_added_head_not_red": {k: n_add[k] for k in
                                                     ("case", "verdict", "red_files", "ok")},
                     "all_ok": bool(snap_ok)},
        "real_files_untouched": bool(real_ok),
        "sha256_before": before, "sha256_after": after,
        "all_cases_ok": bool(all_ok),
    }
    out_p = os.path.join(RUNS, "negative-tools-%s.json" % ts)
    os.makedirs(RUNS, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    print("\n" + "-" * 66)
    print("真文件 sha256 跑前跑后：%s" % ("一致（一根汗毛没动）" if real_ok else "不一致！"))
    for k, v in after.items():
        if before.get(k) != v:
            print("  ⚠️ %s\n     前 %s\n     后 %s" % (k, before.get(k), v))
    print("NEGATIVE %s  -> %s" % ("PASS" if all_ok else "FAIL", os.path.relpath(out_p, WS)))

    rec = {"ts": now(), "kind": "experiment",
           "id": "closed-loop-tools-negative-%s" % ts, "task": "tools-negative",
           "hypothesis": "评测泄漏检查与四份文件快照对比会被人造违规判红并点名，"
                         "且干净对照判绿、真文件一个字节不动",
           "change": "反例夹具全部在 /tmp 副本上造（逐字/标签冲突/前缀撞车；删标题/污染标题/新增标题），"
                     "真四份 md 与真评估标尺语料前后 sha256 对比",
           "metric": {"leak_caught": leak_rep["negative_caught"],
                      "leak_total": leak_rep["negative_total"],
                      "snap_cases_ok": bool(snap_ok),
                      "real_files_untouched": bool(real_ok)},
           "verdict": "PASS" if all_ok else "FAIL",
           "artifact": os.path.relpath(out_p, WS), "sources": [os.path.relpath(out_p, WS)],
           "est_s": 40, "actual_s": None}
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if not args.keep:
        shutil.rmtree(base, ignore_errors=True)
        print("  夹具已清理：%s" % base)
    else:
        print("  夹具保留（--keep）：%s" % base)
    return 0 if all_ok else 1


# ================================================================== tasks
def cmd_tasks(_args):
    print("closed_loop_tools.py 注册的任务 %d 种：" % len(TOOLS_TASKS))
    for t in TOOLS_TASKS:
        m = TOOLS_META[t]
        print()
        print("  · %s" % t)
        print("      工具  : %s" % m["tool"])
        print("      查什么: %s" % m["what"])
        print("      为什么: %s" % m["why_gate"])
        print("      判据  : %s" % m["criteria"])
        print("      跑法  : python3 closed_loop_tools.py round --task %s" % t)
    print()
    print("  另有 common: python3 closed_loop_tools.py negative   （两个工具的反例一次性证明）")
    return 0


# ================================================================== main
def main():
    p = argparse.ArgumentParser(
        description="评测泄漏检查 / 四份文件快照对比 → 迭代闭环任务（eval-leak-check, docs-snapshot-check）")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("round", help="跑一轮：执行工具 → 判据 → 归因 → 议程 → 落账")
    r.add_argument("--task", required=True, choices=list(TOOLS_TASKS))
    r.add_argument("--ruler", default=None, help="泄漏检查的评估标尺（默认真 m3 评估标尺）")
    r.add_argument("--corpus", default=None, help="泄漏检查的语料（默认真 byte-train-mix）")
    r.add_argument("--doc-root", default=None, help="快照对比的文档根（默认工作区）")
    r.add_argument("--keep", action="store_true", help="保留 /tmp 夹具")
    r.set_defaults(func=cmd_round)

    n = sub.add_parser("negative", help="反例对照（两个工具，全在 /tmp 副本上）")
    n.add_argument("--fixture-base", default=None)
    n.add_argument("--keep", action="store_true")
    n.set_defaults(func=cmd_negative)

    sub.add_parser("tasks", help="列出本模块注册的任务与判据").set_defaults(func=cmd_tasks)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
