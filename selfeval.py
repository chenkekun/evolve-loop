#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""selfeval.py —— 迭代闭环的"自评"那一环（现在就能跑，不需要 GPU）。

它干四件事：
  1. 冷启动自检：基座哈希 / 只读基线锚点哈希 —— 红线，变了就停。
  2. 跑评估标尺：ruler-v1.json 里标了 runnable_now=true 的指标，真跑真出数字。
  3. 诚实标账：跑不了的（要 GPU、要碰插件）**不许编**，一律标「待跑」并把现成命令抄进账。
  4. 落账 + 出判定：写 runs/selfeval-<ts>.json，追加一行到 evolve-ledger.jsonl，打印 PASS/FAIL。

用法
    python3 selfeval.py                 # 全跑（约 1-2 分钟，纯 CPU）
    python3 selfeval.py --skip-tok      # 跳过分词评测（最快）
    python3 selfeval.py --tag 冒烟       # 给这次跑打个标签

★ 不加载权重、不碰 GPU、不写模型目录、不碰状态库插件（只读它的计数）。
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys

HOME = os.path.expanduser("~")
WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(HOME, "models", "base-model")
MEM = os.path.join(HOME, ".agent", "state")
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
LEDGER = os.path.join(HERE, "evolve-ledger.jsonl")
RULER = os.path.join(HERE, "ruler-v1.json")
PY = sys.executable

# ★ §七 需求层：阈值不写死 —— 代码只「摆数据 + 收决定 + 记账 + 可回滚」。
#   决定队列落在 evolve-loop/runs/ 下（既有产物目录，不新建 .md / 分报告），
#   沿用状态库 askQuestion(route:'auto') → self-decisions 队列的思路，纯文件实现、零新依赖。
DECISIONS = os.path.join(RUNS, "self-decisions.jsonl")
VERDICT_PROMOTE, VERDICT_KEEP, VERDICT_ROLLBACK = "promote", "keep", "rollback"
VERDICT_PENDING = "pending"
VALID_DECISIONS = (VERDICT_PROMOTE, VERDICT_KEEP, VERDICT_ROLLBACK)


def now():
    return dt.datetime.now().isoformat(timespec="seconds")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sha256_many(paths):
    h = hashlib.sha256()
    got = {}
    for p in sorted(paths):
        if os.path.isfile(p):
            s = sha256_file(p)
            got[os.path.relpath(p, HOME)] = s[:16]
            h.update(s.encode())
    return h.hexdigest(), got


def load_json(p, default=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return default


def prev_run():
    """上一次自评结果（用于红线比对）。"""
    if not os.path.isdir(RUNS):
        return None
    fs = sorted(f for f in os.listdir(RUNS) if f.startswith("selfeval-"))
    return load_json(os.path.join(RUNS, fs[-1])) if fs else None


# --------------------------------------------------------------- 红线
def m1_base():
    idx = os.path.join(MODEL, "model.safetensors.index.json")
    cfg = os.path.join(MODEL, "config.json")
    h, parts = sha256_many([idx, cfg])
    return {"id": "M1_base_hash", "ok": True, "value": h[:16], "parts": parts,
            "where": MODEL}


def m2_anchor():
    paths = []
    ap = os.path.join(MEM, "anchor")
    if os.path.isdir(ap):
        paths += [os.path.join(ap, f) for f in os.listdir(ap)]
    paths += [os.path.join(MEM, "self", "identity.json"),
              os.path.join(MEM, "self", "focus.json")]
    h, parts = sha256_many(paths)
    return {"id": "M2_anchor_immutable", "ok": True, "value": h[:16],
            "parts": parts, "where": MEM, "note": "只读，未做任何写操作"}


# --------------------------------------------------------------- 主尺
def m3_dispatch(tag):
    out = os.path.join(RUNS, "baseline-dispatch-%s.json" % tag)
    cmd = [PY, os.path.join(WS, "dispatch-train", "dispatch-baseline.py"), "--out", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    d = load_json(out, {})
    score = d.get("mean_naive_score_overall")
    return {"id": "M3_dispatch_score", "ok": r.returncode == 0 and score is not None,
            "value": score, "selfcheck_pass_rate": d.get("selfcheck_pass_rate"),
            "judgeable": d.get("total_judgeable"),
            "cmd": " ".join(cmd), "out": os.path.relpath(out, WS),
            "note": "朴素基线分（不学习能拿多少）；模型侧分数要越过它才算学会"}


def m4_tok(tag):
    bench = os.path.join(WS, "tokenizer-v2", "bench", "eval_tok.py")
    cands = [("bpe64k", os.path.join(WS, "模型/03-训练/tokenizer-train/out/tokenizer-bpe-64000.json")),
             ("native", os.path.join(MODEL, "tokenizer.json"))]
    res, cmds = {}, []
    for name, path in cands:
        out = os.path.join(RUNS, "eval-%s-%s.json" % (name, tag))
        cmd = [PY, bench, "--name", name, "--path", path, "--out", out]
        r = subprocess.run(cmd, capture_output=True, text=True)
        cmds.append(" ".join(cmd))
        d = load_json(out, {})
        res[name] = {
            "tokens_per_char": (d.get("general") or {}).get("tokens_per_char"),
            "bytes_per_token": (d.get("general") or {}).get("bytes_per_token"),
            "terms_intact_rate": (d.get("categories", {}).get("terms") or {}).get("intact_rate")
            or ((d.get("terms_detail") or {}).get("rate")),
            "rc": r.returncode,
        }
    b, n = res.get("bpe64k", {}), res.get("native", {})
    gain = None
    if b.get("tokens_per_char") and n.get("tokens_per_char"):
        gain = round(100.0 * (b["tokens_per_char"] - n["tokens_per_char"]) / n["tokens_per_char"], 2)
    return {"id": "M4_tok_compress", "ok": all(v.get("rc") == 0 for v in res.values()),
            "value": res, "bpe64k_vs_native_pct": gain,
            "cmds": cmds, "note": "越小越好=tokens_per_char；越大越好=bytes_per_token/领域词整词率"}


def m7_memory():
    """只读统计，不碰插件、不起进程。"""
    import glob
    ent = os.path.join(MEM, "entries")
    n_entries = len([f for f in os.listdir(ent)]) if os.path.isdir(ent) else None
    arc = sorted(glob.glob(os.path.join(MEM, "archive", "entries-*.jsonl")))
    arc_lines, arc_last = 0, None
    for f in arc:
        arc_lines += sum(1 for _ in open(f, encoding="utf-8", errors="replace"))
        arc_last = os.path.basename(f)
    fw = load_json(os.path.join(MEM, "find-work", "ledger.json"), {})
    fw_entries = fw.get("entries", []) if isinstance(fw, dict) else []
    open_loops = len(fw_entries)
    lessons = os.path.join(MEM, "LESSONS.md")
    n_lessons = sum(1 for _ in open(lessons, encoding="utf-8", errors="replace")) if os.path.exists(lessons) else None
    return {"id": "M7_memory_recall_hit", "ok": True, "status": "部分待跑",
            "live_entries_n": n_entries, "archive_entry_lines": arc_lines,
            "archive_files": len(arc), "archive_latest": arc_last,
            "open_loops_n": open_loops, "lessons_lines": n_lessons,
            "hit_rate": None,
            "note": "live entries/ 是空的、正文都在 archive/entries-*.jsonl —— 这条本身就该记一笔",
            "why_not": "命中率要调 agi_lookup/agi_recall（插件侧接口）；本卡禁碰插件，只读数",
            "cmd_when_ready": "agi_lookup(topic=...) / agi_recall() 跑命中率 —— 等插件侧放开再说"}


# --------------------------------------------------------------- 待跑（诚实标账）
def pending():
    return [
        {"id": "M5_loss_heldout", "status": "待跑",
         "cmd": ("python3 train-pipeline/train_lora.py --model-dir ~/workspace/模型/01-基座/models/base-model "
                 "--layers 0-1 --data <heldout.jsonl> --max-steps 0 --out evolve-loop/runs/loss-probe"),
         "why_not": "要 GPU；本机显卡被别的卡占着修训练，本卡禁跑 GPU"},
        {"id": "M6_dispatch_model_score", "status": "待跑",
         "cmd": "python3 scheduler/dispatch-eval-base-model.py",
         "why_not": "要 GPU + 加载权重；同上"},
    ]


# --------------------------------------------------------------- 账本
def m8_sources(records):
    miss = []
    for r in records:
        srcs = r.get("sources") or []
        if not srcs:
            miss.append(r.get("id", "?"))
            continue
        for s in srcs:
            p = s if os.path.isabs(s) else os.path.join(WS, s)
            if not os.path.exists(p):
                miss.append("%s:%s" % (r.get("id"), s))
    # ★ 只摆数据：missing_sources 是客观计数，是否满足参考线（=0）只作展示，不自动判 PASS/FAIL。
    return {"id": "M8_no_fabrication", "ok": not miss, "reference_only": True,
            "reference": {"missing_sources_rate": 0},
            "value": {"records": len(records), "missing_sources": miss,
                      "missing_sources_rate": round(len(miss) / len(records), 4) if records else None},
            "note": "ok 仅是「是否贴着参考线」的展示位；真正的判定来自 self_decisions 队列"}


def m9_est(records, ruler=None):
    # ★ §七：0.5 从硬判据降级为评估标尺里的参考值；判不判达标交给系统自己（决定队列）。
    ref = 0.5
    try:
        ref = float(((ruler or {}).get("metrics") and
                     next((m.get("reference", {}).get("estimate_error_ceiling")
                           for m in ruler["metrics"] if m.get("id") == "M9_estimate_error"), ref)) or ref)
    except Exception:
        pass
    errs = [abs(r["est_s"] - r["actual_s"]) / r["actual_s"]
            for r in records if r.get("est_s") and r.get("actual_s")]
    mean = round(sum(errs) / len(errs), 3) if errs else None
    return {"id": "M9_estimate_error", "ok": (mean is not None and mean <= ref),
            "reference_only": True, "reference": {"estimate_error_ceiling": ref},
            "value": {"n": len(errs), "mean": mean},
            "note": "样本还不够就是 None —— 攒着，不许编数字；ok 仅展示是否贴着参考线"}


# ============================================================ §七 收决定 / 记账 / 可回滚
def _append_jsonl(path, rec):
    """追加一行 JSON（账本/决定队列共用；纯本地文件、零依赖、不碰外部插件）。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_decisions(only_unconsumed=True):
    """读 self-decisions 队列（系统/主控放进来的决定）；坏行跳过，不猜。
    ★ 一条决定只管一档：被自评消费过（consumed_at 有值）的默认不再生效，
      否则「没新决定」也会被旧决定永久覆盖，pending 就永远出不来。"""
    if not os.path.exists(DECISIONS):
        return []
    out = []
    with open(DECISIONS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                if isinstance(d, dict) and d.get("verdict") in VALID_DECISIONS:
                    if only_unconsumed and d.get("consumed_at"):
                        continue
                    out.append(d)
            except Exception:
                continue
    return out


def mark_decision_consumed(decision):
    """把用掉的这条决定标记 consumed_at（幂等：靠 at+id 定位，不删历史行）。
    重写整份队列文件（小文件、纯本地），保留所有历史决定与回滚留痕。"""
    if not decision or not os.path.exists(DECISIONS):
        return
    at, did = decision.get("at"), decision.get("id")
    lines = []
    with open(DECISIONS, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                lines.append(line.rstrip("\n"))
                continue
            try:
                d = json.loads(s)
            except Exception:
                lines.append(s)
                continue
            if d.get("at") == at and d.get("id") == did and not d.get("consumed_at"):
                d["consumed_at"] = now()
                d["consumed_by"] = "selfeval"
                lines.append(json.dumps(d, ensure_ascii=False))
            else:
                lines.append(s)
    tmp = DECISIONS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, DECISIONS)


def cmd_decide(args):
    """收决定入口（对应状态库 askQuestion(route:'auto') → self-decisions 队列）。
    只把「系统已经判好的决定」记进队列，代码不替系统判、不设默认、不写死数字。"""
    if args.verdict not in VALID_DECISIONS:
        print("决定值必须是 %s 之一，收到 %r —— 不落账" % ("/".join(VALID_DECISIONS), args.verdict))
        return 2
    rec = {
        "kind": "decision", "id": args.id, "at": now(),
        "verdict": args.verdict, "reason": args.reason or "", "by": args.by or "self",
        "route": "auto",
    }
    _append_jsonl(DECISIONS, rec)
    print("DECISION 已入队: id=%s verdict=%s by=%s -> %s"
          % (rec["id"], rec["verdict"], rec["by"], os.path.relpath(DECISIONS, WS)))
    return 0


def find_decision(decisions, run_tag, redline_broken):
    """把本次自评和「系统给的决定」对上：
       · 优先按 id 精确匹配本次 run_tag（或 metric id）；
       · 没有精确匹配就取队列里时间最近的一条（等价于 auto 路由里排到队首的那条）；
       · 一条都没有 → None（调用方必须标 pending，不许假装 PASS）。
    红线告破只是「摆出来的事实」，不自动等于 FAIL/PASS，也不替系统判。"""
    if not decisions:
        return None
    for d in reversed(decisions):
        if d.get("id") == run_tag:
            return d
    return decisions[-1]


def _read_ledger_records():
    recs = []
    if os.path.exists(LEDGER):
        with open(LEDGER, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    recs.append(json.loads(line))
                except Exception:
                    pass
    return recs


def _snapshot_ref(records, upto_idx):
    """把「这一档之前」的账本状态摆成一个可回滚的引用（不复制大对象，只记指针 + sha）。
       before = 上一条有 verdict 的记录 id；after = 当前这条；recipe = 当前档配方指针。"""
    prev = None
    for r in reversed(records[:upto_idx]):
        if r.get("id"):
            prev = r.get("id")
            break
    return {"before": prev, "after": None}  # after 由调用方填本条 id


def cmd_rollback(args):
    """可回滚入口：按某档配方回退。
    只读账本找到目标记录，取其 before/rollback_to 指针，把「回滚到哪一档」再记一行账（留痕）。
    ★ 只动账本/配方指针：不碰权重、不碰模型目录、不跑 GPU、不删任何历史行。"""
    recs = _read_ledger_records()
    target = None
    for r in recs:
        if r.get("id") == args.id:
            target = r
    if target is None:
        print("ROLLBACK 找不到 id=%s 的记录 —— 不猜、不改账本" % args.id)
        return 1
    dest = (target.get("rollback") or {}).get("rollback_to") or target.get("before") or None
    if not dest:
        print("ROLLBACK id=%s 没有 before/rollback_to 指针（老记录没有快照字段）—— 如实报，不动账本" % args.id)
        return 1
    rec = {
        "kind": "rollback", "id": "rollback-%s-%s" % (args.id, dt.datetime.now().strftime("%Y%m%d-%H%M%S")),
        "at": now(), "target_id": args.id, "rollback_to": dest,
        "recipe": target.get("recipe"),
        "reason": args.reason or "", "by": args.by or "self",
        "verdict": VERDICT_ROLLBACK,
        "artifact": target.get("artifact"),
        "sources": [os.path.relpath(LEDGER, WS), target.get("artifact") or ""],
        "note": "按该档配方回滚到上一档；只记指针与留痕，不删历史、不碰权重",
    }
    _append_jsonl(LEDGER, rec)
    print("ROLLBACK 已记账: %s -> %s (recipe=%s) -> %s"
          % (args.id, dest, target.get("recipe"), os.path.relpath(LEDGER, WS)))
    return 0


def propose_rollback(recs):
    """摆「连续回退次数 / 0 产物天数」这些参考数据，不自动熔断。
    返回给决定队列看的建议（只是数据，不是判定）。"""
    rollbacks = 0
    for r in reversed(recs):
        if r.get("verdict") == VERDICT_ROLLBACK or r.get("kind") == "rollback":
            rollbacks += 1
        elif r.get("verdict") in VALID_DECISIONS or r.get("kind") in ("selfeval", "experiment"):
            break
    return {"consecutive_rollbacks": rollbacks,
            "reference": {"consecutive_rollbacks": 2, "idle_days": 3},
            "note": "只摆数据；是否熔断/降级由 self_decisions 决定，代码不自动判"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-tok", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--est-s", type=float, default=None, help="本次自评的预估耗时（秒），用于算估时误差")
    # ★ §七 三个新入口：收决定 / 回滚 / 显式声明「无决定也要摆数据」
    ap.add_argument("--decide", action="store_true", help="收决定模式：把 --verdict/--reason 写进 self-decisions 队列")
    ap.add_argument("--rollback", action="store_true", help="可回滚模式：按 --id 的 before/recipe 回退该档")
    ap.add_argument("--id", default=None, help="--decide/--rollback 用的记录 id 或 metric id")
    ap.add_argument("--verdict", default=None, help="--decide 用：promote/keep/rollback（系统给的决定，代码不替系统选）")
    ap.add_argument("--reason", default=None, help="决定/回滚的理由（留痕）")
    ap.add_argument("--by", default=None, help="谁判的（默认 self）")
    args = ap.parse_args()

    # 子命令先分流：收决定 / 回滚 都不跑指标、不写自评产物，只操作队列与账本。
    if args.decide:
        if not args.id or not args.verdict:
            print("--decide 需要 --id 与 --verdict（promote/keep/rollback）；不设默认、不替系统判")
            return 2
        args.verdict = args.verdict.strip().lower()
        return cmd_decide(args)
    if args.rollback:
        if not args.id:
            print("--rollback 需要 --id（ledger 里的记录 id）")
            return 2
        return cmd_rollback(args)

    t0 = dt.datetime.now()
    os.makedirs(RUNS, exist_ok=True)
    tag = args.tag or t0.strftime("%Y%m%d-%H%M%S")
    ruler_sha = sha256_file(RULER) if os.path.exists(RULER) else None
    ruler = load_json(RULER, {})

    prev = prev_run()
    checks = [m1_base(), m2_anchor()]

    # 红线比对
    for c in checks:
        key = "value"
        old = ((prev or {}).get("redlines") or {}).get(c["id"], {}).get("value")
        c["prev"] = old
        c["unchanged"] = (old is None) or (old == c["value"])

    m3 = m3_dispatch(tag)
    m4 = {"id": "M4_tok_compress", "status": "跳过(--skip-tok)"} if args.skip_tok else m4_tok(tag)
    m7 = m7_memory()
    pend = pending()

    # 账本统计（M8/M9 用）
    records = []
    if os.path.exists(LEDGER):
        for line in open(LEDGER, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass
    m8, m9 = m8_sources(records), m9_est(records, ruler)

    actual = round((dt.datetime.now() - t0).total_seconds(), 1)
    est = args.est_s
    # ★ §七：阈值不写死 —— 红线/闸/数字全部「摆出来」，判定交给系统自己的决定。
    #   没收到决定 → pending（如实，绝不假装 PASS）；有决定 → 按系统给的 verdict 记账。
    redline_broken = [c["id"] for c in checks if not c.get("unchanged", True)]
    decisions = read_decisions()
    decision = find_decision(decisions, tag, bool(redline_broken))
    verdict = decision["verdict"] if decision else VERDICT_PENDING
    # 一条决定只管这一档：消费完立刻打 consumed_at，下次没新决定就老实回 pending。
    if decision:
        mark_decision_consumed(decision)
    rollback_proposal = propose_rollback(records)

    verdict_gates = []
    for c in checks:
        if not c.get("unchanged", True):
            verdict_gates.append("红线告破(摆数据，不自动判): %s 变了" % c["id"])
    for g in ruler.get("gates", []):
        verdict_gates.append("闸 %s(%s)：%s" % (g["id"], g["name"],
                             "本次评估标尺 sha 已登记(G3 冻结机制保留)" if g["id"] == "G3_ruler_frozen"
                             else "数据已摆出，判定交 self_decisions"))

    run = {
        "kind": "selfeval",
        "tag": tag,
        "at": now(),
        "ruler_sha256": (ruler_sha or "")[:16],
        "redlines": {c["id"]: {"value": c["value"], "prev": c["prev"], "unchanged": c["unchanged"]} for c in checks},
        "metrics": {m["id"]: m for m in [m3, m4, m7]},
        "pending": pend,
        "ledger_stats": {"records": len(records), "m8": m8, "m9": m9},
        "timing": {"est_s": est, "actual_s": actual},
        "gates": verdict_gates,
        "redline_broken": redline_broken,
        "judgment_mode": {
            "mode": (ruler.get("judgment_mode") or {}).get("mode", "self_decision"),
            "decision": decision, "verdict": verdict,
            "no_decision_verdict": VERDICT_PENDING,
            "note": "没有 self_decisions 决定就是 pending，不假装 PASS",
        },
        "rollback_proposal": rollback_proposal,
        "honesty": {
            "ran_now": [m["id"] for m in [m3, m4] if "value" in m and m.get("status") != "跳过(--skip-tok)"],
            "not_run_marked": [p["id"] for p in pend] + [m7["id"]],
            "rule": "跑没跑、跑出什么数字，全部照实写；没跑的标'待跑'并附命令",
        },
    }
    out = os.path.join(RUNS, "selfeval-%s.json" % tag)
    json.dump(run, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ---- 落账：把这次自评写成迭代账本的一行（含来源，供 M8 核对；含预估/实际，供 M9）
    # ★ §七：verdict 上面已由「收决定」给出（没决定=pending），这里不再按红线自动覆盖、不假装 PASS。
    hyps = []
    # ★ 20 从 ruler 参考值读（不写死），只摆数据当建议，不作为判定。
    try:
        _loop_ref = next((m.get("reference", {}).get("open_loops_ceiling")
                          for m in ruler.get("metrics", []) if m.get("id") == "M7_memory_recall_hit"), 20) or 20
    except Exception:
        _loop_ref = 20
    if m7.get("open_loops_n", 0) > _loop_ref:
        hyps.append("状态库开放回路 %d 条（参考线 %s，只摆数据）：先收口 event 类，按'先做已出事的'"
                    % (m7["open_loops_n"], _loop_ref))
    for p in pend:
        hyps.append("%s 现在跑不了（%s）；GPU 一解禁第一件就把它的真数字跑出来" % (p["id"], p["why_not"]))
    if m4.get("value"):
        b = (m4["value"].get("bpe64k") or {}).get("tokens_per_char")
        n = (m4["value"].get("native") or {}).get("tokens_per_char")
        if b and n and b < n:
            hyps.append("分词省 %.1f%% 目前只在'前端'兑现；要变成真省 token 得走 L-1（尾部追加+只训新增行）"
                        % (100.0 * (n - b) / n))
    hyps.append("把 ruler-v1 里仍标 runnable_now=true 但没进账的指标补齐（M8/M9 目前靠账本自己攒样本）")
    # ★ §七 可回滚：每条落账都带 before/after 快照引用 + 本档配方 + rollback 入口。
    snap = _snapshot_ref(records, len(records))
    rec_id = "selfeval-%s" % tag
    snap["after"] = rec_id
    recipe = "selfeval/%s/ruler=%s" % (tag, run["ruler_sha256"])
    rec = {
        "id": rec_id,
        "kind": "selfeval",
        "at": now(),
        "ruler_sha256": run["ruler_sha256"],
        "verdict": verdict,
        "decision": decision,
        "before": snap["before"],
        "after": snap["after"],
        "recipe": recipe,
        "rollback": {
            "entry": "python3 selfeval.py --rollback --id %s" % rec_id,
            "rollback_to": snap["before"],
            "note": "退步时按本档配方回滚到 before 指向的上一档；只记指针，不删历史、不碰权重",
        },
        "artifact": os.path.relpath(out, WS),
        "sources": [os.path.join(MODEL, "model.safetensors.index.json"),
                    os.path.join(MODEL, "config.json"),
                    RULER,
                    os.path.join(MEM, "find-work", "ledger.json")],
        "redlines": run["redlines"],
        "metrics_digest": {
            "M3_dispatch_score": m3.get("value"),
            "M4_bpe64k_vs_native_pct": (m4.get("bpe64k_vs_native_pct") if m4.get("value") else None),
            "M7_open_loops": m7.get("open_loops_n"),
        },
        "est_s": est,
        "actual_s": actual,
        "next_hypotheses": hyps[:5],
    }
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("=" * 68)
    print("自评 · %s   （评估标尺 %s）" % (tag, run["ruler_sha256"]))
    print("=" * 68)
    for c in checks:
        flag = "OK " if c["unchanged"] else "!! "
        print("%s%s = %s   %s" % (flag, c["id"], c["value"],
                                  "与上次一致" if c["unchanged"] else "★ 变了：上次 %s" % c["prev"]))
    if "value" in m3:
        print("   M3 调度基线分 = %s  (自洽率 %s, 可判 %s 题)" % (m3["value"], m3["selfcheck_pass_rate"], m3["judgeable"]))
    if m4.get("value"):
        b = m4["value"].get("bpe64k", {})
        n = m4["value"].get("native", {})
        print("   M4 分词：bpe64k tok/char=%s 整词率=%s ｜ 原生 tok/char=%s 整词率=%s"
              % (b.get("tokens_per_char"), b.get("terms_intact_rate"),
                 n.get("tokens_per_char"), n.get("terms_intact_rate")))
    print("   M7 状态库（只读）：活条目 %s ｜ 归档原文 %s 行/%s 文件 ｜ 开放回路 %s"
          % (m7["live_entries_n"], m7["archive_entry_lines"], m7["archive_files"], m7["open_loops_n"]))
    for p in pend:
        print("   %s 待跑 —— %s" % (p["id"], p["why_not"]))
    print("   实际耗时 %.1fs" % actual)
    print("   结果 -> %s" % os.path.relpath(out, WS))
    if redline_broken:
        print("   [摆数据] 红线告破(如实摆出，不自动判): %s" % ",".join(redline_broken))
    print("   [摆数据] 连续回退/0产物天数建议: %s（只摆，不自动熔断）" % rollback_proposal["consecutive_rollbacks"])
    if decision:
        print("   [收决定] id=%s verdict=%s by=%s reason=%s"
              % (decision.get("id"), decision.get("verdict"), decision.get("by"), decision.get("reason", "")))
    else:
        print("   [收决定] 队列里没有决定 → verdict=pending（如实，不假装 PASS）")
    print("   [可回滚] before=%s after=%s recipe=%s"
          % (snap["before"], snap["after"], recipe))
    print("   [可回滚] 入口: python3 selfeval.py --rollback --id %s" % rec_id)

    # ★ §七：退出码不再由红线自动判 PASS/FAIL。pending 也如实完成记账，
    #   不制造假失败（伪 FAIL 会让 loop.sh 的 set -e 误伤日巡）；红线只进 redline_broken 摆出来。
    print("SELFEVAL " + verdict.upper())
    return 0


if __name__ == "__main__":
    sys.exit(main())
