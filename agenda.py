#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""agenda.py —— "系统想干嘛干嘛"落成一个**不许无效产出**的今日议程。

议程从四个源来（全是只读）：
  S1 状态库开放回路   ~/.agent/state/find-work/ledger.json（待办条目，还没收口）
  S2 系统自己的好奇     上一次迭代账 evolve-ledger.jsonl 里记下的 next_hypotheses（闭环咬合处）
  S3 评估标尺的短板       ruler-v1.json 里 status=待跑 / 分数没达线的指标（"还不会的东西"）
  S4 用户的偏好/待办  工作区 待用户拍板.md 的问题条目 + 状态库 self/focus.json 的 next/blockers

每条候选都按同一把评估标尺打分： 价值 × 可验证性 ÷ 成本
  · 可验证性 = 有没有客观判据（没有判据的条目**直接不许进议程**，这是防无效产出的硬闸）
  · 成本 = 现在就能跑的（CPU）打便宜分；要 GPU 的（本卡禁）打贵分
产出：agenda-YYYYMMDD.json（含每条：凭什么、判据、产物路径、预计耗时、跑法）+ 今日 top3 打印

用法
    python3 agenda.py                # 生成今日议程
    python3 agenda.py --top 5
    python3 agenda.py --check        # 只校验昨天议程的产物有没有落地（无效产出审计）
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import sys

HOME = os.path.expanduser("~")
WS = os.path.expanduser("~/workspace")
MEM = os.path.join(HOME, ".agent", "state")
HERE = os.path.dirname(os.path.abspath(__file__))
LEDGER = os.path.join(HERE, "evolve-ledger.jsonl")
RULER = os.path.join(HERE, "ruler-v1.json")

# 值不值得做：一眼能看懂的粗糙先验（真正的分靠证据，不靠这张表）
KIND_WEIGHT = {
    "incident": 0.9,      # 已出事：不修就再出事
    "unfinished": 0.85,   # 开了头没收尾：欠账
    "contradiction": 0.8, # 状态自相矛盾：会让系统胡说
    "tidy": 0.6,          # 整理：有益但不急
    "curiosity": 0.75,    # 系统自己的好奇
    "ruler_gap": 0.8,     # 评估标尺短板：直接影响"迭代"这件事本身
    "owner_wait": 0.7,    # 等用户拍板的：能做的前置先做掉
}


def load_json(p, default=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return default


def src_open_loops():
    """S1：状态库开放回路 —— **只取真正还没收口的活**。

    ★★ 2026-11-09 修「假候选/永久无效产出」（实测铁证）★★
      旧实现把 find-work/ledger.json 的 **全部 entries 无条件当候选**，
      于是：decision=skip 的（系统/主控早就判过「不做」）、decision=dropped 的、
      同一标题重复 12 遍的同一条，全都被当成"今天的活"。
      实测台账 97 条里：skip 56 条、dropped 10 条、唯一标题只有 30 个，
      而议程每天照样把同一批 10 月 18 日的旧事故排在前 3 名（分数都是 0.9），
      产物路径写成不会存在的 `closed-loop-<id>.json` ⇒ `--check` 永远报无效产出 3 条。

      这是**假候选导致的永久无效产出**，不是"无事可做"。修法三条，缺一不可：
        ① 只留 decision == 'do'（skip / dropped / ask-owner 一律不进候选：
           skip/dropped 是已判不做，ask-owner 是等人，都不该占系统的议程）
        ② 按标题去重（同一件事被多次 signal 命中只算 1 条候选）
        ③ 产物路径必须**真实可命名**：把 <id> 填成这条自己的稳定 id（标题哈希），
           否则"产物不存在"永远成立，G1 落盘闸必然判无效产出 —— 那不是系统没做事，是闸门写错了。

    判据保持原样（ledger 里该条目标记收口）—— 只改"谁算候选"，不改"怎么算完成"。
    """
    d = load_json(os.path.join(MEM, "find-work", "ledger.json"), {})
    entries = d.get("entries") or []
    out = []
    seen_titles = set()
    skipped_by_decision = {"skip": 0, "dropped": 0, "ask-owner": 0, "other": 0}
    for e in entries:
        decision = e.get("decision")
        # ① 只收 decision == 'do'；其余按原因计数（供 --check 报"为什么少了"）
        if decision != "do":
            if decision in skipped_by_decision:
                skipped_by_decision[decision] += 1
            else:
                skipped_by_decision["other"] += 1
            continue
        title = e.get("title") or e.get("signal") or "（无标题）"
        # ② 按标题去重
        if title in seen_titles:
            continue
        seen_titles.add(title)
        # ③ 产物路径填稳定 id（标题哈希），让"产物存在与否"成为真判断
        stable_id = hashlib.sha256(title.encode("utf-8")).hexdigest()[:10]
        out.append({
            "source": "S1_状态库开放回路",
            "kind": e.get("kind") or "unfinished",
            "title": title,
            "why": (e.get("why") or "")[:160],
            "ref": "~/.agent/state/find-work/ledger.json",
            "plan": e.get("plan") or "",
            "artifact": os.path.join("evolve-loop", "runs", "closed-loop-%s.json" % stable_id),
            "ledger_entry_id": stable_id,
        })
    return out, skipped_by_decision


def src_curiosity():
    """上一次实验账里留下的"下一步假设" —— 闭环就咬在这里。"""
    out = []
    if not os.path.exists(LEDGER):
        return out
    for line in open(LEDGER, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        for h in (r.get("next_hypotheses") or []):
            out.append({"source": "S2_系统自己的好奇", "kind": "curiosity",
                        "title": h if isinstance(h, str) else h.get("title", "?"),
                        "why": "上次实验自己记下的下一步假设",
                        "ref": "evolve-loop/evolve-ledger.jsonl"})
    return out


def src_ruler_gaps():
    # ★ §七：评估标尺里的 threshold 现在是「摆出来的参考数据」，不再是判达线的硬判据。
    #   所以这里的短板口径也跟着改成「把数字摆出来 + 交系统判」，不写「没达线/该补到几分」。
    r = load_json(RULER, {})
    out = []
    for m in r.get("metrics", []):
        if m.get("runnable_now") is False or m.get("status") in ("待跑", "部分待跑"):
            out.append({"source": "S3_评估标尺短板", "kind": "ruler_gap",
                        "title": "把 %s 摆成真数字（%s）" % (m["id"], m["name"]),
                        "why": m.get("why_not") or m.get("status"),
                        "metric": m["id"], "ref": "evolve-loop/ruler-v1.json",
                        "cmd": m.get("how"),
                        "judgment_mode": "阈值不写死：数字只摆出来，判定交 self_decisions（selfeval.py --decide）"})
    return out


def src_owner():
    out = []
    p = os.path.join(WS, "待用户拍板.md")
    if os.path.exists(p):
        for i, line in enumerate(open(p, encoding="utf-8"), 1):
            if line.startswith("## 问题"):
                out.append({"source": "S4_用户的待办", "kind": "owner_wait",
                            "title": line.strip("# \n")[:80],
                            "why": "等用户拍板；前置能做的先做",
                            "ref": "待用户拍板.md:%d" % i})
    f = load_json(os.path.join(MEM, "self", "focus.json"), {})
    if f.get("next"):
        out.append({"source": "S4_用户的待办", "kind": "owner_wait",
                    "title": "系统自己上次留的 next：%s" % f["next"][:60],
                    "why": "状态库 self/focus.json", "ref": "~/.agent/state/self/focus.json"})
    for b in (f.get("blockers") or []):
        out.append({"source": "S4_用户的待办", "kind": "unfinished",
                    "title": "blocker：%s" % str(b)[:70], "why": "focus.json blockers",
                    "ref": "~/.agent/state/self/focus.json"})
    return out


def score_item(it):
    """价值 × 可验证性 ÷ 成本。没有客观判据 = 不许进议程（返回 None 被丢弃）。"""
    must = it.get("acceptance")          # 客观判据
    if not must:
        return None
    if it.get("artifact") is None:
        return None
    val = KIND_WEIGHT.get(it["kind"], 0.5)
    verif = 1.0 if it.get("metric") else 0.6      # 绑到具体指标 = 满分
    cost = 1.0 if it.get("runnable_now") else 0.35  # 现在跑不了（要 GPU）= 贵
    it["score"] = round(val * verif * cost, 3)
    return it


def build_candidates(notes=None):
    cands = []
    # ★ 2026-11-09：src_open_loops 现在返回 (候选, 被过滤原因计数)。
    #   旧代码把 artifact 无条件覆写成字面量 "closed-loop-<id>.json"，
    #   那个文件永远不会存在 ⇒ G1 落盘闸必然判无效产出。这不是系统没干活，是闸门写错了。
    #   现在 candidate 自己带 artifact（已填稳定 id），**不许再覆写**。
    loops, skipped = src_open_loops()
    if notes is not None:
        notes["s1_filtered"] = skipped
    for it in loops:
        it.setdefault("metric", "M7_memory_recall_hit")
        it["acceptance"] = "ledger 里该条目标记收口（或明确判'不做'并写理由）"
        it.setdefault("artifact", "evolve-loop/runs/closed-loop-<id>.json")
        it["est_s"] = 300
        it["runnable_now"] = True
        if it.get("plan"):
            it["how"] = "按台账里已写好的 plan 动手：" + it["plan"][:120]
        else:
            it["how"] = "读该条 why/plan → 按 plan 动手（若 plan 缺，先补 plan 再动手）"
        cands.append(it)
    for it in src_curiosity():
        it.setdefault("metric", "M5_loss_heldout")
        it["acceptance"] = "留出集 loss 实跑出数字（不是估）"
        it["artifact"] = "evolve-loop/runs/exp-<id>.json"
        it["est_s"] = 1800
        it["runnable_now"] = False
        it["how"] = "python3 train-pipeline/train_lora.py --layers 0-1 ...（GPU 解禁后）"
        cands.append(it)
    for it in src_ruler_gaps():
        it["acceptance"] = "该项产出一个带真数字的 runs/*.json"
        it["artifact"] = "evolve-loop/runs/selfeval-*.json（含该项真值）"
        it["est_s"] = 600
        it["runnable_now"] = "GPU" not in (it.get("why") or "")
        it["how"] = it.get("cmd") or "见 ruler-v1.json 的 how 字段"
        cands.append(it)
    for it in src_owner():
        it.setdefault("metric", "M8_no_fabrication")
        it["acceptance"] = "产出一份带来源字段的判断文档（不替用户拍板）"
        it["artifact"] = "reports/待拍板-前置-<date>.md"
        it["est_s"] = 600
        it["runnable_now"] = True
        it["how"] = "把前置事实查清、写成可拍板的三选一"
        cands.append(it)
    return [c for c in (score_item(c) for c in cands) if c]


def dedup_similar(cands):
    """同源同题的合并（状态库里同一件事可能挂好几条）。"""
    seen, out = set(), []
    for c in sorted(cands, key=lambda x: -x["score"]):
        key = (c["kind"], c["title"][:24])
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--check", action="store_true", help="无效产出审计：昨天议程的产物落地没")
    args = ap.parse_args()

    date = dt.date.today().strftime("%Y%m%d")
    out_path = os.path.join(HERE, "agenda-%s.json" % date)

    if args.check:
        prev = None
        for f in sorted(os.listdir(HERE)):
            if f.startswith("agenda-") and f != "agenda-%s.json" % date:
                prev = f
        if not prev:
            print("还没有可审计的前一份议程"); return 0
        a = json.load(open(os.path.join(HERE, prev), encoding="utf-8"))
        waste = 0
        for it in a.get("items", []):
            p = it.get("artifact")
            ok = bool(p) and os.path.exists(p if os.path.isabs(p) else os.path.join(WS, p))
            it["landed"] = ok
            if not ok:
                waste += 1
                print("  无效产出: %s  产物缺 %s" % (it["title"][:40], p))
        print("AGENDA CHECK %s：%d 条，无效产出 %d 条" % (prev, len(a.get("items", [])), waste))
        return 0

    cands = dedup_similar(build_candidates())
    top = cands[:args.top]
    agenda = {
        "date": date,
        "at": dt.datetime.now().isoformat(timespec="seconds"),
        "rule": "没客观判据、没产物路径的条目一律不进议程（防无效产出）",
        # ★ §七：阈值不写死 —— 议程只摆数据与跑法，是否 promote/keep/rollback 交系统判。
        "judgment_mode": {
            "mode": "self_decision",
            "decide": "python3 selfeval.py --decide --id <id> --verdict <promote|keep|rollback> --reason <理由>",
            "rollback": "python3 selfeval.py --rollback --id <ledger 记录 id>",
            "note": "没决定就 pending，不假装 PASS；退步按该档配方回滚（账本带 before/after/recipe/rollback）",
        },
        "counts": {"candidates": len(cands), "top": len(top)},
        "items": top,
        "bench": [{"title": c["title"], "kind": c["kind"], "score": c["score"]} for c in cands[args.top:]],
    }
    json.dump(agenda, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("=" * 68)
    print("今日议程 %s（候选 %d 条 → 取前 %d）" % (date, len(cands), len(top)))
    print("=" * 68)
    for i, c in enumerate(top, 1):
        print("%d. [%s｜%s｜分 %s] %s" % (i, c["source"], c["kind"], c["score"], c["title"][:70]))
        print("     判据: %s" % c["acceptance"])
        print("     产物: %s   （预计 %ss）" % (c["artifact"], c["est_s"]))
        print("     跑法: %s" % str(c["how"])[:110])
    print("-> %s" % os.path.relpath(out_path, WS))
    print("判定不写死：收决定 python3 selfeval.py --decide --id <id> --verdict <promote|keep|rollback> --reason <理由>")
    print("可回滚：    python3 selfeval.py --rollback --id <ledger 记录 id>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
