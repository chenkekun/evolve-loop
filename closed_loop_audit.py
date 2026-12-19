#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""closed_loop_audit.py —— 把「四份文件一致性巡检」接进迭代闭环（第 6 种任务类型）。

与 closed_loop.py / closed_loop_ext.py 的关系：**独立模块，不改那两个文件一个字节**。
复用同一条闭环链：真实任务执行 → 外部独立重算判据 → 失败归因 → 下一项议程 → 量化落账。

被接入的巡检器（已存在，只读，一字未改）：
    09-运维工具/四份文件巡检.py        退出码 0=全过 / 1=有 FAIL
它查四项：① 根目录严格 4 份 md ② 进度表述不许落在 设计文档/模型设计文档（技术百分比不算进度）
        ③ 设计文档有的模型条款模型设计文档必须也有 ④ 四份齐全非空

本模块做的事：
  · 把该脚本当成闭环里一个**真实任务**跑（task=four-docs-audit），一条命令即可；
  · 巡检结论落 evidence.json，判据结论落 round.json，账本追加一行 kind=experiment；
  · 判据不是"信脚本"，而是**双实现交叉校验**：
        A 侧 = 巡检脚本自己的结论（独立进程、只读、退出码）
        B 侧 = 本模块独立实现的口径重算（另一条代码路径、另一次读盘）
    A、B 必须逐项一致，且脚本自洽（fail 计数 == 不通过项数、退出码与 FAIL 一致），
    指纹可复现，才判 PASS。任何一侧跑不动/不一致 → FAIL（不许"看不懂就算过"）。

判据（写死，改它就是改评估标尺）
    A0 巡检脚本真跑出可解析 json，6 项检查名齐全
    A1 脚本自洽：fail 计数 == 不通过项数，退出码 == (0 if fail==0 else 1)
    A2 独立重算逐项 == 脚本结论（6/6 一致）
    A3 指纹可复现（根目录 md 的 (名,大小) 稳定哈希，重算 == 存证）
    A4 巡检结论本身全过（0 项 FAIL）——反向：任何一项红，本任务就红

子命令
    round     跑一轮：执行巡检 → 双实现判据 → 归因 → 下一项议程 → 落账
    judge     只做外部复核（另起进程，从盘上重算并比对）
    negative  **反例对照**：在 /tmp 副本上人造违规，必须逐条被判 FAIL 并点名是哪一项；
              另配 1 条正对照（干净副本必须 PASS）。真文件一个字节不动。
    tasks     列出闭环当前注册到的全部任务类型（跨三个模块）

用法
    python3 closed_loop_audit.py round
    python3 closed_loop_audit.py round --doc-root <docs根> --script <巡检脚本路径>
    python3 closed_loop_audit.py judge --artifact runs/round-*/round.json
    python3 closed_loop_audit.py negative
    python3 closed_loop_audit.py tasks

硬边界：纯 CPU（不 import torch / 不起任何 CUDA 进程）、只读真文件、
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
EMPTY_SHA = cl.EMPTY_SHA

# ---------------------------------------------------------------- 任务常量（写死）
TASK_AUDIT = "four-docs-audit"
AUDIT_TASKS = (TASK_AUDIT,)

AUDIT_SCRIPT_REL = os.path.join("09-运维工具", "四份文件巡检.py")
AUDIT_SCRIPT = os.path.join(WS, AUDIT_SCRIPT_REL)
REAL_DOC_ROOT = WS

# 根目录四份文件（与巡检脚本同一份名单；两边不一致就是评估标尺裂了）
DOCS = {
    "设计文档": "硅基生命工程-设计文档.md",
    "模型设计文档": "模型设计文档.md",
    "进度报告": "硅基生命工程-进度报告.md",
    "素材库": "硅基生命工程-素材库.md",
}
DOCS_WANT = sorted(DOCS.values())

# 巡检脚本产出的 6 项检查名（A0 校验"名齐全"，少一项就说明巡检器被改坏了）
CHECKS_EXPECT = (
    "①根目录严格4份md",
    "④四份齐全且非空",
    "②设计文档无进度表述",
    "②模型设计文档无进度表述",
    "②进度报告确有进度数字",
    "③模型条款两边同步",
)

# B 侧独立重算用的口径（与巡检器同一把评估标尺：同一份冻结正则/词表，避免出现两把评估标尺互相判红）
MODEL_CLAUSES = ["终极形态", "区块表", "逐区放行", "字节专家", "调度", "分词", "吞并", "两套语言", "超稀疏"]
PROGRESS_PAT = re.compile(
    r"(完成度\s*[:=]|整体工程\s*[:：]?\s*\d|加权完成度|整体\s*≈|整体约|总进度\s*[:：]|进度[:：]\s*\d+\.?\d*%)"
)
MIN_BYTES = 1024

AUDIT_META = {
    TASK_AUDIT: {
        "hypothesis": "根目录四份 md 的一致性（份数/进度表述归位/模型条款同步/非空）"
                      "可被一个只读巡检器从盘上重算出来，且人造违规必须被判 FAIL 并点名是哪一项",
        "change": "把已存在的 09-运维工具/四份文件巡检.py 注册成闭环任务 four-docs-audit："
                  "脚本结论(A) + 独立重算(B) 双实现交叉校验，A0..A4 五项判据，反例在 /tmp 副本上造",
    },
}


# ================================================================== 通用小件
def _sha16_of_root(root):
    """根目录 md 的 (名, 大小) 稳定指纹：sha256(json)[:16]。纯 CPU，只读 metadata。"""
    items = []
    if os.path.isdir(root):
        for f in sorted(os.listdir(root)):
            p = os.path.join(root, f)
            if f.endswith(".md") and os.path.isfile(p):
                items.append([f, os.path.getsize(p)])
    if not items:
        return EMPTY_SHA[:16]
    return hashlib.sha256(json.dumps(items, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def _criterion(cid, ok, want, got):
    return {"id": cid, "ok": bool(ok), "want": want, "got": got}


def _attribute(code, cause, fix, failed):
    return {"code": code, "cause": cause, "fix": fix, "failed_criteria": failed}


def _read(p):
    try:
        return open(p, encoding="utf8").read()
    except Exception:
        return ""


# ================================================================== 执行：真跑巡检器
def run_audit(script=AUDIT_SCRIPT):
    """真跑巡检脚本（独立进程、只读、--json），把 stdout/退出码/耗时原样采回来。
    绝不 import 它、绝不在本进程内调它的 main —— 结论必须来自一次真实的进程执行。"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""      # 纯 CPU；本任务压根不 import torch，这里只是双保险
    t0 = dt.datetime.now()
    rec = {"script": script, "called_at": now(), "exit_code": None, "json": None,
           "stdout": "", "stderr": "", "elapsed_s": None, "problems": []}
    if not os.path.isfile(script):
        rec["problems"].append({"code": "SCRIPT_MISSING", "path": script})
        return rec
    try:
        cp = subprocess.run([sys.executable, script, "--json"], capture_output=True,
                            text=True, timeout=300, env=env, cwd=os.path.dirname(script) or ".")
        rec["exit_code"] = cp.returncode
        rec["stdout"] = cp.stdout[-4000:]
        rec["stderr"] = cp.stderr[-4000:]
        try:
            rec["json"] = json.loads(cp.stdout)
        except Exception as e:
            rec["problems"].append({"code": "BAD_JSON", "why": e.__class__.__name__})
    except subprocess.TimeoutExpired:
        rec["problems"].append({"code": "TIMEOUT", "why": ">300s"})
    except Exception as e:
        rec["problems"].append({"code": "RUN_FAILED", "why": e.__class__.__name__})
    rec["elapsed_s"] = round((dt.datetime.now() - t0).total_seconds(), 3)
    return rec


def collect_audit_evidence(script=AUDIT_SCRIPT, doc_root=None):
    """执行阶段：真跑一次巡检器 + 采根目录指纹，落成可直接复核的证据。"""
    run = run_audit(script)
    root = doc_root or (os.path.dirname(os.path.dirname(os.path.abspath(script))) if script else REAL_DOC_ROOT)
    ev = {
        "task": TASK_AUDIT,
        "doc_root": root,
        "script": script,
        "ts": now(),
        "run": run,
        "fingerprint": _sha16_of_root(root),
    }
    body = run.get("json") or {}
    ev["script_checks"] = body.get("checks", [])
    ev["script_fail_count"] = body.get("fail")
    ev["script_info"] = body.get("info", {})
    ev["script_verdict"] = "PASS" if (run.get("exit_code") == 0 and body.get("fail") == 0) else "FAIL"
    return ev


# ================================================================== 判据：B 侧独立重算
def recompute(root):
    """B 侧独立实现：不调巡检器、自己从盘上把四项结论重算一遍。
    返回 {检查名: (ok, detail)}，键与巡检器产出的检查名一一对应。"""
    out = {}
    if not os.path.isdir(root):
        for k in CHECKS_EXPECT:
            out[k] = (False, "root 不存在：%s" % root)
        return out

    mds = sorted(f for f in os.listdir(root)
                 if f.endswith(".md") and os.path.isfile(os.path.join(root, f)))
    out["①根目录严格4份md"] = (mds == DOCS_WANT, "实际 %d 份：%s" % (len(mds), mds))

    sizes = {}
    for k, f in DOCS.items():
        p = os.path.join(root, f)
        sizes[k] = os.path.getsize(p) if os.path.exists(p) else -1
    out["④四份齐全且非空"] = (all(v > MIN_BYTES for v in sizes.values()), str(sizes))

    z = _read(os.path.join(root, DOCS["设计文档"]))
    m = _read(os.path.join(root, DOCS["模型设计文档"]))
    prg = _read(os.path.join(root, DOCS["进度报告"]))
    hz, hm, hp = PROGRESS_PAT.findall(z), PROGRESS_PAT.findall(m), PROGRESS_PAT.findall(prg)
    out["②设计文档无进度表述"] = (len(hz) == 0, "命中 %d 处：%s" % (len(hz), hz[:5]))
    out["②模型设计文档无进度表述"] = (len(hm) == 0, "命中 %d 处：%s" % (len(hm), hm[:5]))
    out["②进度报告确有进度数字"] = (len(hp) > 0, "命中 %d 处" % len(hp))
    missing = [k for k in MODEL_CLAUSES if k in z and k not in m]
    out["③模型条款两边同步"] = (not missing, "设计文档有、模型设计文档缺：%s" % missing)
    return out


def judge_audit_evidence(stored, script=AUDIT_SCRIPT, doc_root=None):
    """外部复核：另起一次进程重跑巡检器 + 独立重算一遍，逐项比对。不读上一步的内存。"""
    root = doc_root or stored.get("doc_root") or \
        (os.path.dirname(os.path.dirname(os.path.abspath(script))) if script else REAL_DOC_ROOT)
    crit = []

    body = (stored.get("run") or {}).get("json") or {}
    checks = body.get("checks", []) or stored.get("script_checks", []) or []
    names = [c.get("check") for c in checks]
    crit.append(_criterion(
        "A0_evidence_usable",
        bool((stored.get("run") or {}).get("json")) and set(CHECKS_EXPECT).issubset(set(names)) and bool(stored.get("fingerprint")),
        "巡检脚本输出可解析 json 且 6 项检查名齐全、指纹非空",
        "checks=%s fingerprint=%s" % (len(names), stored.get("fingerprint"))))

    # A1 脚本自洽：fail 计数、退出码、逐项 pass 三者对得上
    n_bad = sum(1 for c in checks if not c.get("pass"))
    fail_cnt = body.get("fail", stored.get("script_fail_count"))
    code = (stored.get("run") or {}).get("exit_code")
    want_code = 0 if fail_cnt == 0 else 1
    crit.append(_criterion(
        "A1_script_self_consistent",
        fail_cnt == n_bad and code == want_code,
        "fail 计数==不通过项数 且 退出码==(0 if fail==0 else 1)",
        "fail=%s 不通过项=%s exit=%s(期望 %s)" % (fail_cnt, n_bad, code, want_code)))

    # A2 双实现交叉：B 侧独立重算 vs A 侧脚本结论，逐项一致
    fresh = recompute(root)
    script_map = {c.get("check"): bool(c.get("pass")) for c in checks}
    mismatch = sorted(k for k in CHECKS_EXPECT if script_map.get(k) != fresh[k][0])
    detail_b = {k: fresh[k][0] for k in CHECKS_EXPECT}
    crit.append(_criterion(
        "A2_two_impl_agree",
        not mismatch and len(script_map) >= len(CHECKS_EXPECT),
        "独立重算与巡检器结论逐项一致（6/6）",
        "不一致项=%s 独立重算=%s" % (mismatch, detail_b)))

    # A3 指纹可复现
    fp_now = _sha16_of_root(root)
    crit.append(_criterion(
        "A3_fingerprint_repro",
        bool(stored.get("fingerprint")) and stored.get("fingerprint") == fp_now,
        "重算指纹 == 存证指纹 %s" % fp_now,
        "stored=%s recomputed=%s" % (stored.get("fingerprint"), fp_now)))

    # A4 巡检结论本身必须全过（任何一项红 → 本任务红）
    red = [c.get("check") for c in checks if not c.get("pass")]
    crit.append(_criterion(
        "A4_audit_all_pass",
        bool(checks) and not red,
        "巡检 0 项 FAIL",
        "FAIL 项=%s" % red))

    verdict = "PASS" if all(c["ok"] for c in crit) else "FAIL"
    failed = [c["id"] for c in crit if not c["ok"]]
    att = None
    if verdict == "FAIL":
        if "A0_evidence_usable" in failed:
            att = _attribute("AUDIT_UNUSABLE", "巡检脚本没跑出可解析结果（脚本丢了/被改坏/超时）",
                             "先单独跑 python3 %s 看它到底报什么" % AUDIT_SCRIPT_REL, failed)
        elif "A4_audit_all_pass" in failed:
            att = _attribute("AUDIT_RED", "巡检抓到真违规：%s" % red,
                             "按红项修文件：①多/少 md ②进度表述挪回进度报告 ③模型设计文档补条款 ④补齐非空", failed)
        elif "A1_script_self_consistent" in failed:
            att = _attribute("SCRIPT_INCONSISTENT", "巡检器自己的 fail 计数/退出码/逐项结论对不上",
                             "巡检器逻辑被改坏了：按 6 项检查名核对 main() 的 chk 调用", failed)
        elif "A2_two_impl_agree" in failed:
            att = _attribute("TWO_IMPL_DISAGREE", "独立重算与巡检器结论不一致：%s" % mismatch,
                             "两把评估标尺的正则/词表/名单裂了，先对齐口径再复验", failed)
        elif "A3_fingerprint_repro" in failed:
            att = _attribute("FINGERPRINT_MISMATCH", "证据指纹与盘上重算不一致 = 采证后文件被改过",
                             "重跑 round 重新采证，勿手改 evidence.json", failed)
        else:
            att = _attribute("CRITERIA_FAILED", "以下判据未过：%s" % ", ".join(failed),
                             "按 FAIL 判据逐条修后复验", failed)
    return verdict, crit, att


# ================================================================== 议程
def _agenda(verdict, attribution):
    target = "A0..A4 全 PASS 且 巡检 0 项 FAIL、指纹可复现"
    if verdict == "PASS":
        return {"title": "把 four-docs-audit 设成文档交付闸门（每次改四份 md 后必跑）",
                "why": "本轮巡检器结论 + 独立重算 6/6 一致，反例证明它能点名抓错，可以当闸门用",
                "how": "bash 08-实验线/evolve-loop/run-audit.sh   （round + negative 一条命令）",
                "artifact": "evolve-loop/runs/round-four-docs-audit-*/round.json",
                "verdict_target": target, "est_s": 10}
    a = attribution or {"code": "UNKNOWN", "fix": "人工排查", "cause": ""}
    return {"title": "修掉 four-docs-audit 的失败归因 %s 并复验一轮" % a["code"],
            "why": a.get("cause", ""),
            "how": "%s；然后 bash 08-实验线/evolve-loop/run-audit.sh 复验到 %s" % (a.get("fix", ""), target),
            "artifact": "evolve-loop/runs/round-four-docs-audit-*/round.json",
            "verdict_target": "上轮 FAIL 的判据转 PASS 且指纹可复现", "est_s": 10}


# ================================================================== 落账
def write_round_audit(round_dir, payload, log_lines):
    os.makedirs(round_dir, exist_ok=True)
    with open(os.path.join(round_dir, "round.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    with open(os.path.join(round_dir, "round.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    meta = AUDIT_META[TASK_AUDIT]
    rec = {
        "ts": now(), "kind": "experiment",
        "id": "closed-loop-audit-%s" % os.path.basename(round_dir),
        "task": TASK_AUDIT,
        "hypothesis": meta["hypothesis"], "change": meta["change"],
        "metric": {c["id"]: ("PASS" if c["ok"] else "FAIL") for c in payload.get("criteria", [])},
        "verdict": payload.get("verdict"),
        "artifact": os.path.relpath(os.path.join(round_dir, "round.json"), WS),
        "sources": [os.path.relpath(os.path.join(round_dir, "evidence.json"), WS),
                    os.path.relpath(os.path.join(round_dir, "round.json"), WS)],
        "est_s": 15, "actual_s": payload.get("actual_s"),
    }
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


# ================================================================== round
def cmd_round(args):
    t0 = dt.datetime.now()
    script = args.script or AUDIT_SCRIPT
    round_dir = os.path.join(RUNS, "round-%s-%s" % (
        TASK_AUDIT, dt.datetime.now().strftime("%Y%m%d-%H%M%S")))
    if os.path.exists(round_dir):
        round_dir += "-%d" % os.getpid()

    ev = collect_audit_evidence(script, args.doc_root)
    os.makedirs(round_dir, exist_ok=True)
    with open(os.path.join(round_dir, "evidence.json"), "w", encoding="utf-8") as f:
        json.dump(ev, f, ensure_ascii=False, indent=1)

    run = ev["run"]
    log = ["[%s] closed_loop_audit ROUND task=%s" % (now(), TASK_AUDIT),
           "  script   = %s" % script,
           "  doc_root = %s （只读；巡检器自己不改任何文件）" % ev["doc_root"],
           "  [执行] 巡检退出码=%s 耗时=%ss 检查项=%d  fail=%s  指纹=%s"
           % (run.get("exit_code"), run.get("elapsed_s"), len(ev.get("script_checks", [])),
              ev.get("script_fail_count"), ev.get("fingerprint"))]
    for c in ev.get("script_checks", []):
        log.append("     %s %-28s %s" % ("✅" if c.get("pass") else "❌", c.get("check"),
                                         (c.get("detail") or "")[:110]))

    stored = load_json(os.path.join(round_dir, "evidence.json"), {})
    verdict, criteria, attribution = judge_audit_evidence(stored, script, ev["doc_root"])
    log.append("  [判据] verdict=%s" % verdict)
    for c in criteria:
        log.append("     %s %-26s %s  (want=%s got=%s)"
                   % ("✓" if c["ok"] else "✗", c["id"], "PASS" if c["ok"] else "FAIL", c["want"], c["got"]))
    if attribution:
        log.append("  [归因] %s :: %s" % (attribution["code"], attribution["cause"]))
    ag = _agenda(verdict, attribution)
    with open(os.path.join(round_dir, "next-agenda.json"), "w", encoding="utf-8") as f:
        json.dump(ag, f, ensure_ascii=False, indent=1)
    log.append("  [议程] 下一项：%s" % ag["title"])

    actual_s = round((dt.datetime.now() - t0).total_seconds(), 3)
    payload = {
        "task": TASK_AUDIT, "criteria_target": "A0..A4",
        "verdict": verdict, "criteria": criteria, "attribution": attribution,
        "next_agenda": ag, "evidence": ev, "actual_s": actual_s,
        "judge_kind": "two_impl_crosscheck", "self_eval_used_as_pass": False,
        "doc_root": ev["doc_root"], "script": script,
    }
    write_round_audit(round_dir, payload, log)
    log.append("  [落账] %s  actual_s=%ss" % (os.path.relpath(round_dir, WS), actual_s))
    with open(os.path.join(round_dir, "round.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log))
    print("\nROUND %s  (%s / A0..A4)  artifacts=%s"
          % (verdict, TASK_AUDIT, os.path.relpath(round_dir, WS)))
    return 0 if verdict == "PASS" else 1


def cmd_judge(args):
    art = args.artifact
    if art and art.endswith("round.json"):
        payload = load_json(art, {})
        ev = payload.get("evidence") or load_json(
            os.path.join(os.path.dirname(art), "evidence.json"), {})
    else:
        ev = load_json(art, {})
    verdict, criteria, att = judge_audit_evidence(
        ev, args.script or ev.get("script") or AUDIT_SCRIPT, args.doc_root or ev.get("doc_root"))
    print("JUDGE %s · task=%s doc_root=%s" % (verdict, TASK_AUDIT, ev.get("doc_root")))
    for c in criteria:
        print("  %s %-26s %s  (want=%s got=%s)"
              % ("✓" if c["ok"] else "✗", c["id"], "PASS" if c["ok"] else "FAIL", c["want"], c["got"]))
    if att:
        print("  归因 %s :: %s" % (att["code"], att["cause"]))
    return 0 if verdict == "PASS" else 1


# ================================================================== 反例夹具（只在 /tmp 造）
def make_fixture(base, name, mutate, src_root=None):
    """在 /tmp 造一份"工作区镜像副本"：<d>/ 下放四份 md + 09-运维工具/四份文件巡检.py。
    巡检器按 __file__ 推导 ROOT=<d>，所以整份副本可独立跑，真文件一个字节不动。"""
    src_root = src_root or REAL_DOC_ROOT
    d = os.path.join(base, name)
    tools = os.path.join(d, "09-运维工具")
    os.makedirs(tools, exist_ok=True)
    for f in DOCS.values():
        s = os.path.join(src_root, f)
        if os.path.isfile(s):
            shutil.copy2(s, os.path.join(d, f))
    shutil.copy2(AUDIT_SCRIPT, os.path.join(tools, os.path.basename(AUDIT_SCRIPT_REL)))
    if mutate:
        mutate(d)
    return d


def _append_line(d, doc, line):
    with open(os.path.join(d, DOCS[doc]), "a", encoding="utf-8") as f:
        f.write("\n" + line + "\n")


def _latest_round_dir():
    """最近一次 four-docs-audit 的 round 目录（只读；反例⑦ 拿它复制一份 evidence 来篡改）。"""
    try:
        cands = sorted((os.path.join(RUNS, d) for d in os.listdir(RUNS)
                        if d.startswith("round-%s-" % TASK_AUDIT)), reverse=True)
    except OSError:
        return None
    for c in cands:
        if os.path.isfile(os.path.join(c, "evidence.json")):
            return c
    return None


def cmd_negative(args):
    """反例对照：在生产副本上人造违规，逐条确认巡检器**判 FAIL 且点名是哪一项**。
    全部只在 /tmp 副本上做；跑完默认清理干净。"""
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    base = args.fixture_base or tempfile.mkdtemp(prefix="four-docs-audit-%s-" % ts)
    os.makedirs(base, exist_ok=True)
    cases, all_ok = [], True

    def run_case(name, d, expect_red, want_verdict="FAIL"):
        nonlocal all_ok
        rec = run_audit(os.path.join(d, "09-运维工具", os.path.basename(AUDIT_SCRIPT_REL)))
        body = rec.get("json") or {}
        checks = body.get("checks", [])
        red = [c.get("check") for c in checks if not c.get("pass")]
        verd = "PASS" if (rec.get("exit_code") == 0 and body.get("fail") == 0) else "FAIL"
        hit = all(x in red for x in expect_red) if expect_red else (not red)
        # B 侧独立重算也必须看到同一批红项（双实现一致 → 不是脚本自己认死理）
        fresh = recompute(d)
        red_b = sorted(k for k, v in fresh.items() if not v[0])
        agree = sorted(red) == red_b
        ok = (verd == want_verdict) and hit and agree
        all_ok = all_ok and ok
        item = {"case": name, "dir": d, "verdict": verd, "expected_verdict": want_verdict,
                "red_checks": red, "expected_red": list(expect_red),
                "points_at_expected": bool(hit), "two_impl_agree": bool(agree),
                "exit_code": rec.get("exit_code"), "script_fail": body.get("fail"),
                "detail": {c.get("check"): c.get("detail") for c in checks},
                "ok": bool(ok)}
        cases.append(item)
        print("  case=%-24s -> %-4s  红项=%s  期望红=%s  点名对=%s  双实现一致=%s  => %s"
              % (name, verd, red, list(expect_red), bool(hit), bool(agree), "OK" if ok else "BAD"))
        return item

    print("NEGATIVE CONTROLS · four-docs-audit（反例只在 /tmp 副本上造，真文件不动）")
    print("  fixture_base = %s" % base)

    # 正对照：干净副本必须 PASS（证明"永远 FAIL"也是假的）
    run_case("positive-clean", make_fixture(base, "positive-clean", None), [], "PASS")

    # 反例①：根目录多放一个 .md（真新建第五份 md）
    def _add_md(d):
        with open(os.path.join(d, "临时草稿-第五份.md"), "w", encoding="utf-8") as f:
            f.write("# 临时多出来的第五份 md\n" * 40)
    run_case("extra-md-in-root", make_fixture(base, "extra-md-in-root", _add_md),
             ["①根目录严格4份md"])
    # 反例②：往设计文档副本里塞一行进度
    run_case("progress-in-general",
             make_fixture(base, "progress-in-general",
                          lambda d: _append_line(d, "设计文档", "完成度 = 99%")),
             ["②设计文档无进度表述"])
    # 反例③：删掉模型设计文档里的一个同步条款（"两套语言"）
    def _drop_clause(d):
        # ★ 2026-11-09 修「夹具失锚」：
        #   旧夹具拿 "两套语言" 当锚点，但它**只在模型设计文档里出现、设计文档里已经没有**了
        #   （文档演进导致）。巡检项③的判据是 `k in 设计文档 and k not in 模型设计文档`，
        #   锚点不在设计文档 ⇒ 把模型设计文档里的它改成 XX 根本不改变判定 ⇒ 反例被判 BAD（假阴）。
        #   改用「两边都在」的锚点，且**运行时校验**：锚点若再次失锚就直接报错，
        #   不许悄悄退化成"改了但没效果"。
        anchor = "超稀疏"
        z = open(os.path.join(d, DOCS["设计文档"]), encoding="utf-8").read()
        if anchor not in z:
            raise RuntimeError(
                f"反例夹具失锚：锚点 {anchor!r} 不在 {DOCS['设计文档']} 里，"
                f"巡检项③的判定 {anchor!r} in 设计文档 恒为 False，此反例已失去鉴别力。"
                f"请换一个两边都出现的 MODEL_CLAUSES 词。")
        p = os.path.join(d, DOCS["模型设计文档"])
        txt = open(p, encoding="utf-8").read()
        if anchor not in txt:
            raise RuntimeError(f"反例夹具失锚：锚点 {anchor!r} 不在 {DOCS['模型设计文档']} 里，改不动。")
        open(p, "w", encoding="utf-8").write(txt.replace(anchor, "超XX"))
    run_case("clause-dropped-in-model",
             make_fixture(base, "clause-dropped-in-model", _drop_clause),
             ["③模型条款两边同步"])
    # 反例④：进度表述塞进模型设计文档
    run_case("progress-in-model",
             make_fixture(base, "progress-in-model",
                          lambda d: _append_line(d, "模型设计文档", "总进度：42.0%")),
             ["②模型设计文档无进度表述"])
    # 反例⑤：把素材库副本清空（凑满四项都被覆盖）
    def _truncate(d):
        open(os.path.join(d, DOCS["素材库"]), "w").close()
    run_case("empty-archive",
             make_fixture(base, "empty-archive", _truncate),
             ["④四份齐全且非空"])

    # 反例⑥：把巡检器自己改坏（fail 计数骗人）→ A1 自洽判据必须抓到
    def _break_script(d):
        p = os.path.join(d, "09-运维工具", os.path.basename(AUDIT_SCRIPT_REL))
        txt = open(p, encoding="utf-8").read()
        open(p, "w", encoding="utf-8").write(txt.replace('if not ok:\n            R["fail"] += 1',
                                                         'if False:\n            R["fail"] += 1'))
    d = make_fixture(base, "broken-checker", _break_script)
    _append_line(d, "设计文档", "完成度 = 88%")     # 造真违规，但让脚本把 fail 计数吞掉
    ev = collect_audit_evidence(os.path.join(d, "09-运维工具", os.path.basename(AUDIT_SCRIPT_REL)), d)
    v, crit, att = judge_audit_evidence(ev, os.path.join(d, "09-运维工具", os.path.basename(AUDIT_SCRIPT_REL)), d)
    bad = [c["id"] for c in crit if not c["ok"]]
    ok = (v == "FAIL") and ("A1_script_self_consistent" in bad or "A2_two_impl_agree" in bad)
    all_ok = all_ok and ok
    cases.append({"case": "tampered-checker", "dir": d, "verdict": v, "expected_verdict": "FAIL",
                  "red_checks": bad, "expected_red": ["A1_script_self_consistent|A2_two_impl_agree"],
                  "points_at_expected": ok, "two_impl_agree": "A2_two_impl_agree" not in bad,
                  "ok": ok, "attribution": (att or {}).get("code")})
    print("  case=%-24s -> %-4s  红判据=%s  => %s"
          % ("tampered-checker", v, bad, "OK" if ok else "BAD"))

    # 反例⑦：篡改证据 json 里的指纹（不改任何真文件，只改一份复制出来的 evidence）
    rd = _latest_round_dir()
    if rd:
        tmp_ev = os.path.join(base, "tampered-evidence.json")
        src_ev = os.path.join(rd, "evidence.json")
        if os.path.isfile(src_ev):
            body = json.load(open(src_ev, encoding="utf-8"))
            body["fingerprint"] = ("0" if str(body.get("fingerprint", "0"))[:1] != "0" else "1") + \
                str(body.get("fingerprint", "0"))[1:]
            with open(tmp_ev, "w", encoding="utf-8") as f:
                json.dump(body, f, ensure_ascii=False)
            v, crit, att = judge_audit_evidence(body, body.get("script") or AUDIT_SCRIPT,
                                                body.get("doc_root"))
            bad = [c["id"] for c in crit if not c["ok"]]
            ok = (v == "FAIL") and ("A3_fingerprint_repro" in bad)
            all_ok = all_ok and ok
            cases.append({"case": "tampered-evidence-fingerprint", "dir": tmp_ev, "verdict": v,
                          "expected_verdict": "FAIL", "red_checks": bad,
                          "expected_red": ["A3_fingerprint_repro"],
                          "points_at_expected": ok, "ok": ok,
                          "attribution": (att or {}).get("code")})
            print("  case=%-32s -> %-4s  红判据=%s  => %s"
                  % ("tampered-evidence-fingerprint", v, bad, "OK" if ok else "BAD"))

    summary = {
        "ts": now(), "task": TASK_AUDIT, "fixture_base": base,
        "base_in_tmp": base.startswith("/tmp"),
        "cases": cases,
        "cases_total": len(cases),
        "negative_total": sum(1 for c in cases if c.get("expected_verdict") == "FAIL"),
        "negative_caught": sum(1 for c in cases
                               if c.get("expected_verdict") == "FAIL" and c.get("ok")),
        "positive_control_pass": any(c["case"] == "positive-clean" and c["verdict"] == "PASS" and c["ok"]
                                     for c in cases),
        "all_cases_ok": bool(all_ok),
        "real_files_untouched": True,
    }
    out_dir = RUNS
    os.makedirs(out_dir, exist_ok=True)
    out_p = os.path.join(out_dir, "negative-audit-%s.json" % ts)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    neg_n = summary["negative_total"]
    print("\nNEGATIVE %s  （%d/%d 反例被抓且点名到位，正对照=%s）  -> %s"
          % ("PASS" if all_ok else "FAIL", summary["negative_caught"], neg_n,
             summary["positive_control_pass"], os.path.relpath(out_p, WS)))

    # 落账（追加式，不覆盖任何旧记录）
    rec = {"ts": now(), "kind": "experiment",
           "id": "closed-loop-audit-negative-%s" % ts, "task": "negative-audit",
           "hypothesis": "四份文件巡检器会被人造违规判 FAIL 并点名是哪一项，且干净副本判 PASS（不是橡皮章）",
           "change": "反例夹具全部在 /tmp 副本上造（多放 md / 塞进度 / 删条款 / 清空文件 / 改坏巡检器），真文件不动",
           "metric": {"caught": summary["negative_caught"], "total": neg_n,
                      "positive_control": summary["positive_control_pass"]},
           "verdict": "PASS" if all_ok else "FAIL",
           "artifact": os.path.relpath(out_p, WS), "sources": [os.path.relpath(out_p, WS)],
           "est_s": 20, "actual_s": None}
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
    """列出闭环当前注册到的全部任务类型（跨三个模块）——一眼看出巡检确实在册。"""
    rows = []
    for t in getattr(cl, "TASKS", ()):
        rows.append(("closed_loop.py", t, "base/ckpt/leak 三套", "python3 closed_loop.py round --task %s" % t))
    try:
        import closed_loop_ext as ext
        for t in getattr(ext, "EXT_TASKS", ()):
            rows.append(("closed_loop_ext.py", t, "扩展两套",
                         "python3 closed_loop_ext.py round --task %s" % t))
    except Exception as e:
        rows.append(("closed_loop_ext.py", "<import failed: %s>" % e.__class__.__name__, "", ""))
    for t in AUDIT_TASKS:
        rows.append(("closed_loop_audit.py", t, "四份文件巡检接入（本卡）",
                     "python3 closed_loop_audit.py round"))
    print("闭环已注册任务 %d 种：" % len(rows))
    for mod, t, why, how in rows:
        print("  · %-24s  模块=%-20s %-22s 跑法: %s" % (t, mod, why, how))
    return 0


# ================================================================== main
def main():
    p = argparse.ArgumentParser(description="四份文件巡检 → 迭代闭环任务 four-docs-audit")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("round", help="跑一轮：执行巡检 → 双实现判据 → 归因 → 议程 → 落账")
    r.add_argument("--script", default=None, help="巡检脚本路径（缺省 09-运维工具/四份文件巡检.py）")
    r.add_argument("--doc-root", default=None, help="文档根（缺省按脚本位置推导；反例才用到）")

    j = sub.add_parser("judge", help="只做外部复核（另起进程重算）")
    j.add_argument("--artifact", required=True, help="round.json 或 evidence.json")
    j.add_argument("--script", default=None)
    j.add_argument("--doc-root", default=None)

    n = sub.add_parser("negative", help="反例对照（/tmp 副本上造违规）")
    n.add_argument("--fixture-base", default=None, help="夹具根（缺省 mktemp 到 /tmp）")
    n.add_argument("--keep", action="store_true", help="保留夹具目录（默认跑完删）")

    sub.add_parser("tasks", help="列出闭环已注册的全部任务类型")

    a = p.parse_args()
    if a.cmd == "round":
        return cmd_round(a)
    if a.cmd == "judge":
        return cmd_judge(a)
    if a.cmd == "negative":
        return cmd_negative(a)
    return cmd_tasks(a)


if __name__ == "__main__":
    sys.exit(main())
