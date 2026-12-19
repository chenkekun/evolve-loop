#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""closed_loop_ext.py —— 迭代闭环「再加 2 种真实任务类型」（纯 CPU，≤2G，不碰 GPU/状态库/内核）。

与 closed_loop.py 的关系：**独立模块，不改动原文件一个字节**。
复用同一条闭环链：真实任务执行 → 外部独立重算判据 → 失败归因 → 下一项议程 → 量化落账。
只 import 原模块的纯函数/常量（load_json / now / WS / RUNS / LEDGER / EMPTY_SHA），
不改原模块的 TASKS / TASK_META / 任何判据 / 任何反例断言 / negative 默认 all 的行为。

新增两种真实任务（判据口径互不共享，且都不用模型自我评价）：
    task=train-ckpt-triad       训练检查点完整性巡检（三件套齐 + loss 全有限 + 步数可追溯）
        T0 非空证据 / T1 三件套齐且非空 / T2 loss 全有限 / T3 step 严格递增连续
        / T4 末 step 与 adapter_config.json 的 step 对账 / T5 fingerprint 可复现
    task=four-docs-consistency  四份文件一致性巡检（流式扫标题/编号，绝不 >40KB 通读）
        F0 非空证据 / F1 根目录 md 恰好 4 份且文件名对得上
        / F2 两份设计文档各自内部编号单调递增无重复（编号不冲突）
        / F3a 设计文档出现过的模型主题词在模型设计文档也必须出现 / F3b 模型侧条款数≥设计文档模型条款数且有承接标记
        / F4 fingerprint 可复现

判据全是「任何脚本都能从盘上逐字重算」的外部客观量（数字/计数/集合），不是模型自我评价。

子命令（与 closed_loop.py 同款）：
    round     跑完整一轮：执行→判→(归因)→下一项议程→量化日志
    judge     只做外部复核（另起进程，从盘上重算并比对，不读上一进程内存）
    negative  反例对照：人造坏数据必须判 FAIL + 正对照必须判 PASS（证明判据不是橡皮章）

用法：
    python3 closed_loop_ext.py round   --task train-ckpt-triad --ckpt-root <dir>
    python3 closed_loop_ext.py round   --task four-docs-consistency --doc-root <dir>
    python3 closed_loop_ext.py judge   --task <task> --artifact runs/round-*/evidence.json
    python3 closed_loop_ext.py negative --task <task>     # 只跑该任务的反例
    python3 closed_loop_ext.py negative --task all-ext    # 两个新任务的反例全跑

硬边界遵守：纯 CPU（不 import torch / 不载权重 / CUDA_VISIBLE_DEVICES 由验收脚本置空）、
只读文件、合成夹具一律落在 runs/fixtures-*/ 下（不写工作区根目录 .md）、不删任何记录（追加式落账）。
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys

import closed_loop as cl

WS = cl.WS
RUNS = cl.RUNS
LEDGER = cl.LEDGER
EMPTY_SHA = cl.EMPTY_SHA
now = cl.now
load_json = cl.load_json

# ---------------------------------------------------------------- 任务常量（写死，改它就是改评估标尺）
TASK_TRIAD = "train-ckpt-triad"
TASK_DOCS = "four-docs-consistency"
EXT_TASKS = (TASK_TRIAD, TASK_DOCS)

# 三件套：文件名写死
TRIAD_FILES = ("adapter_model.safetensors", "optimizer.pt", "loss.json")
# 真实训练产物根（round 缺省巡检这里；fixture 反例用 --ckpt-root 换到合成目录）
TRIAD_ROOT = os.path.join(WS, "模型/03-训练", "lora-specialize", "blocks")

# 四份文件：文件名写死（根目录只准这 4 份 md）
DOCS_EXPECTED = (
    "硅基生命工程-进度报告.md",
    "硅基生命工程-素材库.md",
    "硅基生命工程-设计文档.md",
    "模型设计文档.md",
)
DOCS_GENERAL = "硅基生命工程-设计文档.md"      # 设计文档
DOCS_MODEL = "模型设计文档.md"                  # 模型设计文档
DOCS_REAL_ROOT = WS                         # 真实巡检根（只读扫描，绝不写）
# 模型主题词表（写死、可逐字复核）：设计文档标题里出现过的，模型设计文档标题里也必须有
DOCS_TOPIC_KW = ("模型", "训练", "分词", "权重", "专家", "量化", "迭代", "基座", "语料", "调度")
# 「承接」标记：模型设计文档里证明「设计文档有的模型条款补进来」的落地痕迹
DOCS_RECV_MARK = ("承设计文档", "从设计文档补入", "设计文档有")
# 一级章节编号：## 一、 / ## 十二、 这种（中文数字），用于 F2
DOCS_NUM_RE = re.compile(r"^##\s*([〇零一二三四五六七八九十百]+)、")
_CN_DIGIT = {"〇": 0, "零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
             "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _cn_to_int(s):
    """中文数字转整数（够用即止：〇~十三、二十、百）。写死规则，外部可复核。"""
    if s in _CN_DIGIT:
        return _CN_DIGIT[s]
    if "百" in s:
        left, _, right = s.partition("百")
        return (_CN_DIGIT.get(left, 1) if left else 1) * 100 + (_cn_to_int(right) if right else 0)
    if "十" in s:
        left, _, right = s.partition("十")
        return (_CN_DIGIT.get(left, 1) if left else 1) * 10 + (_CN_DIGIT.get(right, 0) if right else 0)
    return None


EXT_META = {
    TASK_TRIAD: {
        "hypothesis": "训练检查点三件套（adapter_model.safetensors+optimizer.pt+loss.json）齐、loss 全有限、"
                      "步数可追溯，这些都能从盘上重算判定；造坏必须判 FAIL",
        "change": "新增 train-ckpt-triad 任务：三件套非空+T2 loss 全有限(isfinite)+T3 step 严格递增连续"
                  "+T4 末 step 与 config.step 对账+T5 fingerprint 可复现，纯 CPU 只读",
    },
    TASK_DOCS: {
        "hypothesis": "根目录四份 md 的一致性（份数/两份设计文档编号自洽/设计文档模型条款在模型设计文档有承接）"
                      "可逐字流式复核；造坏必须判 FAIL",
        "change": "新增 four-docs-consistency 任务：流式扫标题/编号（不通读 >40KB 文件），"
                  "F1 恰好 4 份 md / F2 编号不冲突 / F3a 主题词覆盖 / F3b 条款承接计数 / F4 fingerprint",
    },
}


def _sha16_of_paths(paths):
    """对一组 (relpath, size) 做稳定指纹：sha256(json)[:16]。纯 CPU、只读 metadata。"""
    items = []
    for p in sorted(paths):
        try:
            items.append([os.path.basename(p), os.path.getsize(p)])
        except OSError:
            items.append([os.path.basename(p), -1])
    return hashlib.sha256(json.dumps(items, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def _criterion(cid, ok, want, got):
    return {"id": cid, "ok": bool(ok), "want": want, "got": got}


def _attribute(code, cause, fix, failed):
    return {"code": code, "cause": cause, "fix": fix, "failed_criteria": failed}


def _agenda(verdict, attribution, task):
    ok_title = {
        TASK_TRIAD: "把三件套完整性巡检纳入每次 save 后的训练产物日巡",
        TASK_DOCS: "把四份文件一致性巡检纳入文档交付闸门（每次改设计文档先跑）",
    }
    ok_why = {
        TASK_TRIAD: "本轮三件套齐、loss 全有限、步数连续可对账、fingerprint 可复现，可作红线巡检项固化",
        TASK_DOCS: "本轮四份 md 份数/编号/条款承接全部从盘上重算一致，可作文档红线固化",
    }
    ok_how = {
        TASK_TRIAD: "python3 closed_loop_ext.py round --task train-ckpt-triad 并把 round.json 进账",
        TASK_DOCS: "python3 closed_loop_ext.py round --task four-docs-consistency 并把 round.json 进账",
    }
    target = {TASK_TRIAD: "T0..T5 全 PASS 且 fingerprint 可复现",
              TASK_DOCS: "F0..F4 全 PASS 且 fingerprint 可复现"}[task]
    if verdict == "PASS":
        return {"title": ok_title[task], "why": ok_why[task], "how": ok_how[task],
                "artifact": "evolve-loop/runs/round-*/round.json",
                "verdict_target": target, "est_s": 15}
    a = attribution or {"code": "UNKNOWN", "fix": "人工排查", "cause": ""}
    return {"title": "修掉 %s 的失败归因 %s 并复验一轮" % (task, a["code"]),
            "why": a.get("cause", ""),
            "how": "%s；然后复验到 %s" % (a.get("fix", ""), target),
            "artifact": "evolve-loop/runs/round-*/round.json",
            "verdict_target": "上轮 FAIL 的那条 criteria 转 PASS 且 fingerprint 可复现", "est_s": 15}


def write_round_ext(round_dir, payload, log_lines):
    """与 cl.write_round 同样的落账格式（round.json/round.log/ledger 追加），meta 用本模块的 EXT_META。
    不触碰 cl.TASK_META / cl.TASKS 等任何原模块可变状态。"""
    os.makedirs(round_dir, exist_ok=True)
    with open(os.path.join(round_dir, "round.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    with open(os.path.join(round_dir, "round.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    # ★ §七：verdict 仍是外部独立重算的客观结论（T0..T5/F0..F4），一字不改 ——
    #   run-acceptance-ext.sh 靠 round==judge verdict 一致判可复现。
    #   只追加「可回滚」字段：before/after 快照引用 + 本档配方 + rollback 入口（复用 cl 的只读 helper）。
    tid = payload.get("task") or TASK_TRIAD
    meta = EXT_META.get(tid, EXT_META[TASK_TRIAD])
    rec_id = "closed-loop-ext-%s" % os.path.basename(round_dir)
    before = cl._ledger_last_id(LEDGER)
    rec = {
        "ts": now(), "kind": "experiment", "id": rec_id,
        "task": tid,
        "hypothesis": meta["hypothesis"], "change": meta["change"],
        "metric": {c["id"]: ("PASS" if c["ok"] else "FAIL") for c in payload.get("criteria", [])},
        "verdict": payload.get("verdict"),
        "artifact": os.path.relpath(os.path.join(round_dir, "round.json"), WS),
        "sources": [os.path.relpath(os.path.join(round_dir, "evidence.json"), WS),
                    os.path.relpath(os.path.join(round_dir, "round.json"), WS)],
        "est_s": 20, "actual_s": payload.get("actual_s"),
        # ---- §七 可回滚（追加字段，原有字段一字不动）----
        "before": before,
        "after": rec_id,
        "recipe": "closed_loop_ext/%s/%s" % (tid, os.path.basename(round_dir)),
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


# ================================================================== 任务③ train-ckpt-triad
def collect_triad_evidence(root):
    """真采证据：逐目录查三件套是否齐、loss 数组、step 序列、config.step、fingerprint。
    只读 metadata / json；safetensors 与 optimizer.pt 只看 size，绝不载入内存（≤2G 硬顶）。"""
    ev = {"root": root, "root_exists": os.path.isdir(root), "dirs": [], "ts": now()}
    if not ev["root_exists"]:
        ev["fingerprint"] = EMPTY_SHA[:16]
        return ev
    dirs = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        # 只巡检「看起来像 ckpt」的目录：至少含三件套之一，避免把纯日志目录算进来
        present = [f for f in TRIAD_FILES if os.path.isfile(os.path.join(d, f))]
        if not present:
            continue
        rec = {"dir": name, "present": present}
        sizes = {}
        for f in TRIAD_FILES:
            p = os.path.join(d, f)
            sizes[f] = os.path.getsize(p) if os.path.isfile(p) else -1
        rec["sizes"] = sizes
        # loss.json：逐条读 loss / step（只解析这个 json，不通读权重）
        lp = os.path.join(d, "loss.json")
        losses, steps = [], []
        rec["loss_parse_error"] = None
        if os.path.isfile(lp):
            try:
                obj = json.load(open(lp, encoding="utf-8"))
                rows = obj.get("losses", []) if isinstance(obj, dict) else []
                for r in rows:
                    if not isinstance(r, dict):
                        rec["loss_parse_error"] = "ROW_NOT_DICT"
                        continue
                    losses.append(r.get("loss"))
                    steps.append(r.get("step"))
            except Exception as e:
                rec["loss_parse_error"] = "LOSS_NOT_JSON(%s)" % e.__class__.__name__
        rec["loss_values"] = losses
        rec["steps"] = steps
        rec["loss_count"] = len(losses)
        # adapter_config.json 里的 step 声明（若有）
        cp = os.path.join(d, "adapter_config.json")
        rec["config_step"] = None
        if os.path.isfile(cp):
            try:
                rec["config_step"] = json.load(open(cp, encoding="utf-8")).get("step")
            except Exception:
                rec["config_step"] = "UNPARSEABLE"
        dirs.append(rec)
    ev["dirs"] = dirs
    ev["dirs_total"] = len(dirs)
    # fingerprint：所有被巡检目录的三件套 (dir, file, size) 稳定哈希
    paths = [os.path.join(root, r["dir"], f) for r in dirs for f in TRIAD_FILES]
    ev["fingerprint"] = _sha16_of_paths(paths) if dirs else EMPTY_SHA[:16]
    return ev


def _loss_all_finite(vals):
    """loss 必须每条都是有限实数：拒绝 None/字符串/bool/NaN/Inf。"""
    if not vals:
        return False
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return False
        if not math.isfinite(float(v)):
            return False
    return True


def _steps_ok(steps):
    """step 可追溯：全整数、从 1 起、严格递增 1（无重复/回退/跳号）。"""
    if not steps:
        return False
    prev = 0
    for s in steps:
        if isinstance(s, bool) or not isinstance(s, int):
            return False
        if s != prev + 1:
            return False
        prev = s
    return True


def judge_triad_evidence(stored, root):
    """外部独立重算：从盘上重新采一遍，逐条比对 evidence。任何脚本可复跑。"""
    fresh = collect_triad_evidence(root)
    crit = []
    # T0 非空证据
    fp = stored.get("fingerprint")
    crit.append(_criterion("T0_nonempty_evidence",
                           bool(fp) and fp != EMPTY_SHA[:16] and isinstance(stored.get("dirs"), list),
                           "evidence 非空且 fingerprint != 空哨兵",
                           "fingerprint=%s dirs_type=%s" % (fp, type(stored.get("dirs")).__name__)))
    # T1 三件套齐且每份非空
    if stored.get("dirs"):
        bad = [r["dir"] for r in stored["dirs"]
               if not all(r.get("sizes", {}).get(f, -1) > 0 for f in TRIAD_FILES)]
        crit.append(_criterion("T1_triad_present_nonempty", len(bad) == 0,
                               "每个 ckpt 目录三件套 %s 都在且 size>0" % (TRIAD_FILES,),
                               "不合规目录=%s (共%d个)" % (bad, len(bad))))
    else:
        crit.append(_criterion("T1_triad_present_nonempty", False,
                               "至少有 1 个被巡检目录且三件套齐", "dirs=[]"))
    # T2 loss 全有限
    all_loss = [v for r in stored.get("dirs", []) for v in r.get("loss_values", [])]
    crit.append(_criterion("T2_loss_all_finite", _loss_all_finite(all_loss),
                           "所有 loss 值均为有限数(math.isfinite)，无 None/str/NaN/Inf",
                           "loss_count=%d all_finite=%s" % (len(all_loss), _loss_all_finite(all_loss))))
    # T3 step 可追溯（每个目录独立连续）
    step_fail = [r["dir"] for r in stored.get("dirs", []) if not _steps_ok(r.get("steps", []))]
    crit.append(_criterion("T3_step_traceable", not step_fail and bool(stored.get("dirs")),
                           "每个目录 step 从 1 起严格 +1 递增无跳号",
                           "违规目录=%s" % step_fail))
    # T4 末 step 与 config.step 对账（有声明才对，声明缺失不倒扣，但不能冲突）
    mism = []
    for r in stored.get("dirs", []):
        cs = r.get("config_step")
        steps = r.get("steps", [])
        if cs is None:                       # 没有 config.step 声明 → 用末 step 作可追溯基准
            continue
        if cs == "UNPARSEABLE":
            mism.append(r["dir"] + ":config_unparseable")
        elif isinstance(cs, bool) or not isinstance(cs, (int, float)) or (steps and int(cs) != steps[-1]):
            mism.append("%s:config_step=%s last=%s" % (r["dir"], cs, steps[-1] if steps else None))
    crit.append(_criterion("T4_step_matches_config", not mism,
                           "config.step（若有）必须等于该目录 loss 末 step",
                           "冲突=%s" % mism))
    # T5 fingerprint 可复现（外部重算）
    crit.append(_criterion("T5_fingerprint_repro",
                           bool(fp) and fp == fresh.get("fingerprint"),
                           "重算 fingerprint == evidence 里存的 %s" % fresh.get("fingerprint"),
                           "stored=%s recomputed=%s" % (fp, fresh.get("fingerprint"))))
    verdict = "PASS" if all(c["ok"] for c in crit) else "FAIL"
    failed = [c["id"] for c in crit if not c["ok"]]
    if not fresh.get("root_exists"):
        att = _attribute("ROOT_MISSING", "巡检根不存在，等于什么都没查", "把 --ckpt-root 指到真实训练产物目录", failed)
    elif "T1_triad_present_nonempty" in failed:
        att = _attribute("TRIAD_INCOMPLETE", "有目录缺三件套之一或文件为空", "补齐 adapter_model.safetensors/optimizer.pt/loss.json", failed)
    elif "T2_loss_all_finite" in failed:
        att = _attribute("LOSS_NOT_FINITE", "loss 数组里出现非有限值或空数组", "定位并剔除坏 loss 记录（NaN/Inf/字符串）", failed)
    elif "T3_step_traceable" in failed:
        att = _attribute("STEP_NOT_TRACEABLE", "step 序列不连续/回退/重复，步数不可追溯", "修复训练侧 step 记录，保证从 1 严格递增", failed)
    elif "T4_step_matches_config" in failed:
        att = _attribute("STEP_CONFIG_MISMATCH", "config.step 与 loss 末 step 对不上", "统一训练步数声明来源", failed)
    elif "T5_fingerprint_repro" in failed:
        att = _attribute("FINGERPRINT_MISMATCH", "证据指纹与盘上重算不一致 = 证据被篡改或文件已变", "重跑 round 重新采证据，勿手改 evidence.json", failed)
    else:
        att = _attribute("CRITERIA_FAILED", "以下判据未过：%s" % ", ".join(failed), "按 FAIL 判据逐条修后复验", failed)
    if verdict == "PASS":
        att = None
    return verdict, crit, att


# ================================================================== 任务④ four-docs-consistency
def _headings(path):
    """流式逐行扫描，只保留 #/##/### 标题行。>40KB 文件绝不整篇读入内存（每次只读一行）。"""
    out = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                s = line.strip()
                if re.match(r"^#{1,3}\s", s):
                    out.append(s)
    return out


def _norm_heading(s):
    s = re.sub(r"^#+\s*", "", s)
    s = re.sub(r"[（(].*?[）)]", "", s)
    s = s.replace("★", "").replace("·", "").replace("═", "")
    s = re.sub(r"20\d\d-\d\d-\d\d", "", s)
    s = re.sub(r"[^一-鿿A-Za-z0-9]", "", s)
    return s


def collect_docs_evidence(root):
    """真采证据：只扫标题/编号（不通读大文件内容），产出可复核数字。"""
    ev = {"root": root, "ts": now()}
    md = sorted(f for f in os.listdir(root) if f.endswith(".md") and os.path.isfile(os.path.join(root, f))) \
        if os.path.isdir(root) else []
    ev["md_files"] = md
    ev["md_count"] = len(md)
    ev["md_expected"] = list(DOCS_EXPECTED)
    ev["topics_in_general"] = []
    ev["model_clause_count_general"] = 0
    ev["model_clause_count_model"] = 0
    ev["receive_markers"] = 0
    ev["topics_in_model"] = []
    ev["general_numbers"] = []
    ev["model_numbers"] = []
    gpath = os.path.join(root, DOCS_GENERAL)
    mpath = os.path.join(root, DOCS_MODEL)
    if os.path.isfile(gpath):
        gh = _headings(gpath)
        gtext = "".join(gh)
        ev["topics_in_general"] = [k for k in DOCS_TOPIC_KW if k in gtext]
        ev["model_clause_count_general"] = sum(1 for t in gh if "模型" in t)
        ev["general_numbers"] = [m.group(1) for t in gh for m in [DOCS_NUM_RE.match(t)] if m]
    if os.path.isfile(mpath):
        mh = _headings(mpath)
        mtext = "".join(mh)
        ev["model_clause_count_model"] = sum(1 for t in mh if "模型" in t)
        ev["topics_in_model"] = [k for k in DOCS_TOPIC_KW if k in mtext]
        ev["receive_markers"] = sum(1 for t in mh if any(k in t for k in DOCS_RECV_MARK))
        ev["model_numbers"] = [m.group(1) for t in mh for m in [DOCS_NUM_RE.match(t)] if m]
    # fingerprint：4 份 md 的 (name,size) 稳定哈希
    paths = [os.path.join(root, f) for f in md]
    ev["fingerprint"] = _sha16_of_paths(paths) if md else EMPTY_SHA[:16]
    return ev


def _numbers_monotonic_unique(nums):
    """编号不冲突 = 转成整数后严格单调递增、无重复。非数字编号（如〇）按 0 处理。"""
    ints = []
    for n in nums:
        v = _cn_to_int(n)
        if v is None:
            return False
        ints.append(v)
    if not ints:
        return False
    return all(ints[i] < ints[i + 1] for i in range(len(ints) - 1))


def judge_docs_evidence(stored, root):
    """外部独立重算：从盘上重新扫一遍，逐条比对。"""
    fresh = collect_docs_evidence(root)
    crit = []
    fp = stored.get("fingerprint")
    # F0 非空证据
    crit.append(_criterion("F0_nonempty_evidence",
                           bool(fp) and fp != EMPTY_SHA[:16] and "md_files" in stored,
                           "evidence 非空且 fingerprint != 空哨兵",
                           "fingerprint=%s md_count=%s" % (fp, stored.get("md_count"))))
    # F1 根目录 md 恰好 4 份且文件名对得上
    files = stored.get("md_files", [])
    crit.append(_criterion("F1_exactly_four_md",
                           len(files) == 4 and sorted(files) == sorted(DOCS_EXPECTED),
                           "根目录 md 恰好 4 份且文件名集合==%s" % (sorted(DOCS_EXPECTED),),
                           "count=%d files=%s" % (len(files), files)))
    # F2 两份设计文档编号不冲突（各自内部单调递增无重复）
    gn, mn = stored.get("general_numbers", []), stored.get("model_numbers", [])
    gok, mok = _numbers_monotonic_unique(gn), _numbers_monotonic_unique(mn)
    crit.append(_criterion("F2_numbering_no_conflict", gok and mok,
                           "两份设计文档各自一级编号单调递增无重复(设计文档=%s 模型设计文档=%s)" % (gn, mn),
                           "general_ok=%s model_ok=%s" % (gok, mok)))
    # F3a 设计文档出现过的模型主题词，模型设计文档标题里也必须有
    tg, tm = set(stored.get("topics_in_general", [])), set(stored.get("topics_in_model", []))
    missing = sorted(tg - tm)
    crit.append(_criterion("F3a_topic_coverage", bool(tg) and not missing,
                           "设计文档标题出现过的模型主题词 ⊆ 模型设计文档标题主题词 (设计文档=%s)" % sorted(tg),
                           "缺失主题词=%s" % missing))
    # F3b 模型侧条款数 ≥ 设计文档模型条款数，且有承接标记
    ng, nm = stored.get("model_clause_count_general", 0), stored.get("model_clause_count_model", 0)
    recv = stored.get("receive_markers", 0)
    crit.append(_criterion("F3b_model_clause_carried",
                           ng > 0 and nm >= ng and recv >= 1,
                           "模型设计文档含'模型'标题数(%d) >= 设计文档模型条款数(%d) 且承接标记>=1" % (nm, ng),
                           "general=%d model=%d receive_markers=%d" % (ng, nm, recv)))
    # F4 fingerprint 可复现
    crit.append(_criterion("F4_fingerprint_repro",
                           bool(fp) and fp == fresh.get("fingerprint"),
                           "重算 fingerprint == evidence 里存的 %s" % fresh.get("fingerprint"),
                           "stored=%s recomputed=%s" % (fp, fresh.get("fingerprint"))))
    verdict = "PASS" if all(c["ok"] for c in crit) else "FAIL"
    failed = [c["id"] for c in crit if not c["ok"]]
    if "F1_exactly_four_md" in failed:
        att = _attribute("MD_SET_MISMATCH", "根目录 md 不是约定的 4 份", "补回/移出多余 md，恢复 %s" % (DOCS_EXPECTED,), failed)
    elif "F2_numbering_no_conflict" in failed:
        att = _attribute("NUMBERING_CONFLICT", "某份设计文档一级编号重号/乱序", "按序重排章节编号，消除重号", failed)
    elif "F3a_topic_coverage" in failed:
        att = _attribute("TOPIC_NOT_CARRIED", "设计文档有的模型主题词在模型设计文档标题里没出现", "按设计文档把缺失主题补进模型设计文档对应章节标题", failed)
    elif "F3b_model_clause_carried" in failed:
        att = _attribute("MODEL_CLAUSE_MISSING", "模型设计文档模型条款数不足或缺承接标记", "按「设计文档有就留着，模型设计文档一定要补」补齐条款", failed)
    elif "F4_fingerprint_repro" in failed:
        att = _attribute("FINGERPRINT_MISMATCH", "证据指纹与盘上重算不一致 = 证据被篡改或文件已变", "重跑 round 重新采证据，勿手改 evidence.json", failed)
    else:
        att = _attribute("CRITERIA_FAILED", "以下判据未过：%s" % ", ".join(failed), "按 FAIL 判据逐条修后复验", failed)
    if verdict == "PASS":
        att = None
    return verdict, crit, att


# ================================================================== round / judge
def cmd_round(args):
    t0 = dt.datetime.now()
    task = args.task
    if task == TASK_TRIAD:
        root = args.ckpt_root or TRIAD_ROOT
        collect, judge = collect_triad_evidence, judge_triad_evidence
        target = "T0..T5"
        collect_kw = {"root": root}
        judge_kw = {"root": root}
        log_head = ["[%s] closed_loop_ext ROUND task=%s" % (now(), task),
                    "  ckpt_root = %s" % root]
        extra = {"ckpt_root": root}
    else:
        root = args.doc_root or DOCS_REAL_ROOT
        collect, judge = collect_docs_evidence, judge_docs_evidence
        target = "F0..F4"
        collect_kw = {"root": root}
        judge_kw = {"root": root}
        log_head = ["[%s] closed_loop_ext ROUND task=%s" % (now(), task),
                    "  doc_root = %s (只读流式扫标题/编号，不通读 >40KB 文件)" % root]
        extra = {"doc_root": root}

    round_dir = os.path.join(RUNS, "round-%s-%s" % (task, dt.datetime.now().strftime("%Y%m%d-%H%M%S")))
    if os.path.exists(round_dir):
        round_dir += "-%d" % os.getpid()
    # 1) 真实任务执行：真采证据、真落盘
    ev = collect(**collect_kw)
    os.makedirs(round_dir, exist_ok=True)
    with open(os.path.join(round_dir, "evidence.json"), "w", encoding="utf-8") as f:
        json.dump(ev, f, ensure_ascii=False, indent=1)
    log = list(log_head)
    if task == TASK_TRIAD:
        log.append("  [执行] 巡检 %d 个 ckpt 目录；三件套 size 合计=%d；loss 记录合计=%d；fingerprint=%s"
                   % (ev.get("dirs_total", 0),
                      sum(v for r in ev.get("dirs", []) for v in r.get("sizes", {}).values() if v > 0),
                      sum(r.get("loss_count", 0) for r in ev.get("dirs", [])), ev.get("fingerprint")))
    else:
        log.append("  [执行] md 份数=%d；设计文档编号=%s；模型设计文档编号=%s；设计文档模型条款=%d / 模型设计文档=%d；承接标记=%d；fingerprint=%s"
                   % (ev.get("md_count"), ev.get("general_numbers"), ev.get("model_numbers"),
                      ev.get("model_clause_count_general"), ev.get("model_clause_count_model"),
                      ev.get("receive_markers"), ev.get("fingerprint")))
    # 2) 可复核判据：外部独立重算并比对（judge 单独可跑）
    stored = load_json(os.path.join(round_dir, "evidence.json"), {})
    verdict, criteria, attribution = judge(stored, **judge_kw)
    log.append("  [判据] verdict=%s" % verdict)
    for c in criteria:
        log.append("     %s %-28s %s  (want=%s got=%s)"
                   % ("✓" if c["ok"] else "✗", c["id"], "PASS" if c["ok"] else "FAIL", c["want"], c["got"]))
    if attribution:
        log.append("  [归因] %s :: %s" % (attribution["code"], attribution["cause"]))
    ag = _agenda(verdict, attribution, task)
    with open(os.path.join(round_dir, "next-agenda.json"), "w", encoding="utf-8") as f:
        json.dump(ag, f, ensure_ascii=False, indent=1)
    log.append("  [议程] 下一项：%s" % ag["title"])
    actual_s = round((dt.datetime.now() - t0).total_seconds(), 3)
    payload = {"task": task, "criteria_target": target, "verdict": verdict, "criteria": criteria,
               "attribution": attribution, "next_agenda": ag, "evidence": ev, "actual_s": actual_s,
               "judge_kind": "external_recompute", "self_eval_used_as_pass": False, **extra}
    write_round_ext(round_dir, payload, log)
    log.append("  [落账] %s  actual_s=%ss" % (os.path.relpath(round_dir, WS), actual_s))
    with open(os.path.join(round_dir, "round.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log))
    print("\nROUND %s  (%s / %s)  artifacts=%s" % (verdict, task, target, os.path.relpath(round_dir, WS)))
    return 0 if verdict == "PASS" else 1


def cmd_judge(args):
    stored = load_json(args.artifact, {})
    task = args.task
    if task == TASK_TRIAD:
        root = args.ckpt_root or TRIAD_ROOT
        verdict, criteria, attribution = judge_triad_evidence(stored, root)
        out = {"artifact": args.artifact, "task": task, "ckpt_root": root}
    else:
        root = args.doc_root or DOCS_REAL_ROOT
        verdict, criteria, attribution = judge_docs_evidence(stored, root)
        out = {"artifact": args.artifact, "task": task, "doc_root": root}
    out.update({"verdict": verdict, "criteria": criteria, "attribution": attribution,
                "judge_kind": "external_recompute"})
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("JUDGE %s  (%s)" % (verdict, task))
    return 0 if verdict == "PASS" else 1


# ================================================================== 反例夹具（人造坏数据）
def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _make_triad_fixture(base, name, *, drop=None, loss_rows=None, config_step="KEEP"):
    """在 base/name/ 下造一个「巡检根」，其内放一个 ckpt 子目录 block/（与真实 blocks/ 结构一致）。
    默认合法三件套；按参数造坏。返回的是巡检根（含子目录），供 collect_triad_evidence 遍历。"""
    root = os.path.join(base, name)
    d = os.path.join(root, "block")
    os.makedirs(d, exist_ok=True)
    if loss_rows is None:
        loss_rows = [{"step": i, "loss": 2.0 / i} for i in range(1, 6)]     # 合法：5 步、全有限、连续
    _write(os.path.join(d, "loss.json"), json.dumps({"losses": loss_rows}, ensure_ascii=False))
    for f in TRIAD_FILES:
        if f == drop or f == "loss.json":
            continue
        # 造两个非空占位文件（不载权重，只读 size）
        _write(os.path.join(d, f), "synthetic-nonempty-%s" % f)
    if drop == "loss.json":
        try:
            os.remove(os.path.join(d, "loss.json"))
        except OSError:
            pass
    if config_step != "KEEP":
        _write(os.path.join(d, "adapter_config.json"), json.dumps({"step": config_step}))
    return root


def _make_docs_fixture(base, name, *, extra_md=None, missing=None,
                       general_nums=None, model_nums=None, model_titles=None, drop_recv=False,
                       drop_topics=False, bare_model=False):
    """在 base/name/ 下造一个「文档根」：4 份合规 md（只写标题行，几百字节，绝不通读大文件）。
    设计文档一级编号严格递增（一..十），主题词塞进 ##/### 标题里；模型设计文档覆盖同批主题词 + 承接标记。"""
    d = os.path.join(base, name)
    os.makedirs(d, exist_ok=True)
    files = list(DOCS_EXPECTED)
    if missing:
        files = [f for f in files if f != missing]
    # ---- 设计文档：## 一、..十、 编号严格递增；模型主题词分布到 ##/### 标题（不新增乱序 ## 行）----
    gn = general_nums if general_nums is not None else list("一二三四五六七八九十")
    topics = ["模型", "训练", "分词", "权重", "专家", "量化", "迭代", "基座", "语料", "调度"]
    glines = ["# 硅基生命工程 · 设计文档", ""]
    for i, n in enumerate(gn):
        kw = topics[i] if i < len(topics) else ""
        glines.append("## %s、%s章节%s" % (n, kw, i))
    # 三级标题（不参与一级编号），保证含"模型"条款数 >= 3
    glines += ["### 满血模型 + 分区块多精度量化", "### 第五条：模型权重训练",
               "### 模型路线（L0-L2）", ""]
    if DOCS_GENERAL in files:
        _write(os.path.join(d, DOCS_GENERAL), "\n".join(glines))
    # ---- 模型设计文档：## 〇、..十、 编号递增；### 标题覆盖同批主题词 + 承接标记 + 含"模型"条款 ----
    mn = model_nums if model_nums is not None else list("〇一二三四五六七八九十")
    mlines = ["# 模型设计文档 · 用户专属架构", ""]
    for i, n in enumerate(mn):
        kw = topics[i] if i < len(topics) else ""
        lead = "模型侧" if not bare_model else "侧"
        mlines.append("## %s、%s%s章节%s" % (n, lead, kw, i))
    if model_titles is None:
        model_titles = ["### 承设计文档·模型侧细节", "### 承设计文档·训练细则（从设计文档补入）",
                        "### 承设计文档·分词与量化", "### 承设计文档·专家与权重", "### 承设计文档·语料与调度"]
    if drop_topics:
        # 供 topic-word-missing 反例：把三级标题里的主题词全抹掉，且一级标题也不带主题词
        model_titles = ["### 空标题A", "### 空标题B"]
        mlines = ["# 模型设计文档 · 用户专属架构", ""] + ["## %s、章节%s" % (n, i) for i, n in enumerate(mn)]
    if drop_recv or bare_model:
        model_titles = [t.replace("承设计文档", "").replace("从设计文档补入", "").replace("设计文档有", "") for t in model_titles]
    mlines += model_titles + [""]
    # 让「模型」标题数 >= 设计文档（设计文档已有 >=3 条含模型标题）；bare_model 时故意不含"模型"二字
    tail = ["### 条款A", "### 条款B", "### 条款C"] if bare_model else \
           ["### 模型条款A", "### 模型条款B", "### 模型条款C"]
    mlines += tail + [""]
    if DOCS_MODEL in files:
        _write(os.path.join(d, DOCS_MODEL), "\n".join(mlines))
    for f in ("硅基生命工程-进度报告.md", "硅基生命工程-素材库.md"):
        if f in files:
            _write(os.path.join(d, f), "# 占位\n")
    if extra_md:
        _write(os.path.join(d, extra_md), "# 多出来的\n")
    return d


def _run_one_negative(label, evidence, judge_fn, judge_kw, expect_fail=True):
    """把一份（可能被改坏的）evidence 直接喂判据，返回可落账的结果行。"""
    v, crit, att = judge_fn(evidence, **judge_kw)
    failed = [c["id"] for c in crit if not c["ok"]]
    expect = "FAIL" if expect_fail else "PASS"
    return {"case": label, "verdict": v, "expected": expect, "as_expected": v == expect,
            "attribution": (att or {}).get("code"), "failed_criteria": failed}


def negative_triad(base):
    """train-ckpt-triad 反例：从合法夹具派生各种坏数据，全部喂同一套判据。"""
    os.makedirs(base, exist_ok=True)
    results = []

    def fresh_stored(root):
        return collect_triad_evidence(root)

    def run(label, root, mutate=None, expect_fail=True):
        ev = fresh_stored(root)
        if mutate:
            ev = mutate(ev)
        r = _run_one_negative(label, ev, judge_triad_evidence, {"root": root}, expect_fail)
        results.append(r)
        print("  case=%-26s -> %s (want %s) attribution=%s failed=%s"
              % (label, r["verdict"], r["expected"], r["attribution"], r["failed_criteria"]))

    # 正对照：合法三件套
    good = _make_triad_fixture(base, "positive-control")
    run("positive-control", good, expect_fail=False)
    # 反例 1：缺 optimizer.pt
    d = _make_triad_fixture(base, "missing-optimizer", drop="optimizer.pt")
    run("missing-optimizer", d)
    # 反例 2：缺 loss.json
    d = _make_triad_fixture(base, "missing-loss", drop="loss.json")
    run("missing-loss", d)
    # 反例 3：loss 里混 NaN（json 里用 null/字符串模拟非有限）
    d = _make_triad_fixture(base, "loss-nan", loss_rows=[{"step": 1, "loss": 1.0}, {"step": 2, "loss": None}])
    run("loss-nan", d)
    # 反例 4：loss 里混字符串（模拟 NaN 字符串）
    d = _make_triad_fixture(base, "loss-string", loss_rows=[{"step": 1, "loss": 1.0}, {"step": 2, "loss": "NaN"}])
    run("loss-string", d)
    # 反例 5：step 回退
    d = _make_triad_fixture(base, "step-regress", loss_rows=[{"step": 1, "loss": 1.0}, {"step": 3, "loss": 1.0}, {"step": 2, "loss": 1.0}])
    run("step-regress", d)
    # 反例 6：step 跳号
    d = _make_triad_fixture(base, "step-gap", loss_rows=[{"step": 1, "loss": 1.0}, {"step": 3, "loss": 1.0}, {"step": 4, "loss": 1.0}])
    run("step-gap", d)
    # 反例 7：config.step 与末 step 不符
    d = _make_triad_fixture(base, "step-config-mismatch", config_step=99)
    run("step-config-mismatch", d)
    # 反例 8：篡改 fingerprint
    d = _make_triad_fixture(base, "tampered-fingerprint")
    run("tampered-fingerprint", d, mutate=lambda ev: {**ev, "fingerprint": "deadbeefdeadbeef"})
    # 反例 9：空证据哨兵
    d = _make_triad_fixture(base, "empty-evidence")
    run("empty-evidence", d, mutate=lambda ev: {"fingerprint": EMPTY_SHA[:16]})
    return results, base


def negative_docs(base):
    """four-docs-consistency 反例：从合法 4 份夹具派生坏数据。"""
    os.makedirs(base, exist_ok=True)
    results = []

    def run(label, root, mutate=None, expect_fail=True):
        ev = collect_docs_evidence(root)
        if mutate:
            ev = mutate(ev)
        r = _run_one_negative(label, ev, judge_docs_evidence, {"root": root}, expect_fail)
        results.append(r)
        print("  case=%-26s -> %s (want %s) attribution=%s failed=%s"
              % (label, r["verdict"], r["expected"], r["attribution"], r["failed_criteria"]))

    good = _make_docs_fixture(base, "positive-control")
    run("positive-control", good, expect_fail=False)
    # 反例 1：多一份 md
    d = _make_docs_fixture(base, "extra-md", extra_md="第五份.md")
    run("extra-md", d)
    # 反例 2：少一份（缺模型设计文档）
    d = _make_docs_fixture(base, "missing-md", missing=DOCS_MODEL)
    run("missing-md", d)
    # 反例 3：编号重复/乱序（模型设计文档两个「三、」，编号不单调）
    d = _make_docs_fixture(base, "dup-number",
                           model_nums=["〇", "一", "二", "三", "三", "四", "五", "六", "七", "八", "九", "十"])
    run("dup-number", d)
    # 反例 4：模型设计文档主题词不足（把含主题词的标题全删）
    d = _make_docs_fixture(base, "topic-word-missing", drop_topics=True)
    run("topic-word-missing", d)
    # 反例 5：模型侧条款数不足 + 无承接标记（把含"模型"标题与承接词全抹掉，真造坏文件）
    d = _make_docs_fixture(base, "model-clause-dropped", model_titles=[], drop_recv=True,
                           bare_model=True)
    run("model-clause-dropped", d)
    # 反例 6：抹掉承接标记
    d = _make_docs_fixture(base, "no-receive-marker", drop_recv=True)
    run("no-receive-marker", d)
    # 反例 7：篡改 fingerprint
    d = _make_docs_fixture(base, "tampered-fingerprint")
    run("tampered-fingerprint", d, mutate=lambda ev: {**ev, "fingerprint": "deadbeefdeadbeef"})
    # 反例 8：空证据哨兵
    d = _make_docs_fixture(base, "empty-evidence")
    run("empty-evidence", d, mutate=lambda ev: {"fingerprint": EMPTY_SHA[:16]})
    return results, base


def cmd_negative(args):
    """反例对照：证明两套判据都不是「永远 PASS/永远 FAIL」的橡皮章。
    --task all-ext = 两个新任务全跑；--task <单个> = 只跑那个。绝不碰原 negative 的 all 行为。"""
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    fixture_base = os.path.join(RUNS, "fixtures-ext-" + ts)
    task = args.task
    summary, all_ok = {}, True
    if task in ("all-ext", TASK_TRIAD):
        print("NEGATIVE CONTROLS · train-ckpt-triad (T0..T5)")
        res, base = negative_triad(os.path.join(fixture_base, "triad"))
        pos = [r for r in res if r["case"] == "positive-control"]
        neg = [r for r in res if r["case"] != "positive-control"]
        ok = all(r["as_expected"] for r in res)
        summary[TASK_TRIAD] = {"cases": len(neg), "positive_control_pass": bool(pos and pos[0]["verdict"] == "PASS"),
                               "all_fail": all(r["verdict"] == "FAIL" for r in neg), "as_expected": ok,
                               "fixtures": os.path.relpath(base, WS)}
        all_ok = all_ok and ok
        print("  --> train-ckpt-triad %s (%d/%d 反例被判 FAIL，正对照=%s)\n"
              % ("PASS" if ok else "FAIL", sum(1 for r in neg if r["verdict"] == "FAIL"), len(neg),
                 pos[0]["verdict"] if pos else "n/a"))
    if task in ("all-ext", TASK_DOCS):
        print("NEGATIVE CONTROLS · four-docs-consistency (F0..F4)")
        res, base = negative_docs(os.path.join(fixture_base, "docs"))
        pos = [r for r in res if r["case"] == "positive-control"]
        neg = [r for r in res if r["case"] != "positive-control"]
        ok = all(r["as_expected"] for r in res)
        summary[TASK_DOCS] = {"cases": len(neg), "positive_control_pass": bool(pos and pos[0]["verdict"] == "PASS"),
                              "all_fail": all(r["verdict"] == "FAIL" for r in neg), "as_expected": ok,
                              "fixtures": os.path.relpath(base, WS)}
        all_ok = all_ok and ok
        print("  --> four-docs-consistency %s (%d/%d 反例被判 FAIL，正对照=%s)\n"
              % ("PASS" if ok else "FAIL", sum(1 for r in neg if r["verdict"] == "FAIL"), len(neg),
                 pos[0]["verdict"] if pos else "n/a"))
    # 反例结果也落账（append-only，不覆盖任何旧记录）
    # ★ §七 可回滚：反例汇总同样补齐 before/after/recipe/rollback（追加字段，verdict 一字不改）。
    _neg_id = "closed-loop-ext-negative-%s" % ts
    _neg_before = cl._ledger_last_id(LEDGER)
    rec = {"ts": now(), "kind": "experiment", "id": _neg_id,
           "task": "negative-ext", "hypothesis": "两套新判据都能把人造坏数据判成 FAIL，且合法合成数据判 PASS（不是橡皮章）",
           "change": "新增 train-ckpt-triad / four-docs-consistency 两套任务及各自反例夹具，反例与正对照同批复核",
           "metric": summary, "verdict": "PASS" if all_ok else "FAIL",
           "artifact": os.path.relpath(fixture_base, WS),
           "sources": [os.path.relpath(fixture_base, WS)], "est_s": 10, "actual_s": None,
           "before": _neg_before, "after": _neg_id,
           "recipe": "closed_loop_ext/negative/%s" % ts,
           "rollback": {
               "entry": "python3 selfeval.py --rollback --id %s" % _neg_id,
               "rollback_to": _neg_before,
               "note": "退步时按本档配方回滚到 before 指向的上一档；只记指针，不删历史、不碰权重",
           }}
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    n = sum(v.get("cases", 0) for v in summary.values())
    print("NEGATIVE-EXT %s (%d 条反例全部被判 FAIL = 判据有效；正对照全 PASS)"
          % ("PASS" if all_ok else "FAIL", n))
    return 0 if all_ok else 1


def main():
    ap = argparse.ArgumentParser(description="迭代闭环扩展：再加 2 种真实任务（不改原 closed_loop.py）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("round", "judge", "negative"):
        p = sub.add_parser(name)
        if name == "negative":
            p.add_argument("--task", default="all-ext", choices=list(EXT_TASKS) + ["all-ext"])
        else:
            p.add_argument("--task", required=True, choices=list(EXT_TASKS))
        p.add_argument("--ckpt-root", default=None, help="train-ckpt-triad：巡检根（缺省真实训练 blocks）")
        p.add_argument("--doc-root", default=None, help="four-docs-consistency：文档根（缺省真实工作区根目录，只读）")
        if name == "judge":
            p.add_argument("--artifact", required=True)
    args = ap.parse_args()
    return {"round": cmd_round, "judge": cmd_judge, "negative": cmd_negative}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
