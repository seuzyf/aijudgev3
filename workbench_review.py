"""只使用生产记录生成复查提示。离线复测不会替换生产结果。"""
import re
from collections import defaultdict, deque
from sample_store import _similar


def obb_values(note):
    values = dict(re.findall(r'\b(cls|cad|det|exp|diff|tol|conf|max)=([^,;)\s]+)', note or ""))
    for key in tuple(values):
        if key != "cls":
            try:
                values[key] = float(values[key])
            except ValueError:
                del values[key]
    return values


def pct(value):
    return "—" if value is None else f"{value:.1%}"


def deg(value):
    return "—" if value is None else f"{value:g}°"


def reference(o):
    if o["kind"] == "OBB":
        v = obb_values(o["note"])
        confidence = pct(v.get("conf", v.get("max")))
        name = v.get("cls", "未检出" if "max" not in v else "低于阈值")
        return [f"{name}  ·  置信度 {confidence}",
                f"识别 {deg(v.get('det'))}   CAD {deg(v.get('cad'))}",
                f"图像标准 {deg(v.get('exp'))}   偏差 {deg(v.get('diff'))}"]
    if o["score"] is not None:
        # CLS 存的是 OK 概率。即使阈值使结果为 NG，也不能将该值标为 NG 概率。
        p = o["score"]
        t = o["threshold"]
        relation = ""
        if t is not None and pct(p) == pct(t):
            relation = " · " + ("低于" if p < t else "高于" if p > t else "等于") + "阈值"
        return [f"OK 概率 {pct(p)}   NG {pct(1-p)}",
                f"放行阈值 {pct(t)}{relation}"]
    return ["无生产分数"]


def priority(o):
    if o["replay"] in ("OK", "NG") and o["result"] in ("OK", "NG") and o["replay"] != o["result"]:
        return (0, -1, "复测异判")
    reason = o["reason"]
    if reason in ("冲突", "疑似误判", "相似异判"):
        return (0, 0, reason)
    t = o["threshold"]
    if o["kind"] == "OBB":
        v = obb_values(o["note"])
        if "diff" in v and "tol" in v:
            gap = abs(v["diff"] - v["tol"])
            if gap <= 5:
                return (1, gap / 5, "角度临界")
        c = v.get("conf", v.get("max"))
        if c is not None and t is not None and abs(c-t) <= .05000001:
            return (1, abs(c-t)*20, "置信度临界")
        if o["result"] == "NG":
            if "det" in v:
                return (2, 1-(c or 0), "角度超差")
            if "no_expected_angle" in o["note"] or "no_xml" in o["note"]:
                return (3, 0, "缺少标准角")
            return (3, 1-(c or 0), "低置信度" if c is not None else "未检出")
    elif o["score"] is not None and t is not None:
        p = o["score"]
        if abs(p-t) <= .05000001:
            return (1, abs(p-t)*20, "阈值临界")
        if abs(p-.5) <= .10:
            return (2, abs(p-.5), "分类不确定")
        if (p >= .5) != (p >= t):
            return (3, abs(p-t), "阈值改变结论")
    return None


def shortlist(rows):
    # 一张图有多条窗口记录时，定位最值得检查的一条，同级优先新记录。
    best = {}
    for o in rows:
        rank = priority(o)
        if rank is None:
            continue
        sid = o["sample"]
        key = (*rank, -o["id"])
        if sid not in best or key < best[sid][0]:
            best[sid] = (key, o["id"], o["result"])
    return sorted(best, key=lambda sid: best[sid][0]), best


def representatives(db, ids, best, fold):
    # 相同器件、问题、结论只展示相似图代表，冲突与人工参照反例全部保留。
    groups = defaultdict(lambda: deque(maxlen=12))
    visible = {}
    for sid in ids:
        rank, oid, result = best[sid]
        if fold and rank[0] != 0:
            category, feature = db.execute("SELECT category,feature FROM samples WHERE id=?", (sid,)).fetchone()
            group = groups[category, rank[2], result]
            if any(_similar(feature, ref) for ref in group):
                continue
            group.append(feature)
        visible[sid] = (oid, rank[2])
    return visible
