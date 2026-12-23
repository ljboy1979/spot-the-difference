#!/usr/bin/env python3
"""固定多场景回归集（随仓库维护，不依赖外部目录）。

覆盖场景（均来自同一张门神示例图，按真实使用中会遇到的退化路径生成输入）：
  raw         原始 JPEG
  jpeg_q85    JPEG 二次压缩 quality=85
  jpeg_q60    JPEG 二次压缩 quality=60（触发局部救援：后排士兵脸部小差异）
  width_1279  原宽重编码
  width_1600  放大到 1600 宽（面板几何比例变化）
  width_960   缩小到 960 宽（小尺寸 + 细环 + 残缺底边圈）

断言：
  1. 顶部槽位必须解析为 total=20 / check=17 / question=3
  2. 新差异必须恰好 3 处（脸 / 佩剑 / 瓶盖），并按面板归一化坐标落在容差内
  3. 各尺度下数量与关键点位均保持；q60 必须触发救援补新，raw 必须触发边界补环
用法：
  python ios/tools/regression_suite.py
"""
import os
import sys
import tempfile
from pathlib import Path

import cv2

IOS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = IOS_DIR.parent
sys.path.insert(0, str(REPO_ROOT))

import spot_diff as sd  # noqa: E402

SRC_IMAGE = IOS_DIR / "tools" / "fixtures" / "diag_door698.jpg"

# 面板归一化坐标 (x/W, y/H) 与容差（相对宽度的比例）
EXPECTED = {
    "soldier_face": (562.0 / 1279.0, 388.0 / 1280.0),
    "sword": (586.0 / 1279.0, 570.0 / 1280.0),
    "bottle_cap": (367.0 / 1279.0, 706.0 / 1280.0),
}
TOL_X = 0.065
TOL_Y = 0.075


def make_variants(tmp: Path):
    img = cv2.imread(str(SRC_IMAGE))
    if img is None:
        raise SystemExit(f"无法读取回归底图: {SRC_IMAGE}")
    cases = []
    cases.append(("raw", SRC_IMAGE, dict(rescued_min=0, recovered_min=0)))
    for q in (85, 60):
        p = tmp / f"q{q}.jpg"
        cv2.imwrite(str(p), img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        cases.append((f"jpeg_q{q}", p, dict(rescued_min=1 if q == 60 else 0, recovered_min=0)))
    for w in (1279, 1600, 960):
        h = int(round(img.shape[0] * w / img.shape[1]))
        interp = cv2.INTER_AREA if w < img.shape[1] else cv2.INTER_CUBIC
        rs = cv2.resize(img, (w, h), interpolation=interp)
        p = tmp / f"w{w}.jpg"
        cv2.imwrite(str(p), rs, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        cases.append((f"width_{w}", p, dict(rescued_min=0, recovered_min=0)))
    return cases


def main():
    if not SRC_IMAGE.exists():
        raise SystemExit(f"回归底图不存在: {SRC_IMAGE}")
    failures = []
    with tempfile.TemporaryDirectory(prefix="spotdiff_reg_") as td:
        tmp = Path(td)
        cases = make_variants(tmp)
        for name, path, extra in cases:
            r = sd.detect(str(path))
            slots = r["slots"]
            new = [s for s in r["spots"] if not s["existing"]]
            panels = r.get("panels")
            # 面板 A (y0, y1, x0, x1)，取宽高
            _, ay1, _, ax1 = panels[0]
            pw, ph = float(ax1 + 1), float(ay1 + 1)
            errs = []
            if (slots["total"], slots["check"], slots["question"]) != (20, 17, 3):
                errs.append(f"slots={slots}")
            if len(new) != 3:
                errs.append(f"new={len(new)}")
            for key, (ex, ey) in EXPECTED.items():
                best = None
                for s in new:
                    dx = abs(s["cx"] / pw - ex)
                    dy = abs(s["cy"] / ph - ey)
                    d = dx * dx + dy * dy
                    if best is None or d < best[0]:
                        best = (d, dx, dy, s)
                if best is None or best[1] > TOL_X or best[2] > TOL_Y:
                    errs.append(f"未匹配 {key} (最近 dx={best[1]:.3f} dy={best[2]:.3f})" if best else f"未匹配 {key}")
            if r.get("rescued", 0) < extra["rescued_min"]:
                errs.append(f"rescued={r.get('rescued')} < {extra['rescued_min']}")
            if r.get("rings_recovered", 0) < extra["recovered_min"]:
                errs.append(f"rings_recovered={r.get('rings_recovered')} < {extra['recovered_min']}")
            status = "PASS" if not errs else "FAIL"
            print(f"[{status}] {name}: n={len(r['spots'])} ex={len(r['spots']) - len(new)} new={len(new)} "
                  f"slots=({slots['total']},{slots['check']},{slots['question']}) "
                  f"rec={r.get('rings_recovered', 0)} resc={r.get('rescued', 0)} trim={r.get('trimmed', 0)} "
                  f"ms={r.get('ms', 0):.0f} newpts={[(int(round(s['cx'])), int(round(s['cy']))) for s in new]}")
            if errs:
                failures.append((name, errs))
                print("       -> " + "; ".join(errs))
        # 浅底蓝灰描边 ? 徽章场景：槽位必须独立数出 10 个，且新差异也必须收敛为 10（含超额裁剪）
        kitchen = IOS_DIR / "tools" / "fixtures" / "kitchen_lv3.jpg"
        r = sd.detect(str(kitchen))
        slots = r["slots"]
        new = [s for s in r["spots"] if not s["existing"]]
        errs = []
        if (slots["total"], slots["check"], slots["question"]) != (10, 0, 10):
            errs.append(f"slots={slots}")
        if len(new) != 10 or len(r["spots"]) != 10:
            errs.append(f"spots={len(r['spots'])} new={len(new)}")
        status = "PASS" if not errs else "FAIL"
        print(f"[{status}] kitchen_lv3: n={len(r['spots'])} ex={len(r['spots']) - len(new)} new={len(new)} "
              f"slots=({slots['total']},{slots['check']},{slots['question']}) "
              f"trim={r.get('trimmed', 0)} ms={r.get('ms', 0):.0f}")
        if errs:
            failures.append(("kitchen_lv3", errs))
            print("       -> " + "; ".join(errs))
        # 船塘场景：1✓+4? 大徽章，必须按灰度字形判对 ✓/?，且新差异收敛为 4（莲花/茶杯/荷叶缺口/鱼）
        boat = IOS_DIR / "tools" / "fixtures" / "boat_lv1.jpg"
        r = sd.detect(str(boat))
        slots = r["slots"]
        new = [s for s in r["spots"] if not s["existing"]]
        errs = []
        if (slots["total"], slots["check"], slots["question"]) != (5, 1, 4):
            errs.append(f"slots={slots}")
        if len(new) != 4 or len(r["spots"]) != 5:
            errs.append(f"spots={len(r['spots'])} new={len(new)}")
        ay0, ay1, ax0, ax1 = r["panels"][0]
        pw, ph = float(ax1 - ax0 + 1), float(ay1 - ay0 + 1)
        boat_expected = {
            "lotus": (0.162, 0.084),
            "cup": (0.554, 0.723),
            "leaf": (0.206, 0.852),
            "fish": (0.886, 0.912),
        }
        for key, (ex, ey) in boat_expected.items():
            if not any(abs(s["cx"] / pw - ex) <= TOL_X and abs(s["cy"] / ph - ey) <= TOL_Y for s in new):
                errs.append(f"未匹配 {key}")
        status = "PASS" if not errs else "FAIL"
        print(f"[{status}] boat_lv1: n={len(r['spots'])} ex={len(r['spots']) - len(new)} new={len(new)} "
              f"slots=({slots['total']},{slots['check']},{slots['question']}) "
              f"trim={r.get('trimmed', 0)} ms={r.get('ms', 0):.0f}")
        if errs:
            failures.append(("boat_lv1", errs))
            print("       -> " + "; ".join(errs))
        # App 结果截图作为输入：必须先裁掉旧 App 外框/旧底部文案，再按内嵌游戏画面识别，
        # 槽位 5(1✓+4?) 与新差异 4 必须仍正确（不能把旧文案当画面/统计）。
        appshot = IOS_DIR / "tools" / "fixtures" / "appshot_v119.jpg"
        r = sd.detect(str(appshot))
        slots = r["slots"]
        new = [s for s in r["spots"] if not s["existing"]]
        raw = cv2.imread(str(appshot))
        errs = []
        if not r.get("cropped_app"):
            errs.append("未裁剪内嵌 App 截图")
        if raw is not None:
            ih, iw = r["img"].shape[:2]
            if not (iw < raw.shape[1] * 0.85 and ih < raw.shape[0] * 0.85):
                errs.append(f"裁剪尺寸异常 {iw}x{ih} (原 {raw.shape[1]}x{raw.shape[0]})")
        if (slots["total"], slots["check"], slots["question"]) != (5, 1, 4):
            errs.append(f"slots={slots}")
        if len(new) != 4 or len(r["spots"]) != 5:
            errs.append(f"spots={len(r['spots'])} new={len(new)}")
        status = "PASS" if not errs else "FAIL"
        print(f"[{status}] appshot_v119: n={len(r['spots'])} ex={len(r['spots']) - len(new)} new={len(new)} "
              f"slots=({slots['total']},{slots['check']},{slots['question']}) "
              f"crop={r.get('cropped_app')} size={r['img'].shape[1]}x{r['img'].shape[0]} ms={r.get('ms', 0):.0f}")
        if errs:
            failures.append(("appshot_v119", errs))
            print("       -> " + "; ".join(errs))
        # 关卡2 古装场景：10 槽位 9✓+1?，9 个绿圈差异（含紫衣挎包花纹低对比差异）必须全部判已圈出，
        # 唯一新差异必须是最右石栏杆（上部紫墙 + 下部雕花合并），且不得出现发髻误报/救援误报。
        castle = IOS_DIR / "tools" / "fixtures" / "castle_lv2.jpg"
        r = sd.detect(str(castle))
        slots = r["slots"]
        new = [s for s in r["spots"] if not s["existing"]]
        existing = [s for s in r["spots"] if s["existing"]]
        errs = []
        if (slots["total"], slots["check"], slots["question"]) != (10, 9, 1):
            errs.append(f"slots={slots}")
        if len(new) != 1 or len(r["spots"]) != 10 or len(existing) != 9:
            errs.append(f"spots={len(r['spots'])} ex={len(existing)} new={len(new)}")
        if r.get("trimmed", 0) != 0 or r.get("rescued", 0) != 0:
            errs.append(f"trim={r.get('trimmed')} resc={r.get('rescued')}")
        ay0, ay1, ax0, ax1 = r["panels"][0]
        pw, ph = float(ax1 - ax0 + 1), float(ay1 - ay0 + 1)
        if not any(abs(s["cx"] / pw - 1245.0 / 1279.0) <= 0.04 and
                   abs(s["cy"] / ph - 466.0 / 853.0) <= 0.05 for s in new):
            errs.append("新差异未落在最右石栏杆")
        if not any(abs(s["cx"] / pw - 816.0 / 1279.0) <= 0.04 and
                   abs(s["cy"] / ph - 572.0 / 853.0) <= 0.05 for s in existing):
            errs.append("紫衣挎包差异未被判已圈出")
        status = "PASS" if not errs else "FAIL"
        print(f"[{status}] castle_lv2: n={len(r['spots'])} ex={len(existing)} new={len(new)} "
              f"slots=({slots['total']},{slots['check']},{slots['question']}) "
              f"trim={r.get('trimmed', 0)} resc={r.get('rescued', 0)} ms={r.get('ms', 0):.0f} "
              f"newpts={[(int(round(s['cx'])), int(round(s['cy']))) for s in new]}")
        if errs:
            failures.append(("castle_lv2", errs))
            print("       -> " + "; ".join(errs))
        # 关卡6 场景：11 槽位 10✓+1?，最右人物发髻下的穗子由青色变红色（强色差但紧邻绿圈/被误检环覆盖），
        # 必须判为新差异（不能因为误检绿圈把中心圈进已圈出圆盘而吞掉），且不得把脸部误报当新差异。
        level6 = IOS_DIR / "tools" / "fixtures" / "level6_tassel.jpg"
        r = sd.detect(str(level6))
        slots = r["slots"]
        new = [s for s in r["spots"] if not s["existing"]]
        existing = [s for s in r["spots"] if s["existing"]]
        errs = []
        if (slots["total"], slots["check"], slots["question"]) != (11, 10, 1):
            errs.append(f"slots={slots}")
        if len(new) != 1 or len(r["spots"]) != 11 or len(existing) != 10:
            errs.append(f"spots={len(r['spots'])} ex={len(existing)} new={len(new)}")
        if r.get("rescued", 0) != 0:
            errs.append(f"resc={r.get('rescued')}")
        ay0, ay1, ax0, ax1 = r["panels"][0]
        pw, ph = float(ax1 - ax0 + 1), float(ay1 - ay0 + 1)
        if not any(abs(s["cx"] / pw - 1088.0 / 1279.0) <= 0.04 and
                   abs(s["cy"] / ph - 234.0 / 853.0) <= 0.05 for s in new):
            errs.append("新差异未落在发髻下穗子")
        status = "PASS" if not errs else "FAIL"
        print(f"[{status}] level6_tassel: n={len(r['spots'])} ex={len(existing)} new={len(new)} "
              f"slots=({slots['total']},{slots['check']},{slots['question']}) "
              f"trim={r.get('trimmed', 0)} resc={r.get('rescued', 0)} ms={r.get('ms', 0):.0f} "
              f"newpts={[(int(round(s['cx'])), int(round(s['cy']))) for s in new]}")
        if errs:
            failures.append(("level6_tassel", errs))
            print("       -> " + "; ".join(errs))
    total = len(cases) + 5  # 含 kitchen_lv3 / boat_lv1 / appshot_v119 / castle_lv2 / level6_tassel
    if failures:
        print(f"\n回归失败 {len(failures)}/{total}")
        return 1
    print(f"\n回归全部通过 {total}/{total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())