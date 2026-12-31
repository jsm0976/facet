"""Generate 12 synthetic, copyright-free 640x420 PNG diagnostic items for `facet vlm-audit`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int, *, korean: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            r"C:\Windows\Fonts\malgun.ttf",
            r"C:\Windows\Fonts\NanumGothic.ttf",
            r"C:\Windows\Fonts\gulim.ttc",
        ]
        if korean
        else [
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\malgun.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


def _make_receipt(path: Path, store: str, items: list[tuple[str, int]], tax: int) -> dict:
    img = Image.new("RGB", (640, 420), "#FFFFFF")
    d = ImageDraw.Draw(img)
    f_title = _load_font(26)
    f_body = _load_font(20)
    f_bold = _load_font(22)
    d.rectangle([40, 24, 600, 396], outline="#CBD5E1", width=2)
    d.text((64, 42), f"RECEIPT — {store}", fill="#0F172A", font=f_title)
    d.line([64, 84, 576, 84], fill="#94A3B8", width=2)
    y = 106
    subtotal = 0
    for name, price in items:
        d.text((68, y), name, fill="#1E293B", font=f_body)
        d.text((460, y), f"${price}", fill="#1E293B", font=f_body)
        subtotal += price
        y += 38
    total = subtotal + tax
    d.line([64, y + 6, 576, y + 6], fill="#94A3B8", width=2)
    d.text((68, y + 22), "TAX", fill="#475569", font=f_body)
    d.text((460, y + 22), f"${tax}", fill="#475569", font=f_body)
    d.text((68, y + 64), "TOTAL DUE", fill="#0F172A", font=f_bold)
    d.text((460, y + 64), f"${total}", fill="#DC2626", font=f_bold)
    img.save(path)
    return {
        "image": path.name,
        "task": "ocr_receipt",
        "prompt": "Read this receipt image and answer ONLY the exact TOTAL DUE amount in dollars (e.g. $42).",
        "expected": f"${total}",
        "meta": {"accepted": [str(total), f"${total}"]},
    }


def _make_bar_chart(path: Path, title: str, bars: list[tuple[str, int]]) -> dict:
    img = Image.new("RGB", (640, 420), "#FFFFFF")
    d = ImageDraw.Draw(img)
    f_title = _load_font(24)
    f_lbl = _load_font(18)
    d.text((48, 28), title, fill="#0F172A", font=f_title)
    d.line([70, 350, 590, 350], fill="#334155", width=2)
    d.line([70, 80, 70, 350], fill="#334155", width=2)
    max_v = max(v for _, v in bars)
    slot = 500 // len(bars)
    colors = ["#2563EB", "#0F766E", "#D97706", "#DC2626", "#7C3AED"]
    for i, (lbl, val) in enumerate(bars):
        bw = 62
        x = 92 + i * slot
        h = int((val / max_v) * 230)
        y = 350 - h
        d.rectangle([x, y, x + bw, 350], fill=colors[i % len(colors)])
        d.text((x + 12, y - 26), str(val), fill="#0F172A", font=f_lbl)
        d.text((x + 10, 362), lbl, fill="#334155", font=f_lbl)
    best_lbl, best_val = max(bars, key=lambda t: t[1])
    img.save(path)
    return {
        "image": path.name,
        "task": "bar_chart",
        "prompt": "Which category has the highest bar in this chart, and what is its numeric value?",
        "expected": f"{best_lbl} {best_val}",
        "meta": {"must_contain": [best_lbl, str(best_val)]},
    }


def _make_table(path: Path, title: str, headers: list[str], rows: list[list[str]], q: str, must: list[str]) -> dict:
    img = Image.new("RGB", (640, 420), "#FFFFFF")
    d = ImageDraw.Draw(img)
    f_title = _load_font(24)
    f_cell = _load_font(19)
    d.text((48, 30), title, fill="#0F172A", font=f_title)
    x0, y0 = 48, 86
    cw = 544 // len(headers)
    rh = 58
    d.rectangle([x0, y0, x0 + cw * len(headers), y0 + rh], fill="#E2E8F0", outline="#64748B", width=2)
    for ci, h in enumerate(headers):
        d.text((x0 + ci * cw + 14, y0 + 18), h, fill="#0F172A", font=f_cell)
    for ri, r in enumerate(rows):
        yy = y0 + (ri + 1) * rh
        bg = "#F8FAFC" if ri % 2 == 1 else "#FFFFFF"
        d.rectangle([x0, yy, x0 + cw * len(headers), yy + rh], fill=bg, outline="#94A3B8", width=1)
        for ci, val in enumerate(r):
            d.text((x0 + ci * cw + 14, yy + 18), val, fill="#1E293B", font=f_cell)
    img.save(path)
    return {
        "image": path.name,
        "task": "table_lookup",
        "prompt": q,
        "expected": " ".join(must),
        "meta": {"must_contain": must},
    }


def _make_korean_doc(path: Path, heading: str, lines: list[str], q: str, must: list[str]) -> dict:
    img = Image.new("RGB", (640, 420), "#FFFDF7")
    d = ImageDraw.Draw(img)
    f_h = _load_font(26, korean=True)
    f_b = _load_font(21, korean=True)
    d.rectangle([36, 28, 604, 392], outline="#CBD5E1", width=2)
    d.text((62, 52), heading, fill="#0F172A", font=f_h)
    d.line([62, 98, 578, 98], fill="#94A3B8", width=2)
    y = 126
    for ln in lines:
        d.text((64, y), ln, fill="#1E293B", font=f_b)
        y += 52
    img.save(path)
    return {
        "image": path.name,
        "task": "korean_doc",
        "prompt": q,
        "expected": " ".join(must),
        "meta": {"must_contain": must},
    }


def build_suite(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = [
        {
            "id": "VLM_REC_01",
            **_make_receipt(out_dir / "rec_01.png", "KOREAN MART", [("Milk", 6), ("Bread", 5), ("Apples", 12), ("Eggs", 8)], 3),
        },
        {
            "id": "VLM_REC_02",
            **_make_receipt(out_dir / "rec_02.png", "CAFE NOVA", [("Latte", 7), ("Sandwich", 11), ("Cake", 9)], 2),
        },
        {
            "id": "VLM_REC_03",
            **_make_receipt(out_dir / "rec_03.png", "TECH SHOP", [("USB Cable", 14), ("Mouse Pad", 19), ("Adapter", 23)], 6),
        },
        {
            "id": "VLM_BAR_01",
            **_make_bar_chart(out_dir / "bar_01.png", "Monthly Units Sold", [("Jan", 42), ("Feb", 68), ("Mar", 95), ("Apr", 74)]),
        },
        {
            "id": "VLM_BAR_02",
            **_make_bar_chart(out_dir / "bar_02.png", "Server Latency (ms)", [("API", 35), ("Auth", 52), ("DB", 84), ("CDN", 29)]),
        },
        {
            "id": "VLM_BAR_03",
            **_make_bar_chart(out_dir / "bar_03.png", "Team Tickets Closed", [("Alpha", 61), ("Beta", 88), ("Gamma", 47), ("Delta", 73)]),
        },
        {
            "id": "VLM_TBL_01",
            **_make_table(
                out_dir / "tbl_01.png",
                "GPU Pricing Table",
                ["Model", "VRAM", "Price"],
                [["A400", "8GB", "$299"], ["S700", "12GB", "$599"], ["X900", "24GB", "$1299"]],
                "According to the table, what is the Price of model S700?",
                ["599"],
            ),
        },
        {
            "id": "VLM_TBL_02",
            **_make_table(
                out_dir / "tbl_02.png",
                "Release Schedule",
                ["Version", "Month", "Owner"],
                [["v1.0", "March", "Min"], ["v2.0", "June", "Jisu"], ["v3.0", "Oct", "Hana"]],
                "Who is the Owner of version v2.0 in this table?",
                ["Jisu"],
            ),
        },
        {
            "id": "VLM_TBL_03",
            **_make_table(
                out_dir / "tbl_03.png",
                "Warehouse Inventory",
                ["SKU", "City", "Stock"],
                [["K-102", "Seoul", "145"], ["K-204", "Busan", "312"], ["K-309", "Daegu", "89"]],
                "What is the Stock count for SKU K-204?",
                ["312"],
            ),
        },
        {
            "id": "VLM_KO_01",
            **_make_korean_doc(
                out_dir / "ko_01.png",
                "회의 안내문",
                ["일시: 2026년 5월 14일 오후 3시", "장소: 공학관 402호 세미나실", "담당자: 박서준 연구원", "안건: 양자화 오류 분석 결과 보고"],
                "문서에 적힌 회의 장소 호수와 담당자 이름을 답하세요.",
                ["402", "박서준"],
            ),
        },
        {
            "id": "VLM_KO_02",
            **_make_korean_doc(
                out_dir / "ko_02.png",
                "견적서 요약",
                ["품목: 서버용 SSD 4TB", "수량: 3개", "합계 금액: 1,450,000원", "납기일: 2026년 6월 30일"],
                "견적서의 합계 금액(숫자)을 답하세요.",
                ["1450000"],
            ),
        },
        {
            "id": "VLM_KO_03",
            **_make_korean_doc(
                out_dir / "ko_03.png",
                "이용 규정 안내",
                ["제1조 (반납 기한): 대여일로부터 7일 이내", "제2조 (연체료): 하루당 500원 부과", "문의 전화: 02-555-8291", "운영 시간: 평일 09:00 ~ 18:00"],
                "제2조에 적힌 하루당 연체료 금액을 답하세요.",
                ["500"],
            ),
        },
    ]
    manifest = out_dir / "vlm_manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/v2.40")
    args = ap.parse_args()
    m = build_suite(Path(args.out_dir))
    print(f"wrote 12 PNGs + manifest to {m}")


if __name__ == "__main__":
    main()
