from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class CaseFacts:
    diagnoses: list[str]
    vitals: dict[str, str]
    labs: dict[str, str]
    imaging: list[str]
    key_actions: list[str]

    def to_alignment_paragraphs(self) -> list[str]:
        out: list[str] = []
        if self.diagnoses:
            out.append("病例诊断（对齐事实）： " + "；".join(self.diagnoses))
        if self.vitals:
            ordered = ["T", "P", "R", "BP", "SpO₂"]
            parts = [f"{k} {self.vitals[k]}" for k in ordered if k in self.vitals]
            for k, v in self.vitals.items():
                if k not in ordered:
                    parts.append(f"{k} {v}")
            if parts:
                out.append("生命体征（对齐事实）： " + "，".join(parts) + "。")
        if self.labs:
            keys = [
                "血糖",
                "pH",
                "PaO₂",
                "PaCO₂",
                "HCO₃⁻",
                "BE",
                "D-二聚体",
                "WBC",
                "Hb",
                "PLT",
                "Na⁺",
                "K⁺",
                "Cr",
                "BUN",
            ]
            parts = [f"{k} {self.labs[k]}" for k in keys if k in self.labs]
            for k, v in self.labs.items():
                if k not in keys:
                    parts.append(f"{k} {v}")
            if parts:
                out.append("关键检验（对齐事实）： " + "；".join(parts) + "。")
        if self.imaging:
            out.append("关键影像/检查（对齐事实）： " + "；".join(self.imaging) + "。")
        if self.key_actions:
            out.append("关键处置（对齐事实）： " + "；".join(self.key_actions) + "。")
        return out


_RE_FLOAT = r"([0-9]+(?:\.[0-9]+)?)"


def _extract_first(pattern: str, text: str, flags: int = 0) -> str | None:
    m = re.search(pattern, text, flags)
    if not m:
        return None
    return m.group(1).strip()


def extract_case_facts(paragraphs: list[str], diagnoses: list[str] | None = None) -> CaseFacts:
    joined = "\n".join([p.strip() for p in paragraphs if p and p.strip()])
    vitals: dict[str, str] = {}
    labs: dict[str, str] = {}

    t = _extract_first(r"\bT\s*" + _RE_FLOAT + r"\s*℃", joined)
    if t:
        vitals["T"] = f"{t}℃"

    p_rate = _extract_first(r"\bP\s*([0-9]{2,3})\s*次\s*/\s*分", joined)
    if p_rate:
        vitals["P"] = f"{p_rate}次/分"

    r_rate = _extract_first(r"\bR\s*([0-9]{1,3})\s*次\s*/\s*分", joined)
    if r_rate:
        vitals["R"] = f"{r_rate}次/分"

    bp = _extract_first(r"\bBP\s*([0-9]{2,3}\s*/\s*[0-9]{2,3})\s*mmHg", joined)
    if bp:
        vitals["BP"] = f"{bp.replace(' ', '')}mmHg"

    spo2 = _extract_first(r"(?:SpO₂|SpO2)\s*([0-9]{2,3})\s*%?", joined)
    if spo2:
        vitals["SpO₂"] = f"{spo2}%"

    glucose = _extract_first(r"(?:指尖血糖|血糖)\s*[：:]*\s*" + _RE_FLOAT + r"\s*mmol/L", joined)
    if glucose:
        labs["血糖"] = f"{glucose}mmol/L"

    ph = _extract_first(r"\bpH\s*" + _RE_FLOAT, joined, flags=re.IGNORECASE)
    if ph:
        labs["pH"] = ph

    pao2 = _extract_first(r"PaO₂\s*" + _RE_FLOAT + r"\s*mmHg", joined)
    if pao2:
        labs["PaO₂"] = f"{pao2}mmHg"

    paco2 = _extract_first(r"PaCO₂\s*" + _RE_FLOAT + r"\s*mmHg", joined)
    if paco2:
        labs["PaCO₂"] = f"{paco2}mmHg"

    hco3 = _extract_first(r"HCO₃⁻\s*" + _RE_FLOAT + r"\s*mmol/L", joined)
    if hco3:
        labs["HCO₃⁻"] = f"{hco3}mmol/L"

    be = _extract_first(r"\bBE\s*([-+]?[0-9]+(?:\.[0-9]+)?)\s*mmol/L", joined)
    if be:
        labs["BE"] = f"{be}mmol/L"

    d_dimer = _extract_first(r"(?:D\s*[-－]\s*二聚体|D-二聚体)\s*" + _RE_FLOAT + r"\s*mg/L", joined)
    if d_dimer:
        labs["D-二聚体"] = f"{d_dimer}mg/L"

    wbc = _extract_first(r"WBC\s*" + _RE_FLOAT + r"\s*×\s*10(?:\^?9|⁹)\s*/L", joined)
    if wbc:
        labs["WBC"] = f"{wbc}×10^9/L"

    hb = _extract_first(r"\bHb\s*([0-9]{2,3})\s*g/L", joined)
    if hb:
        labs["Hb"] = f"{hb}g/L"

    plt = _extract_first(r"\bPLT\s*([0-9]{2,4})\s*×\s*10(?:\^?9|⁹)\s*/L", joined)
    if plt:
        labs["PLT"] = f"{plt}×10^9/L"

    na = _extract_first(r"Na\s*[+＋]?[：:]*\s*" + _RE_FLOAT + r"\s*mmol/L", joined)
    if na:
        labs["Na⁺"] = f"{na}mmol/L"

    k = _extract_first(r"K\s*[+＋]?[：:]*\s*" + _RE_FLOAT + r"\s*mmol/L", joined)
    if k:
        labs["K⁺"] = f"{k}mmol/L"

    cr = _extract_first(r"\bCr\s*" + _RE_FLOAT + r"\s*μmol/L", joined)
    if cr:
        labs["Cr"] = f"{cr}μmol/L"

    bun = _extract_first(r"\bBUN\s*" + _RE_FLOAT + r"\s*mmol/L", joined)
    if bun:
        labs["BUN"] = f"{bun}mmol/L"

    imaging: list[str] = []
    for line in joined.splitlines():
        t = line.strip()
        if not t:
            continue
        if any(k in t for k in ["CTA", "CT", "MRI", "超声", "心电图", "X线", "DR", "ECG"]):
            if "提示" in t or "示" in t or "考虑" in t:
                imaging.append(t)
            elif t.startswith(("肺动脉", "头颅", "腹部", "下肢")):
                imaging.append(t)
    imaging = _dedupe_keep_order(imaging)[:6]

    key_actions: list[str] = []
    for p in paragraphs:
        s = p.strip()
        if not s:
            continue
        if any(k in s for k in ["吸氧", "无创", "气管插管", "抗凝", "溶栓", "补液", "升压", "静脉泵入", "胰岛素", "抗感染", "手术", "介入", "转运", "监护"]):
            if s.startswith(("急诊处理", "即刻处理", "处理", "治疗", "治疗调整", "病情监测", "监测")) or s.startswith(("①", "②", "③", "④", "⑤")):
                key_actions.append(s)
    key_actions = _dedupe_keep_order(key_actions)[:8]

    return CaseFacts(
        diagnoses=list(diagnoses or []),
        vitals=vitals,
        labs=labs,
        imaging=imaging,
        key_actions=key_actions,
    )


def _dedupe_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for x in items:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out
