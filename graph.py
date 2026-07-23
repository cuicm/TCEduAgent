from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from .docx_utils import normalize_case_paragraphs, read_docx_text, write_docx_paragraphs
from .facts import CaseFacts
from .llm import LLMConfig, chat_completions_create
from .rag import GoldKnowledgeBase, ReferenceChunk, ReferenceKnowledgeBase


class TeachState(TypedDict, total=False):
    case_path: str
    case_title: str
    case_paragraphs: list[str]
    case_base_paragraphs: list[str]
    kb: GoldKnowledgeBase
    ref_kb: ReferenceKnowledgeBase
    ref_kbs: dict[str, ReferenceKnowledgeBase]
    output_dir: str
    llm: LLMConfig | None
    gold_path: str
    gold_paragraphs: list[str]
    gold_disease_name: str
    gold_matches_case: bool
    canonical_diagnoses: list[str]
    facts: CaseFacts
    advanced_report: dict
    advanced_report_path: str
    conflict_report: list[str]
    doctor_module: list[str]
    nurse_module: list[str]
    patient_module: list[str]
    reference_titles: list[str]
    output_path: str

NURSE_MODULE_TITLES_DEFAULT: list[str] = [
    "导入案例与思考",
    "一、概述",
    "二、病因与危险因素",
    "三、病情评估",
    "四、急救与护理",
    "五、住院期护理措施",
    "六、出院护理与健康教育",
    "七、知识拓展",
    "推荐阅读文献",
]

NURSE_INTRO_THINK_PROMPTS_DEFAULT: list[str] = [
    "面对此类急危重症患者，护士如何快速识别高危征象并立即启动急救流程？",
    "在治疗关键期，护理团队如何把控核心监测指标并保障用药安全？",
    "住院期到出院后的连续护理中，哪些干预最能降低复发与并发症风险？",
]


def _extract_title(paragraphs: list[str]) -> str:
    if paragraphs:
        return paragraphs[0].strip()
    return "未命名病例"


def _extract_diagnoses(paragraphs: list[str]) -> list[str]:
    diags: list[str] = []
    in_diag = False
    for p in paragraphs:
        if p.startswith("初步诊断"):
            in_diag = True
            tail = p.split("：", 1)[1].strip() if "：" in p else p.split(":", 1)[1].strip() if ":" in p else ""
            if tail:
                diags.append(tail)
            continue
        if in_diag:
            if p in ("诊疗过程", "诊疗过程：") or p.startswith("诊疗过程"):
                break
            if p in ("辅助检查", "辅助检查："):
                break
            t = p.strip()
            if not t:
                continue
            if t[0].isdigit() or t.startswith(("（", "(", "①", "②", "③")):
                diags.append(t)
            elif "、" in t[:4]:
                diags.append(t)
            else:
                diags.append(t)
    cleaned: list[str] = []
    for d in diags:
        d = d.strip().lstrip("：: ")
        if not d:
            continue
        cleaned.append(d)
    return cleaned


def _gold_module_role(text: str) -> str | None:
    normalized = (text or "").strip().replace("：", "").replace(":", "")
    if "医生模块" in normalized:
        return "doctor"
    if "护理模块" in normalized or "护理教学模块" in normalized:
        return "nurse"
    if "患者健康宣教模块" in normalized or "患者宣教模块" in normalized:
        return "patient"
    return None


def _canonical_module_header(header: str) -> str:
    normalized = (header or "").strip().replace("：", "").replace(":", "")
    if "医生模块" in normalized:
        return "医生模块"
    if "护理模块" in normalized or "护理教学模块" in normalized:
        return "护理教学模块"
    if "患者健康宣教模块" in normalized or "患者宣教模块" in normalized:
        return "患者健康宣教模块"
    return (header or "").strip()


def _split_gold_modules(gold_paragraphs: list[str]) -> tuple[list[str], list[str], list[str]]:
    module_starts: dict[str, int] = {}
    for i, p in enumerate(gold_paragraphs):
        role = _gold_module_role(p)
        if role and role not in module_starts:
            module_starts[role] = i

    if {"doctor", "nurse", "patient"} - set(module_starts):
        return [], [], []

    ordered = sorted((idx, role) for role, idx in module_starts.items())
    modules: dict[str, list[str]] = {"doctor": [], "nurse": [], "patient": []}
    for pos, (start_idx, role) in enumerate(ordered):
        end_idx = ordered[pos + 1][0] if pos + 1 < len(ordered) else len(gold_paragraphs)
        modules[role] = gold_paragraphs[start_idx:end_idx]

    doctor = modules["doctor"]
    nurse = modules["nurse"]
    patient = modules["patient"]
    return doctor, nurse, patient


def _parse_llm_paragraphs(text: str) -> list[str]:
    lines = [x.strip() for x in (text or "").splitlines()]
    return [x for x in lines if x]


def _is_structural_heading(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if t in {"导入案例与思考", "知识拓展", "推荐阅读文献", "【推荐阅读文献】"}:
        return True
    if t.startswith("【"):
        return True
    if re.match(r"^[一二三四五六七八九十]+、", t):
        return True
    if re.match(r"^（[一二三四五六七八九十]+）", t):
        return True
    return False


def _extract_module_requirements(exemplar_paragraphs: list[str]) -> tuple[str, list[str], list[str], list[str]]:
    paras = [x.strip() for x in (exemplar_paragraphs or []) if x and x.strip()]
    if not paras:
        return "", [], [], []

    header = _canonical_module_header(paras[0])
    body = paras[1:]

    prefix_lines: list[str] = []
    for line in body:
        if _is_structural_heading(line) or len(prefix_lines) >= 4:
            break
        prefix_lines.append(line)

    required_titles: list[str] = []
    for line in body:
        if not _is_structural_heading(line):
            continue
        required_titles.append(line)

    required_phrases: list[str] = []
    for line in body:
        if _is_structural_heading(line):
            continue
        # 这里只保留通用结构锚点，避免将金标准病种的口诀/警示语误带入新病例。
        if line == "其他常见症状":
            required_phrases.append(line)

    return header, prefix_lines, required_titles[:32], required_phrases[:16]


def _ensure_module_header(paragraphs: list[str], header: str, prefix_lines: list[str] | None = None) -> list[str]:
    p = [x.strip() for x in paragraphs if x and x.strip()]
    header = _canonical_module_header(header)
    fixed_prefix = [x.strip() for x in (prefix_lines or []) if x and x.strip()]
    if not p:
        return [header, *fixed_prefix] if header else fixed_prefix
    if _canonical_module_header(p[0]) != header:
        p = [header, *p]
    else:
        p[0] = header
    insert_at = 1
    for line in fixed_prefix:
        if len(p) <= insert_at or p[insert_at] != line:
            p.insert(insert_at, line)
        insert_at += 1
    return p


def _canonicalize_required_titles(paragraphs: list[str], required_titles: list[str] | None = None) -> list[str]:
    canonical_map = {
        _normalize_heading(title): title.strip()
        for title in (required_titles or [])
        if title and title.strip()
    }
    if not canonical_map:
        return [x.strip() for x in (paragraphs or []) if x and x.strip()]

    fixed: list[str] = []
    for line in paragraphs or []:
        stripped = (line or "").strip()
        if not stripped:
            continue
        fixed.append(canonical_map.get(_normalize_heading(stripped), stripped))
    return fixed


def _extract_exemplar_reference_lines(exemplar_paragraphs: list[str]) -> list[str]:
    paras = [x.strip() for x in (exemplar_paragraphs or []) if x and x.strip()]
    if not paras:
        return []

    out: list[str] = []
    in_reference_block = False
    for line in paras[1:]:
        if line in {"推荐阅读文献", "【推荐阅读文献】"}:
            in_reference_block = True
            continue
        if in_reference_block:
            if _is_structural_heading(line):
                break
            out.append(line)
            continue
        if line.startswith("本文参考："):
            out.append(line)
    return out[:8]


def _normalize_case_label(text: str) -> str:
    cleaned = (text or "").strip()
    for token in [
        "标准化教学案例（新）",
        "标准化案例（新）",
        "标准化教学案例",
        "标准化案例",
        "AI教学案例",
        "教学案例",
        "案例",
        "病例",
        "（新）",
        " ",
        "　",
    ]:
        cleaned = cleaned.replace(token, "")
    return _normalize_heading(cleaned)


def _gold_matches_case(case_title: str, gold_disease_name: str) -> bool:
    gold_name = _normalize_case_label(gold_disease_name)
    case_name = _normalize_case_label(case_title)
    if not gold_name or not case_name:
        return False
    return gold_name in case_name or case_name in gold_name


def _resolve_nurse_titles_for_state(_state: TeachState | None) -> list[str]:
    return list(NURSE_MODULE_TITLES_DEFAULT)


def _clean_output_case_title(title: str) -> str:
    cleaned = (title or "").strip()
    for token in ["标准化教学案例", "标准化案例", "AI教学案例", "教学案例", "案例"]:
        cleaned = cleaned.replace(token, "")
    cleaned = cleaned.strip("：: -_　 ")
    return cleaned or (title or "").strip()


def _is_numbered_line(text: str) -> bool:
    return bool(re.match(r"^\s*\d+[\.、]\s*", (text or "").strip()))


def _is_think_prompt_line(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if t.startswith("请思考"):
        return True
    if _is_numbered_line(t):
        return True
    return "？" in t or "?" in t


def _number_block_lines(lines: list[str], start: int = 1) -> list[str]:
    out: list[str] = []
    num = start
    for line in lines:
        t = (line or "").strip()
        if not t:
            continue
        if _is_numbered_line(t):
            out.append(t)
            num += 1
            continue
        out.append(f"{num}. {t}")
        num += 1
    return out


def _enforce_doctor_numbering(paragraphs: list[str]) -> list[str]:
    out: list[str] = []
    in_target = False
    counter = 1
    for line in paragraphs:
        t = (line or "").strip()
        if not t:
            continue
        if t in {"【精粹】", "【知识点】"}:
            in_target = True
            counter = 1
            out.append(t)
            continue
        if _is_structural_heading(t):
            in_target = False
            out.append(t)
            continue
        if in_target:
            if _is_numbered_line(t):
                out.append(t)
                counter += 1
            else:
                out.append(f"{counter}. {t}")
                counter += 1
            continue
        out.append(t)
    return out


def _enforce_nurse_intro_and_flow_numbering(
    paragraphs: list[str],
    case_title: str = "",
    diagnoses: list[str] | None = None,
    case_excerpt: str = "",
) -> list[str]:
    _ = (case_title, diagnoses, case_excerpt)
    p = [x.strip() for x in paragraphs if x and x.strip()]
    if not p:
        return p

    think_prompts = list(NURSE_INTRO_THINK_PROMPTS_DEFAULT)

    # 1) 规范“导入案例与思考”：病例摘要 + 请思考 + 1/2/3
    intro_idx = -1
    for i, line in enumerate(p):
        if line == "导入案例与思考":
            intro_idx = i
            break
    if intro_idx != -1:
        end_idx = len(p)
        for j in range(intro_idx + 1, len(p)):
            if _is_structural_heading(p[j]):
                end_idx = j
                break
        block = p[intro_idx + 1 : end_idx]
        summary = ""
        question_candidates: list[str] = []
        for line in block:
            t = line.strip()
            if not t or t == "请思考：":
                continue
            if _is_think_prompt_line(t):
                t2 = re.sub(r"^\s*\d+[\.、]\s*", "", t).strip()
                t2 = t2.removeprefix("请思考：").strip()
                if t2:
                    question_candidates.append(t2)
                continue
            if not summary:
                summary = t
            else:
                summary = f"{summary}{t}"
        prompts = (question_candidates[:3] if len(question_candidates) >= 3 else think_prompts[:3])
        rebuilt_intro = []
        if summary:
            rebuilt_intro.append(summary)
        rebuilt_intro.append("请思考：")
        rebuilt_intro.extend(_number_block_lines(prompts, start=1))
        p = p[: intro_idx + 1] + rebuilt_intro + p[end_idx:]

    # 2) 规范“五、...护理流程”小节内容为编号条目
    i = 0
    while i < len(p):
        line = p[i]
        if re.match(r"^五、.*护理流程", line):
            j = i + 1
            while j < len(p) and not _is_structural_heading(p[j]):
                j += 1
            numbered = _number_block_lines(p[i + 1 : j], start=1)
            p = p[: i + 1] + numbered + p[j:]
            i = i + 1 + len(numbered)
            continue
        i += 1
    return p


def _postprocess_module_paragraphs(
    paragraphs: list[str],
    module_kind: str,
    reference_titles: list[str] | None = None,
    case_title: str = "",
    diagnoses: list[str] | None = None,
    case_excerpt: str = "",
) -> list[str]:
    p = [x.strip() for x in (paragraphs or []) if x and x.strip()]
    if not p:
        return p
    if module_kind == "doctor":
        p = _enforce_doctor_numbering(p)
    elif module_kind == "nurse":
        p = _enforce_nurse_intro_and_flow_numbering(
            p,
            case_title=case_title,
            diagnoses=diagnoses,
            case_excerpt=case_excerpt,
        )
    return _sanitize_module_reference_lines(
        p,
        module_kind=module_kind,
        reference_titles=reference_titles,
    )


def _select_style_gold_doc(kb: GoldKnowledgeBase) -> Any:
    preferred_names = [
        "急性脑梗死标准化案例（新）.docx",
        "急性脑梗死标准化案例.docx",
    ]
    for name in preferred_names:
        for doc in kb.docs:
            if doc.path.name == name:
                return doc
    return kb.docs[0]


def _build_module_style_brief(exemplar_paragraphs: list[str]) -> str:
    paras = [x.strip() for x in (exemplar_paragraphs or []) if x and x.strip()]
    if not paras:
        return "（无）"

    header, prefix_lines, required_titles, _ = _extract_module_requirements(paras)
    reference_lines = _extract_exemplar_reference_lines(paras)
    body = paras[1:]
    short_non_heading_count = sum(1 for line in body if not _is_structural_heading(line) and len(line) <= 24)
    warning_like_count = sum(1 for line in body if line.startswith("记住“") or "⚠" in line)

    notes: list[str] = [
        f"模块标题样式：{header or '（无）'}",
        f"固定引导行数量：{len(prefix_lines)}",
        "小节标题需单独成段，并按既定顺序展开。",
    ]
    if short_non_heading_count:
        notes.append("短提示、症状条目、警示语倾向于单独成段，不要合并成长段。")
    if warning_like_count:
        notes.append("如需写提醒或记忆提示，可用短句单独成段，但内容必须围绕当前病例，不能照搬示例病种表述。")
    if reference_lines:
        notes.append("参考文献保留在模块内部，沿用示例的条目写法，不单独追加全局参考文献章节。")

    lines = [
        "【金标准结构/写法摘要】",
        *notes,
        "",
        "【金标准小节标题顺序】",
        *(required_titles or ["（无）"]),
        "",
        "【金标准参考文献/结尾参考写法】",
        *(reference_lines or ["（无）"]),
    ]
    return "\n".join(lines)


def _build_generic_style_brief(module_kind: str, exemplar_paragraphs: list[str]) -> str:
    header, _, titles, _ = _generic_module_outline(module_kind, exemplar_paragraphs)
    lines = [
        "【金标准结构/写法摘要】",
        f"模块标题样式：{header or '（无）'}",
        "使用清晰的小节结构，标题单独成段。",
        "短提示、警示语、症状条目可单独成段，不合并成长段。",
        "参考文献如需保留，放在模块内部，采用简洁编号列表。",
        "",
        "【建议小节标题顺序】",
        *(titles or ["（无）"]),
        "",
        "【参考文献写法】",
        "1. 参考文献标题",
    ]
    return "\n".join(lines)


def _build_output_case_paragraphs(state: TeachState) -> list[str]:
    case_paras = [x.strip() for x in (state.get("case_base_paragraphs", []) or []) if x and x.strip()]
    gold_paras = [x.strip() for x in (state.get("gold_paragraphs", []) or []) if x and x.strip()]
    if not case_paras:
        return []

    case_title = str(state.get("case_title", "")).strip()
    if case_paras and case_title and _normalize_heading(case_paras[0]) == _normalize_heading(case_title):
        case_paras = case_paras[1:]
    gold_title = gold_paras[0] if gold_paras else ""
    gold_case_marker = ""
    if len(gold_paras) > 1 and gold_paras[1] == "病例":
        gold_case_marker = "病例"

    out: list[str] = []
    display_title = _clean_output_case_title(case_title)
    if display_title:
        out.append(display_title)
    elif gold_title:
        out.append(_clean_output_case_title(gold_title))
    if gold_case_marker:
        out.append(gold_case_marker)
    out.extend(case_paras)
    return out


def _reference_kb_names_for_module(module_name: str) -> list[str]:
    if "护理" in module_name:
        return ["common", "nurse"]
    return ["common"]


def _select_reference_kbs(
    state: TeachState,
    kb_names: list[str] | None = None,
) -> list[ReferenceKnowledgeBase]:
    selected: list[ReferenceKnowledgeBase] = []
    seen_ids: set[int] = set()
    kb_map = state.get("ref_kbs") or {}
    names = kb_names if kb_names is not None else list(kb_map.keys())
    for name in names:
        kb = kb_map.get(name)
        if kb is None:
            continue
        kid = id(kb)
        if kid in seen_ids:
            continue
        seen_ids.add(kid)
        selected.append(kb)
    legacy_kb = state.get("ref_kb")
    if legacy_kb is not None and not selected:
        selected.append(legacy_kb)
    return selected


def _normalize_reference_title(text: str) -> str:
    cleaned = (text or "").strip()
    for token in [".pdf", ".docx", "标准化教学案例", "_", "-", " ", "　"]:
        cleaned = cleaned.replace(token, "")
    return "".join(cleaned.split()).lower()


def _reference_display_title(path: Path) -> str:
    return path.stem.strip() or path.name


def _reference_titles_from_hits(
    state: TeachState,
    hits: list[tuple[str, ReferenceChunk, float]],
) -> list[str]:
    excluded = {
        _normalize_reference_title(Path(state.get("gold_path", "")).stem),
        _normalize_reference_title(state.get("gold_disease_name", "")),
    }
    titles: list[str] = []
    seen: set[str] = set()
    for _, chunk, _ in hits:
        title = _reference_display_title(chunk.path)
        normalized = _normalize_reference_title(title)
        if not normalized or normalized in excluded or normalized in seen:
            continue
        seen.add(normalized)
        titles.append(title)
    return titles


def _merge_reference_titles(existing: list[str] | None, new_titles: list[str] | None) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for title in [*(existing or []), *(new_titles or [])]:
        t = (title or "").strip()
        normalized = _normalize_reference_title(t)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        merged.append(t)
    return merged


def _extract_case_terms(state: TeachState) -> list[str]:
    texts = [
        state.get("case_title", ""),
        *state.get("canonical_diagnoses", []),
    ]
    stop_terms = {
        "病例",
        "案例",
        "患者",
        "教学",
        "基础信息",
        "急诊",
        "急危重症",
        "处理",
        "治疗",
        "诊断",
        "评估",
        "临床表现",
        "并发症",
        "综合征",
        "状态",
        "危象",
        "住院",
        "成人",
        "初步",
        "考虑",
        "伴",
        "并",
        "合并",
    }
    raw_terms: list[str] = []
    for text in texts:
        for chunk in (
            text.replace("（", " ")
            .replace("）", " ")
            .replace("(", " ")
            .replace(")", " ")
            .replace("、", " ")
            .replace("，", " ")
            .replace("；", " ")
            .replace("/", " ")
            .replace("+", " ")
            .split()
        ):
            term = chunk.strip("：:,.。;； ")
            if len(term) < 2 or term in stop_terms:
                continue
            raw_terms.append(term)
    terms = sorted(raw_terms, key=len, reverse=True)
    deduped: list[str] = []
    for term in terms:
        if any(term in existing for existing in deduped):
            continue
        deduped.append(term)
    return deduped[:20]


def _fallback_filter_reference_titles(state: TeachState, reference_titles: list[str]) -> list[str]:
    case_terms = _extract_case_terms(state)
    if not reference_titles or not case_terms:
        return []
    direct_matches: list[str] = []
    for title in reference_titles:
        normalized_title = _normalize_reference_title(title)
        if any(
            _normalize_reference_title(term) in normalized_title
            or normalized_title in _normalize_reference_title(term)
            for term in case_terms
        ):
            direct_matches.append(title)
    return _merge_reference_titles([], direct_matches)


def _format_reference_titles(reference_titles: list[str]) -> list[str]:
    titles = _merge_reference_titles([], reference_titles)
    return [f"{i}. {title}" for i, title in enumerate(titles, start=1)]


def _fixed_reference_titles_for_module(module_kind: str, reference_titles: list[str] | None = None) -> list[str]:
    rag_titles = _merge_reference_titles([], reference_titles or [])
    if module_kind == "doctor":
        doctor_titles: list[str] = []
        uptodate_title = next(
            (
                title
                for title in rag_titles
                if "uptodate" in _normalize_reference_title(title)
            ),
            "",
        )
        if uptodate_title:
            doctor_titles.append(uptodate_title)
        doctor_titles.extend(
            [
                "急诊医学 第2版 (于学忠，陆一鸣)",
                "急诊与灾难医学（人卫 第4版 张进祥 崇巍)",
                "Rosen's Emergency Medicine Concepts and Clinical Practice",
            ]
        )
        return _merge_reference_titles([], doctor_titles)
    if module_kind == "nurse":
        return [
            "急危重症护理学第五版",
            "Sheehy's Manual of Emergency Care 第8版",
            "急诊医学 第2版 (于学忠，陆一鸣)",
        ]
    if module_kind == "patient":
        return ["默沙东诊疗手册(大众版)"]
    return rag_titles


def _sanitize_module_reference_lines(
    paragraphs: list[str],
    module_kind: str,
    reference_titles: list[str] | None = None,
) -> list[str]:
    allowed_titles = _fixed_reference_titles_for_module(module_kind, reference_titles)
    if not paragraphs:
        return []

    out: list[str] = []
    i = 0
    while i < len(paragraphs):
        line = (paragraphs[i] or "").strip()
        if line in {"推荐阅读文献", "【推荐阅读文献】"}:
            j = i + 1
            while j < len(paragraphs) and not _is_structural_heading(paragraphs[j]):
                j += 1
            if allowed_titles:
                out.append(line)
                out.extend(_format_reference_titles(allowed_titles))
            i = j
            continue
        if line.startswith("本文参考："):
            if allowed_titles:
                out.append("本文参考：" + "；".join(allowed_titles))
            i += 1
            continue
        out.append(line)
        i += 1
    return out


def _filter_reference_titles_by_relevance(state: TeachState, reference_titles: list[str]) -> list[str]:
    titles = [x.strip() for x in (reference_titles or []) if x and x.strip()]
    if len(titles) <= 1:
        return titles

    llm = state.get("llm")
    if llm is None:
        return _fallback_filter_reference_titles(state, titles)

    case_title = state.get("case_title", "")
    diagnoses = "；".join(state.get("canonical_diagnoses", [])) or "（无）"
    case_excerpt = "\n".join(state.get("case_base_paragraphs", [])[:24]) or "（无）"
    messages = [
        {
            "role": "system",
            "content": "你是病例参考文献相关性筛选Agent。只输出严格JSON对象，不要Markdown，不要解释。",
        },
        {
            "role": "user",
            "content": "\n".join(
                [
                    "请从候选参考文献标题中筛选出与当前病例直接相关、适合保留在“参考文献”一节的条目。",
                    "输出JSON格式：",
                    "{",
                    '  "selected_titles": [string, ...]',
                    "}",
                    "筛选要求：",
                    "1) 仅保留与当前病例的主要诊断、鉴别诊断、治疗、并发症、护理或患者宣教直接相关的文献。",
                    "2) 如果文献明显属于其他系统或其他疾病，即使有少量通用急救内容，也不要保留。",
                    "3) 综合教材或急诊总论类资料只有在可作为本病例通用支撑资料时才保留，最多保留2条。",
                    "4) 输出标题必须逐字来自候选列表，不要改写，不要新增。",
                    "",
                    f"【病例标题】{case_title}",
                    f"【病例诊断】{diagnoses}",
                    "【病例摘要】",
                    case_excerpt,
                    "【候选参考文献标题】",
                    "\n".join(f"- {title}" for title in titles),
                ]
            ),
        },
    ]
    try:
        raw = chat_completions_create(llm, messages=messages, temperature=0.0, max_tokens=800)
        data = _try_parse_json_object(_extract_json_object(raw))
        selected_raw = data.get("selected_titles") if isinstance(data.get("selected_titles"), list) else []
        selected_normalized = {
            _normalize_reference_title(str(title))
            for title in selected_raw
            if str(title).strip()
        }
        filtered = [title for title in titles if _normalize_reference_title(title) in selected_normalized]
        if filtered:
            strict_filtered = _fallback_filter_reference_titles(state, filtered)
            if strict_filtered:
                return strict_filtered
    except Exception:
        pass
    return _fallback_filter_reference_titles(state, titles)


def _format_reference_paragraphs(hits: list[tuple[str, ReferenceChunk, float]]) -> list[str]:
    out: list[str] = []
    for q, chunk, score in hits:
        excerpt = " ".join([x.strip() for x in chunk.text.splitlines() if x.strip()])
        if len(excerpt) > 650:
            excerpt = excerpt[:650].rstrip() + "…"
        source_name = chunk.path.name
        if chunk.path.parent.name:
            source_name = f"{chunk.path.parent.name}/{source_name}"
        out.append(f"检索意图：{q}")
        out.append(f"来源：{source_name}（相关度 {score:.3f}）")
        out.append(f"摘录：{excerpt}")
    return out


def _retrieve_reference_hits_multi(
    state: TeachState,
    queries: list[str],
    top_k_per_query: int = 4,
    max_hits: int = 12,
    kb_names: list[str] | None = None,
) -> list[tuple[str, ReferenceChunk, float]]:
    kbs = _select_reference_kbs(state, kb_names=kb_names)
    if not kbs:
        return []
    cleaned_queries: list[str] = []
    seen_queries: set[str] = set()
    for q in queries:
        t = (q or "").strip()
        if not t or t in seen_queries:
            continue
        seen_queries.add(t)
        cleaned_queries.append(t)
    if not cleaned_queries:
        return []
    raw_hits: list[tuple[str, ReferenceChunk, float]] = []
    for q in cleaned_queries:
        for kb in kbs:
            hits = kb.retrieve_chunks(q, top_k=top_k_per_query)
            for chunk, score in hits:
                raw_hits.append((q, chunk, float(score)))
    raw_hits = sorted(raw_hits, key=lambda x: x[2], reverse=True)
    deduped: list[tuple[str, ReferenceChunk, float]] = []
    seen_chunk_keys: set[tuple[str, int]] = set()
    for q, chunk, score in raw_hits:
        key = (str(chunk.path), int(chunk.chunk_id))
        if key in seen_chunk_keys:
            continue
        seen_chunk_keys.add(key)
        deduped.append((q, chunk, score))
        if len(deduped) >= max_hits:
            break
    return deduped


def _extract_json_object(text: str) -> str:
    s = (text or "").strip()
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        return s[start : end + 1]
    return s


def _try_parse_json_object(text: str) -> dict[str, Any]:
    last_err: Exception | None = None
    candidates = [
        text,
        " ".join(text.replace("\r", "\n").splitlines()),
    ]
    for c in candidates:
        try:
            data = json.loads(c)
            if isinstance(data, dict):
                return data
        except Exception as e:
            last_err = e
    raise last_err or ValueError("invalid json")


def _default_reference_queries(state: TeachState, module_name: str) -> list[str]:
    case_title = state.get("case_title", "")
    diags = "；".join(state.get("canonical_diagnoses", []))
    case_excerpt = "\n".join(state.get("case_base_paragraphs", [])[:40])
    if "医生" in module_name:
        tails = [
            "诊断 鉴别诊断 治疗原则 指南 共识",
            "关键检查 诊疗路径 风险分层",
            "并发症 监测 疗效评估 复盘",
        ]
    elif "护理" in module_name:
        tails = [
            "护理评估 护理诊断 核心护理措施",
            "病情观察 指标监测 并发症预防",
            "应急处理 操作示范 护患沟通",
        ]
    else:
        tails = [
            "患者宣教 危险信号 复诊随访",
            "用药依从性 生活方式 注意事项",
            "家庭照护 自我监测 就医时机",
        ]
    return [f"{case_title}\n{diags}\n{case_excerpt}\n{x}" for x in tails]


def _plan_reference_queries(
    llm: LLMConfig,
    state: TeachState,
    module_name: str,
    audience_line: str,
    required_titles: list[str],
    required_phrases: list[str],
) -> tuple[list[str], list[str]]:
    case_title = state.get("case_title", "")
    diags = "；".join(state.get("canonical_diagnoses", []))
    case_excerpt = "\n".join(state.get("case_base_paragraphs", [])[:60])
    messages = [
        {
            "role": "system",
            "content": "你是医疗知识检索规划Agent。只输出严格JSON对象，不要Markdown，不要解释。",
        },
        {
            "role": "user",
            "content": "\n".join(
                [
                    "请为当前模块规划检索问题，目标是让后续教学内容可被高质量生成。",
                    "输出JSON格式：",
                    "{",
                    '  "queries": [string, ...],',
                    '  "focus_points": [string, ...]',
                    "}",
                    "要求：",
                    "1) queries输出3-6条，彼此角度不同，必须是可直接用于语义检索的一句话。",
                    "2) focus_points输出3-8条，表示本模块必须覆盖的知识焦点。",
                    "3) 不要输出与病例无关的泛化空话。",
                    "",
                    f"【模块名称】{module_name}",
                    f"【适用对象】{audience_line}",
                    "【必含小节】",
                    "\n".join(required_titles) or "（无）",
                    "【（三）部分需覆盖要点】",
                    "\n".join(required_phrases) or "（无）",
                    "【病例标题】",
                    case_title,
                    "【病例诊断】",
                    diags or "（无）",
                    "【病例摘要】",
                    case_excerpt,
                ]
            ),
        },
    ]
    fallback_queries = _default_reference_queries(state, module_name)
    try:
        raw = chat_completions_create(llm, messages=messages, temperature=0.0, max_tokens=1200)
        plan = _try_parse_json_object(_extract_json_object(raw))
        raw_queries = plan.get("queries") if isinstance(plan.get("queries"), list) else []
        raw_focus = plan.get("focus_points") if isinstance(plan.get("focus_points"), list) else []
        queries = [str(x).strip() for x in raw_queries if str(x).strip()]
        focus_points = [str(x).strip() for x in raw_focus if str(x).strip()]
        if not queries:
            queries = fallback_queries
        if not focus_points:
            focus_points = list(required_phrases[:]) if required_phrases else list(required_titles[:3])
        return queries[:6], focus_points[:8]
    except Exception:
        focus_points = list(required_phrases[:]) if required_phrases else list(required_titles[:3])
        return fallback_queries[:6], focus_points[:8]


def _reflect_reference_followup_queries(
    llm: LLMConfig,
    module_name: str,
    focus_points: list[str],
    reference_paragraphs: list[str],
) -> list[str]:
    if not focus_points or not reference_paragraphs:
        return []
    messages = [
        {
            "role": "system",
            "content": "你是医疗检索复盘Agent。只输出严格JSON对象，不要Markdown，不要解释。",
        },
        {
            "role": "user",
            "content": "\n".join(
                [
                    "请基于已检索证据判断覆盖缺口，并给出补检索问题。",
                    "输出JSON格式：",
                    "{",
                    '  "missing_points": [string, ...],',
                    '  "followup_queries": [string, ...]',
                    "}",
                    "要求：",
                    "1) 若覆盖已充分，可输出空数组。",
                    "2) followup_queries最多3条，必须针对missing_points。",
                    "",
                    f"【模块名称】{module_name}",
                    "【目标焦点】",
                    "\n".join(focus_points[:12]),
                    "【已检索证据】",
                    "\n".join(reference_paragraphs[:24]),
                ]
            ),
        },
    ]
    try:
        raw = chat_completions_create(llm, messages=messages, temperature=0.0, max_tokens=800)
        data = _try_parse_json_object(_extract_json_object(raw))
        raw_followups = data.get("followup_queries") if isinstance(data.get("followup_queries"), list) else []
        followups = [str(x).strip() for x in raw_followups if str(x).strip()]
        return followups[:3]
    except Exception:
        return []


def _agentic_retrieve_reference_paragraphs(
    state: TeachState,
    llm: LLMConfig,
    module_name: str,
    audience_line: str,
    required_titles: list[str],
    required_phrases: list[str],
) -> tuple[list[str], list[str]]:
    queries, focus_points = _plan_reference_queries(
        llm=llm,
        state=state,
        module_name=module_name,
        audience_line=audience_line,
        required_titles=required_titles,
        required_phrases=required_phrases,
    )
    kb_names = _reference_kb_names_for_module(module_name)
    round1_hits = _retrieve_reference_hits_multi(
        state,
        queries,
        top_k_per_query=3,
        max_hits=10,
        kb_names=kb_names,
    )
    round1 = _format_reference_paragraphs(round1_hits)
    followups = _reflect_reference_followup_queries(
        llm=llm,
        module_name=module_name,
        focus_points=focus_points,
        reference_paragraphs=round1,
    )
    round2_hits = (
        _retrieve_reference_hits_multi(
            state,
            followups,
            top_k_per_query=3,
            max_hits=6,
            kb_names=kb_names,
        )
        if followups
        else []
    )
    round2 = _format_reference_paragraphs(round2_hits)
    merged: list[str] = []
    seen: set[str] = set()
    for line in [*round1, *round2]:
        t = line.strip()
        if not t or t in seen:
            continue
        seen.add(t)
        merged.append(t)
    titles = _merge_reference_titles(
        [],
        [*_reference_titles_from_hits(state, round1_hits), *_reference_titles_from_hits(state, round2_hits)],
    )
    titles = _filter_reference_titles_by_relevance(state, titles)
    return merged[:36], titles


def _generic_module_outline(
    module_kind: str,
    exemplar_paragraphs: list[str],
    state: TeachState | None = None,
) -> tuple[str, list[str], list[str], list[str]]:
    # 统一使用金标准抽象模板，避免模块结构在不同病例间漂移。
    defaults = {
        "doctor": (
            "医生模块",
            [],
            [
                "【精粹】",
                "【病历摘要】",
                "【问题1】患者目前有无生命危险？最可能的诊断是什么？",
                "【知识点】",
                "【问题2】如何选择检查明确诊断？",
                "【知识点】",
                "【问题3】下一步需做何处理？",
                "【知识点】",
                "【问题4】请简述本例患者住院诊疗过程与关键调整",
                "【问题5】什么时候需请专科会诊？",
                "【推荐阅读文献】",
            ],
            [],
        ),
        "nurse": (
            "护理教学模块",
            [],
            _resolve_nurse_titles_for_state(state),
            [],
        ),
        "patient": (
            "患者健康宣教模块",
            [],
            [
                "一、先看懂：这是什么病？",
                "二、这个病例告诉你：典型表现有哪些？",
                "三、出现哪些信号要立刻警惕？",
                "四、哪些人最容易发生？",
                "五、医院一般怎么诊断？",
                "六、医院一般怎么治疗？",
                "七、出院后怎么做才能防复发？",
                "八、出现哪些情况要立刻回医院？",
                "九、一句最重要的话",
            ],
            [],
        ),
    }
    header = _canonical_module_header(exemplar_paragraphs[0]) if exemplar_paragraphs else ""
    fallback = defaults.get(module_kind, (header, [], [], []))
    if header:
        return (_canonical_module_header(header), fallback[1], fallback[2], fallback[3])
    return fallback


def _module_outline_for_case(
    exemplar_paragraphs: list[str],
    module_kind: str,
    gold_matches_case: bool,
    state: TeachState | None = None,
) -> tuple[str, list[str], list[str], list[str]]:
    if gold_matches_case:
        # 同病种时也优先使用统一模板，保证全项目输出风格稳定。
        return _generic_module_outline(module_kind, exemplar_paragraphs, state=state)
    return _generic_module_outline(module_kind, exemplar_paragraphs, state=state)


def _normalize_heading(text: str) -> str:
    return "".join((text or "").split())


def _contains_offtopic_module_content(paragraphs: list[str], state: TeachState) -> bool:
    _ = state
    if not paragraphs:
        return False
    return False


def _missing_structure(
    paragraphs: list[str],
    prefix_lines: list[str],
    required_titles: list[str],
    required_phrases: list[str],
) -> tuple[list[str], list[str]]:
    p = [x.strip() for x in (paragraphs or []) if x and x.strip()]
    missing_titles: list[str] = []
    for idx, expected in enumerate(prefix_lines, start=1):
        if len(p) <= idx or p[idx] != expected:
            missing_titles.append(expected)

    normalized_paragraphs = [_normalize_heading(line) for line in p]
    cursor = 0
    for expected in required_titles:
        normalized_expected = _normalize_heading(expected)
        found = False
        while cursor < len(normalized_paragraphs):
            if normalized_paragraphs[cursor] == normalized_expected:
                found = True
                cursor += 1
                break
            cursor += 1
        if not found:
            missing_titles.append(expected)
    joined = "\n".join([p.strip() for p in (paragraphs or []) if p and p.strip()])
    normalized_joined = _normalize_heading(joined)
    missing_phrases = [x for x in required_phrases if _normalize_heading(x) not in normalized_joined]
    return missing_titles, missing_phrases


def _llm_generate_module(
    llm: LLMConfig,
    header: str,
    prefix_lines: list[str],
    case_base_paragraphs: list[str],
    exemplar_paragraphs: list[str],
    advanced_report: dict | None,
    reference_paragraphs: list[str] | None = None,
    reference_titles: list[str] | None = None,
    required_titles: list[str] | None = None,
    required_phrases: list[str] | None = None,
    case_title: str | None = None,
    gold_disease_name: str | None = None,
    module_kind: str = "",
    gold_matches_case: bool = False,
    diagnoses: list[str] | None = None,
) -> list[str]:
    style_brief = _build_module_style_brief(exemplar_paragraphs) if gold_matches_case else _build_generic_style_brief(module_kind, exemplar_paragraphs)
    case_text = "\n".join(case_base_paragraphs[:160])
    report_text = json.dumps(advanced_report or {}, ensure_ascii=False)
    ref_text = "\n".join((reference_paragraphs or [])[:24])
    ref_titles_text = "\n".join(f"- {x}" for x in (reference_titles or []) if x and x.strip())
    prefix_text = "\n".join(prefix_lines or [])
    titles_text = "\n".join(required_titles or [])
    phrases_text = "\n".join(required_phrases or [])
    structure_only_notice = (
        f"金标准来源病种：{gold_disease_name or '未标注'}。"
        "只能借鉴其结构、段落粒度、标题组织与参考文献写法；"
        "禁止沿用其中的病种事实、诊断、治疗、护理流程、口诀或警示语。"
    )
    messages = [
        {
            "role": "system",
            "content": "你是临床案例教学材料生成助手。你必须严格按用户要求输出纯文本段落，每行一段，不要Markdown，不要多余解释。",
        },
        {
            "role": "user",
            "content": "\n".join(
                [
                    "请基于【病例基础信息】并参考【金标准结构/写法摘要】，生成对应模块的完整教学内容。",
                    "你还会收到【高级医生结构化报告】（JSON），应优先使用其中的关键信息与要点。",
                    "你还会收到【参考资料检索片段】，用于补充指南/共识/教材的通用知识点；不要把通用知识写成“本病例已发生的事实”，更不要编造本病例未给出的具体数值。",
                    "如果金标准摘要中包含“推荐阅读文献”等参考文献写法，请在该模块内按示例风格整合输出，不要在文档末尾另起一个全局参考文献章节。",
                    structure_only_notice,
                    "",
                    f"硬性格式要求：",
                    f"1) 第一行必须完全等于：{header}",
                    f"2) 第一行之后若有固定引导行，必须按顺序出现：{(prefix_text if prefix_text else '（无）')}",
                    "3) 模块小节结构以金标准摘要为主要风格参考，但必须满足【必含小节】要求；可根据病例微调措辞与侧重点。",
                    "4) 输出只包含该模块内容，不要输出其它模块，也不要额外增加“适用对象”等旧模板字段。",
                    "5) 不确定的具体数值不要编造；尽量用病例已给出的信息。",
                    "6) 小节标题必须独占一行，且尽量与【必含小节】完全一致。",
                    "7) 若需要列参考文献，只能从【建议参考文献标题】中逐字选取；不得新增、改写、扩写作者年份或补充未检索到的文献；若无合适条目可不列。",
                    "8) 若金标准摘要显示短提示、警示语、症状条目拆成多行，请保持接近的分段粒度，不要将这些短行合并成一整段。",
                    "9) 若模块需要提醒、口诀或警示语，只能围绕当前病例重写，不能借用金标准病种原句。",
                    f"10) 当前病例标题：{case_title or '（未提供）'}",
                    "",
                    "【固定引导行（若有则需按顺序出现）】",
                    prefix_text or "（无）",
                    "",
                    "【必含小节（标题需按顺序出现）】",
                    titles_text or "（无）",
                    "",
                    "【需覆盖的关键要点】",
                    phrases_text or "（无）",
                    "",
                    "【高级医生结构化报告（JSON）】",
                    report_text,
                    "",
                    "【建议参考文献标题】",
                    ref_titles_text or "（无）",
                    "",
                    "【参考资料检索片段】",
                    ref_text or "（无）",
                    "",
                    "【病例基础信息】",
                    case_text,
                    "",
                    style_brief,
                ]
            ),
        },
    ]
    last_paras: list[str] = []
    for _ in range(2):
        out = chat_completions_create(llm, messages=messages, temperature=0.2, max_tokens=3000)
        paras = _ensure_module_header(_parse_llm_paragraphs(out), header, prefix_lines)
        paras = _canonicalize_required_titles(paras, required_titles)
        paras = _postprocess_module_paragraphs(
            paras,
            module_kind=module_kind,
            reference_titles=reference_titles,
            case_title=case_title or "",
            diagnoses=diagnoses or [],
            case_excerpt="\n".join(case_base_paragraphs[:40]),
        )
        miss_titles, miss_phrases = _missing_structure(paras, prefix_lines or [], required_titles or [], required_phrases or [])
        if not miss_titles and not miss_phrases:
            return paras
        last_paras = paras
        messages = [
            messages[0],
            {
                "role": "user",
                "content": "\n".join(
                    [
                        "你上一轮输出未满足结构要求，请严格按要求重写完整模块（仍然每行一段纯文本）。",
                        "",
                        f"缺失小节标题：{('；'.join(miss_titles) if miss_titles else '无')}",
                        f"缺失子环节要点：{('；'.join(miss_phrases) if miss_phrases else '无')}",
                        structure_only_notice,
                        "",
                        "【固定引导行（若有则需按顺序出现）】",
                        prefix_text or "（无）",
                        "",
                        "【必含小节（标题需按顺序出现）】",
                        titles_text or "（无）",
                        "",
                        "【需覆盖的关键要点】",
                        phrases_text or "（无）",
                        "",
                        "【上一轮输出（供你修订，不要原样复述）】",
                        "\n".join(last_paras[:260]),
                        "",
                        "【高级医生结构化报告（JSON）】",
                        report_text,
                        "",
                        "【建议参考文献标题】",
                        ref_titles_text or "（无）",
                        "",
                        "【参考资料检索片段】",
                        ref_text or "（无）",
                        "",
                        "【病例基础信息】",
                        case_text,
                        "",
                        style_brief,
                    ]
                ),
            },
        ]
    fallback = last_paras or [header, *prefix_lines]
    return _postprocess_module_paragraphs(
        fallback,
        module_kind=module_kind,
        reference_titles=reference_titles,
        case_title=case_title or "",
        diagnoses=diagnoses or [],
        case_excerpt="\n".join(case_base_paragraphs[:40]),
    )
def _infer_gold_disease_name(path: Path) -> str:
    stem = path.stem.strip()
    for suffix in [
        "标准化教学案例（新）",
        "标准化案例（新）",
        "标准化教材（新）",
        "标准化（新）",
        "教学案例（新）",
        "案例（新）",
        "教材（新）",
        "标准化教学案例",
        "标准化案例",
        "标准化教材",
        "标准化",
        "教学案例",
        "案例",
        "教材",
        "（新）",
    ]:
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)].strip()
            break
    return stem


def load_case(state: TeachState) -> TeachState:
    case_path = Path(state["case_path"])
    doc = read_docx_text(case_path)
    title = _extract_title(doc.paragraphs)
    normalized = normalize_case_paragraphs(doc.paragraphs)
    return {
        "case_title": title,
        "case_paragraphs": doc.paragraphs,
        "case_base_paragraphs": normalized,
    }


def select_gold(state: TeachState) -> TeachState:
    kb = state["kb"]
    gold = _select_style_gold_doc(kb)
    gold_doc = read_docx_text(gold.path)
    gold_disease_name = _infer_gold_disease_name(gold.path)
    return {
        "gold_path": str(gold.path),
        "gold_paragraphs": gold_doc.paragraphs,
        "gold_disease_name": gold_disease_name,
        "gold_matches_case": _gold_matches_case(state.get("case_title", ""), gold_disease_name),
    }


def advanced_doctor(state: TeachState) -> TeachState:
    base = state.get("case_base_paragraphs", [])
    diags = _extract_diagnoses(base)

    llm = state.get("llm")
    if llm is None:
        raise RuntimeError("未启用LLM配置，无法生成高级医生结构化报告")

    case_text = "\n".join(base[:180])
    messages = [
        {
            "role": "system",
            "content": "你是高级医生Agent，负责从病例中抽取结构化信息并输出严格JSON。只能输出JSON，不要Markdown，不要多余文字。",
        },
        {
            "role": "user",
            "content": "\n".join(
                [
                    "请从【病例基础信息】抽取结构化报告，用于下游教学Agent与对齐层。",
                    "输出必须是严格JSON对象，字段如下：",
                    "{",
                    '  "case_title": string,',
                    '  "patient_profile": { "sex": string|null, "age": string|null },',
                    '  "chief_complaint": string|null,',
                    '  "present_illness": string|null,',
                    '  "past_history": string|null,',
                    '  "physical_exam": string|null,',
                    '  "vitals": { "T": string|null, "P": string|null, "R": string|null, "BP": string|null, "SpO2": string|null },',
                    '  "key_labs": { "...": "..." },',
                    '  "key_imaging": [string],',
                    '  "diagnoses": [string],',
                    '  "key_actions": [string],',
                    '  "teaching_points": [string]',
                    "}",
                    "不要编造病例未出现的具体数值；可留null或省略。",
                    "",
                    "【病例基础信息】",
                    case_text,
                ]
            ),
        },
    ]
    raw = chat_completions_create(llm, messages=messages, temperature=0.1, max_tokens=2500)

    def _extract_json(text: str) -> str:
        s = (text or "").strip()
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end != -1 and end > start:
            return s[start : end + 1]
        return s

    def _try_parse_json(text: str) -> dict:
        last_err: Exception | None = None
        candidates = []
        candidates.append(text)
        candidates.append(" ".join(text.replace("\r", "\n").splitlines()))
        candidates.append(text.replace('"HI"', '“HI”').replace('"LO"', '“LO”'))
        candidates.append(" ".join(text.replace("\r", "\n").splitlines()).replace('"HI"', '“HI”').replace('"LO"', '“LO”').split())
        for c in candidates:
            try:
                return json.loads(c)
            except Exception as e:
                last_err = e
        raise last_err or ValueError("invalid json")

    json_text = _extract_json(raw)
    try:
        report = _try_parse_json(json_text)
    except Exception:
        repair_messages = [
            {
                "role": "system",
                "content": "你是JSON修复器。只输出严格JSON对象，不要Markdown，不要解释。",
            },
            {
                "role": "user",
                "content": "将下面内容修复为严格JSON对象（保持字段与语义不变；若值缺失可置null；字符串中不要出现未转义的双引号与原始换行符）：\n\n" + raw,
            },
        ]
        raw2 = chat_completions_create(llm, messages=repair_messages, temperature=0.0, max_tokens=2500)
        json_text2 = _extract_json(raw2)
        try:
            report = _try_parse_json(json_text2)
        except Exception as e:
            raise RuntimeError(
                f"高级医生结构化报告解析失败：{str(e)[:200]}；模型输出片段：{raw[:500]}"
            ) from e

    output_dir = Path(state.get("output_dir", "./output"))
    output_dir.mkdir(parents=True, exist_ok=True)

    case_path = str(state.get("case_path", ""))
    stem = Path(case_path).stem if case_path else state.get("case_title", "未命名病例")
    report_path = output_dir / f"{stem}_高级医生结构化报告.json"

    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "case_base_paragraphs": state.get("case_base_paragraphs", []),
        "canonical_diagnoses": diags,
        "advanced_report": report,
        "advanced_report_path": str(report_path),
    }


def junior_doctor_agent(state: TeachState) -> TeachState:
    doctor, _, _ = _split_gold_modules(state.get("gold_paragraphs", []))
    llm = state.get("llm")
    if llm is None:
        raise RuntimeError("未启用LLM配置，无法生成医生教学模块")
    header, prefix_lines, required_titles, required_phrases = _module_outline_for_case(
        doctor,
        module_kind="doctor",
        gold_matches_case=bool(state.get("gold_matches_case")),
        state=state,
    )
    ref_paras, ref_titles = _agentic_retrieve_reference_paragraphs(
        state=state,
        llm=llm,
        module_name="医生模块",
        audience_line=header or "医生模块",
        required_titles=required_titles,
        required_phrases=required_phrases,
    )
    doctor = _llm_generate_module(
        llm=llm,
        header=header or "医生模块",
        prefix_lines=prefix_lines,
        case_base_paragraphs=state.get("case_base_paragraphs", []),
        exemplar_paragraphs=doctor,
        advanced_report=state.get("advanced_report"),
        reference_paragraphs=ref_paras,
        reference_titles=ref_titles,
        required_titles=required_titles,
        required_phrases=required_phrases,
        case_title=state.get("case_title"),
        gold_disease_name=state.get("gold_disease_name"),
        module_kind="doctor",
        gold_matches_case=bool(state.get("gold_matches_case")),
        diagnoses=state.get("canonical_diagnoses", []),
    )
    return {
        "doctor_module": doctor,
        "reference_titles": _merge_reference_titles(state.get("reference_titles"), ref_titles),
    }


def nurse_agent(state: TeachState) -> TeachState:
    _, nurse, _ = _split_gold_modules(state.get("gold_paragraphs", []))
    llm = state.get("llm")
    if llm is None:
        raise RuntimeError("未启用LLM配置，无法生成护理教学模块")
    header, prefix_lines, required_titles, required_phrases = _module_outline_for_case(
        nurse,
        module_kind="nurse",
        gold_matches_case=bool(state.get("gold_matches_case")),
        state=state,
    )
    ref_paras, ref_titles = _agentic_retrieve_reference_paragraphs(
        state=state,
        llm=llm,
        module_name="护理模块",
        audience_line=header or "护理模块",
        required_titles=required_titles,
        required_phrases=required_phrases,
    )
    nurse = _llm_generate_module(
        llm=llm,
        header=header or "护理模块",
        prefix_lines=prefix_lines,
        case_base_paragraphs=state.get("case_base_paragraphs", []),
        exemplar_paragraphs=nurse,
        advanced_report=state.get("advanced_report"),
        reference_paragraphs=ref_paras,
        reference_titles=ref_titles,
        required_titles=required_titles,
        required_phrases=required_phrases,
        case_title=state.get("case_title"),
        gold_disease_name=state.get("gold_disease_name"),
        module_kind="nurse",
        gold_matches_case=bool(state.get("gold_matches_case")),
        diagnoses=state.get("canonical_diagnoses", []),
    )
    return {
        "nurse_module": nurse,
        "reference_titles": _merge_reference_titles(state.get("reference_titles"), ref_titles),
    }


def patient_agent(state: TeachState) -> TeachState:
    _, _, patient = _split_gold_modules(state.get("gold_paragraphs", []))
    llm = state.get("llm")
    if llm is None:
        raise RuntimeError("未启用LLM配置，无法生成患者健康宣教模块")
    header, prefix_lines, required_titles, required_phrases = _module_outline_for_case(
        patient,
        module_kind="patient",
        gold_matches_case=bool(state.get("gold_matches_case")),
        state=state,
    )
    ref_paras, ref_titles = _agentic_retrieve_reference_paragraphs(
        state=state,
        llm=llm,
        module_name="患者宣教模块",
        audience_line=header or "患者健康宣教模块",
        required_titles=required_titles,
        required_phrases=required_phrases,
    )
    patient = _llm_generate_module(
        llm=llm,
        header=header or "患者健康宣教模块",
        prefix_lines=prefix_lines,
        case_base_paragraphs=state.get("case_base_paragraphs", []),
        exemplar_paragraphs=patient,
        advanced_report=state.get("advanced_report"),
        reference_paragraphs=ref_paras,
        reference_titles=ref_titles,
        required_titles=required_titles,
        required_phrases=required_phrases,
        case_title=state.get("case_title"),
        gold_disease_name=state.get("gold_disease_name"),
        module_kind="patient",
        gold_matches_case=bool(state.get("gold_matches_case")),
        diagnoses=state.get("canonical_diagnoses", []),
    )
    return {
        "patient_module": patient,
        "reference_titles": _merge_reference_titles(state.get("reference_titles"), ref_titles),
    }


def _facts_from_advanced_report(report: dict | None, fallback_diagnoses: list[str]) -> CaseFacts | None:
    if not report:
        return None
    vitals_in = (report.get("vitals") or {}) if isinstance(report.get("vitals"), dict) else {}
    vitals: dict[str, str] = {}
    if vitals_in.get("T"):
        vitals["T"] = str(vitals_in["T"])
    if vitals_in.get("P"):
        vitals["P"] = str(vitals_in["P"])
    if vitals_in.get("R"):
        vitals["R"] = str(vitals_in["R"])
    if vitals_in.get("BP"):
        vitals["BP"] = str(vitals_in["BP"])
    if vitals_in.get("SpO2"):
        vitals["SpO₂"] = str(vitals_in["SpO2"])

    labs_in = report.get("key_labs") if isinstance(report.get("key_labs"), dict) else {}
    labs = {str(k): str(v) for k, v in (labs_in or {}).items() if v is not None and str(v).strip()}

    imaging_in = report.get("key_imaging") if isinstance(report.get("key_imaging"), list) else []
    imaging = [str(x).strip() for x in imaging_in if str(x).strip()]

    actions_in = report.get("key_actions") if isinstance(report.get("key_actions"), list) else []
    actions = [str(x).strip() for x in actions_in if str(x).strip()]

    diagnoses_in = report.get("diagnoses") if isinstance(report.get("diagnoses"), list) else []
    diagnoses = [str(x).strip() for x in diagnoses_in if str(x).strip()] or list(fallback_diagnoses or [])

    return CaseFacts(
        diagnoses=diagnoses,
        vitals=vitals,
        labs=labs,
        imaging=imaging,
        key_actions=actions,
    )


def _llm_align_module(
    llm: LLMConfig,
    header: str,
    prefix_lines: list[str],
    align_paras: list[str],
    module_paragraphs: list[str],
    advanced_report: dict | None,
    reference_paragraphs: list[str] | None = None,
    reference_titles: list[str] | None = None,
    required_titles: list[str] | None = None,
    required_phrases: list[str] | None = None,
    exemplar_reference_lines: list[str] | None = None,
) -> list[str]:
    report_text = json.dumps(advanced_report or {}, ensure_ascii=False)
    module_text = "\n".join(module_paragraphs[:220])
    align_text = "\n".join(align_paras)
    ref_text = "\n".join((reference_paragraphs or [])[:20])
    ref_titles_text = "\n".join(f"- {x}" for x in (reference_titles or []) if x and x.strip())
    prefix_text = "\n".join(prefix_lines or [])
    titles_text = "\n".join(required_titles or [])
    phrases_text = "\n".join(required_phrases or [])
    exemplar_reference_text = "\n".join(exemplar_reference_lines or [])
    messages = [
        {
            "role": "system",
            "content": "你是对齐层校验Agent，负责在不改变章节结构的前提下纠正事实冲突。只能输出纯文本段落，每行一段。",
        },
        {
            "role": "user",
            "content": "\n".join(
                [
                    "请对【待校对模块】进行事实对齐与语言修订：",
                    "1) 以【对齐事实】为准，纠正模块里与其冲突的表述。",
                    "2) 章节结构与小节标题尽量保持不变。",
                    "3) 不要编造新数值；如果原文出现不确定数值，改为更泛化表述。",
                    "4) 输出仍然只包含该模块内容。",
                    f"5) 第一行必须完全等于：{header}",
                    f"6) 第一行之后若有固定引导行，必须按顺序出现：{(prefix_text if prefix_text else '（无）')}",
                    "7) 不要输出“病例诊断（对齐事实）/生命体征（对齐事实）/关键检验（对齐事实）...”这些行（这些由系统统一注入）。",
                    "8) 【参考资料检索片段】仅用于补充或修订通用医学表述，不要将其写成本病例特异事实。",
                    "9) 输出必须保留并覆盖【必含小节】；不要删减这些小节标题。",
                    "10) 不要额外增加“适用对象”等旧模板字段。",
                    "11) 若金标准示例把短提示、警示语、症状条目拆成多行，请保持接近的分段粒度，不要合并成一整段。",
                    "12) 若模块含参考文献或“本文参考：”结尾，只能从【建议参考文献标题】中逐字选取；不得新增、改写、扩写作者年份，也不要保留与当前病例无关的条目。",
                    "",
                    "【固定引导行（若有则需按顺序出现）】",
                    prefix_text or "（无）",
                    "",
                    "【必含小节（标题需按顺序出现）】",
                    titles_text or "（无）",
                    "",
                    "【需覆盖的关键要点】",
                    phrases_text or "（无）",
                    "",
                    "【金标准示例中的参考文献/结尾参考写法】",
                    exemplar_reference_text or "（无）",
                    "",
                    "【高级医生结构化报告（JSON）】",
                    report_text,
                    "",
                    "【建议参考文献标题】",
                    ref_titles_text or "（无）",
                    "",
                    "【参考资料检索片段】",
                    ref_text or "（无）",
                    "",
                    "【对齐事实（将由系统统一注入）】",
                    align_text,
                    "",
                    "【待校对模块】",
                    module_text,
                ]
            ),
        },
    ]
    last_filtered: list[str] = []
    for _ in range(2):
        out = chat_completions_create(llm, messages=messages, temperature=0.1, max_tokens=3000)
        paras = _ensure_module_header(_parse_llm_paragraphs(out), header, prefix_lines)
        paras = _canonicalize_required_titles(paras, required_titles)
        filtered: list[str] = []
        for p in paras:
            if p.startswith("病例诊断（对齐事实") or p.startswith("生命体征（对齐事实") or p.startswith("关键检验（对齐事实") or p.startswith("关键影像/检查（对齐事实") or p.startswith("关键处置（对齐事实"):
                continue
            if p.startswith("适用对象："):
                continue
            filtered.append(p)
        miss_titles, miss_phrases = _missing_structure(filtered, prefix_lines or [], required_titles or [], required_phrases or [])
        if not miss_titles and not miss_phrases:
            return filtered
        last_filtered = filtered
        messages = [
            messages[0],
            {
                "role": "user",
                "content": "\n".join(
                    [
                        "你上一轮对齐输出未满足结构要求，请在不改变整体章节逻辑的前提下补全缺失小节并重写完整模块。",
                        "",
                        f"缺失小节标题：{('；'.join(miss_titles) if miss_titles else '无')}",
                        f"缺失子环节要点：{('；'.join(miss_phrases) if miss_phrases else '无')}",
                        "",
                        "【固定引导行（若有则需按顺序出现）】",
                        prefix_text or "（无）",
                        "",
                        "【必含小节（标题需按顺序出现）】",
                        titles_text or "（无）",
                        "",
                        "【需覆盖的关键要点】",
                        phrases_text or "（无）",
                        "",
                        "【金标准示例中的参考文献/结尾参考写法】",
                        exemplar_reference_text or "（无）",
                        "",
                        "【高级医生结构化报告（JSON）】",
                        report_text,
                        "",
                        "【建议参考文献标题】",
                        ref_titles_text or "（无）",
                        "",
                        "【参考资料检索片段】",
                        ref_text or "（无）",
                        "",
                        "【对齐事实（将由系统统一注入）】",
                        align_text,
                        "",
                        "【上一轮对齐输出（供你修订，不要原样复述）】",
                        "\n".join(last_filtered[:260]),
                        "",
                        "【待校对模块（原始版本）】",
                        module_text,
                    ]
                ),
            },
        ]
    return last_filtered


def align_facts(state: TeachState) -> TeachState:
    fallback_diags = state.get("canonical_diagnoses", [])
    facts = _facts_from_advanced_report(state.get("advanced_report"), fallback_diags)
    if facts is None:
        raise RuntimeError("缺少高级医生结构化报告，无法进行事实对齐")
    align_paras = facts.to_alignment_paragraphs()
    llm = state.get("llm")
    if llm is None:
        raise RuntimeError("未启用LLM配置，无法进行事实对齐")

    aligned_reference_titles = list(state.get("reference_titles", []))
    doctor_ex, nurse_ex, patient_ex = _split_gold_modules(state.get("gold_paragraphs", []))

    def rebuild(module_paras: list[str], exemplar_paras: list[str], module_kind: str) -> list[str]:
        nonlocal aligned_reference_titles
        if not module_paras:
            return module_paras
        kept: list[str] = []
        for p in module_paras:
            if p.startswith("病例诊断（对齐") or p.startswith("病例诊断（对齐事实") or p.startswith("生命体征（对齐事实") or p.startswith("关键检验（对齐事实") or p.startswith("关键影像/检查（对齐事实") or p.startswith("关键处置（对齐事实"):
                continue
            if p.startswith("适用对象："):
                continue
            kept.append(p)

        if _contains_offtopic_module_content(kept, state):
            kept = []

        header_guess, prefix_lines, required_titles, required_phrases = _module_outline_for_case(
            exemplar_paras,
            module_kind=module_kind,
            gold_matches_case=bool(state.get("gold_matches_case")),
            state=state,
        )
        exemplar_reference_lines = _extract_exemplar_reference_lines(exemplar_paras)
        header_guess = header_guess or (kept[0] if kept else "")
        align_query = "\n".join(
            [
                state.get("case_title", ""),
                "；".join(state.get("canonical_diagnoses", [])),
                header_guess,
                "\n".join(kept[:80]),
                "\n".join(align_paras),
            ]
        )
        ref_hits = _retrieve_reference_hits_multi(state, [align_query], top_k_per_query=4, max_hits=4)
        ref_paras = _format_reference_paragraphs(ref_hits)
        ref_titles = _filter_reference_titles_by_relevance(state, _reference_titles_from_hits(state, ref_hits))
        aligned_reference_titles = _merge_reference_titles(aligned_reference_titles, ref_titles)
        rewritten = _llm_align_module(
            llm=llm,
            header=header_guess,
            prefix_lines=prefix_lines,
            align_paras=align_paras,
            module_paragraphs=kept,
            advanced_report=state.get("advanced_report"),
            reference_paragraphs=ref_paras,
            reference_titles=ref_titles,
            required_titles=required_titles,
            required_phrases=required_phrases,
            exemplar_reference_lines=exemplar_reference_lines,
        )
        rewritten = _postprocess_module_paragraphs(
            rewritten,
            module_kind=module_kind,
            reference_titles=ref_titles,
            case_title=state.get("case_title", ""),
            diagnoses=state.get("canonical_diagnoses", []),
            case_excerpt="\n".join(state.get("case_base_paragraphs", [])[:40]),
        )
        return rewritten

    doctor = rebuild(state.get("doctor_module", []), doctor_ex, "doctor")
    nurse = rebuild(state.get("nurse_module", []), nurse_ex, "nurse")
    patient = rebuild(state.get("patient_module", []), patient_ex, "patient")

    return {
        "facts": facts,
        "doctor_module": doctor,
        "nurse_module": nurse,
        "patient_module": patient,
        "reference_titles": aligned_reference_titles,
        "conflict_report": [],
    }



def align_and_write(state: TeachState) -> TeachState:
    out_paras: list[str] = []
    out_paras.extend(_build_output_case_paragraphs(state))
    out_paras.extend(state.get("doctor_module", []))
    out_paras.extend(state.get("nurse_module", []))
    out_paras.extend(state.get("patient_module", []))

    output_dir = Path(state.get("output_dir", "./output"))

    case_path = str(state.get("case_path", ""))
    stem = Path(case_path).stem if case_path else state.get("case_title", "未命名病例")
    fname = f"{stem}_AI教学案例.docx"

    out_path = output_dir / fname
    #if out_path.exists():
    #    return {"output_path": str(out_path)}

    write_docx_paragraphs(out_path, out_paras)
    return {"output_path": str(out_path)}


def build_graph() -> "langgraph.graph.CompiledGraph":
    graph = StateGraph(TeachState)
    graph.add_node("load_case", load_case)
    graph.add_node("select_gold", select_gold)
    graph.add_node("advanced_doctor", advanced_doctor)
    graph.add_node("junior_doctor_agent", junior_doctor_agent)
    graph.add_node("nurse_agent", nurse_agent)
    graph.add_node("patient_agent", patient_agent)
    graph.add_node("align_facts", align_facts)
    graph.add_node("align_and_write", align_and_write)

    graph.set_entry_point("load_case")
    graph.add_edge("load_case", "select_gold")
    graph.add_edge("select_gold", "advanced_doctor")
    graph.add_edge("advanced_doctor", "junior_doctor_agent")
    graph.add_edge("junior_doctor_agent", "nurse_agent")
    graph.add_edge("nurse_agent", "patient_agent")
    graph.add_edge("patient_agent", "align_facts")
    graph.add_edge("align_facts", "align_and_write")
    graph.add_edge("align_and_write", END)
    return graph.compile()
