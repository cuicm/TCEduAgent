from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .graph import build_graph
from .llm import LLMConfig, default_base_url, default_embedding_model
from .rag import GoldKnowledgeBase, ReferenceKnowledgeBase


def _iter_case_files(cases_dir: Path) -> list[Path]:
    return sorted([p for p in cases_dir.glob("*.docx") if p.is_file()])


def _load_reference_kb(
    references_dir: Path,
    llm: LLMConfig,
    *,
    required: bool,
    name: str,
) -> ReferenceKnowledgeBase | None:
    try:
        return ReferenceKnowledgeBase(references_dir, llm=llm)
    except (FileNotFoundError, RuntimeError) as e:
        if required:
            raise
        print(f"WARNING 跳过{name}参考库：{e}", file=sys.stderr)
        return None


def _build_reference_kbs(references_dir: Path, llm: LLMConfig) -> dict[str, ReferenceKnowledgeBase]:
    references_dir = Path(references_dir)
    common_dir = references_dir / "common"
    nurse_dir = references_dir / "nurse"
    kbs: dict[str, ReferenceKnowledgeBase] = {}

    if common_dir.is_dir():
        common_kb = _load_reference_kb(common_dir, llm=llm, required=True, name="common")
    elif any(references_dir.glob("*.pdf")):
        common_kb = _load_reference_kb(references_dir, llm=llm, required=True, name="common")
    else:
        raise FileNotFoundError(f"未在 {common_dir} 或 {references_dir} 找到通用参考资料 PDF")
    if common_kb is None:
        raise RuntimeError("通用参考库初始化失败")
    kbs["common"] = common_kb

    if nurse_dir.is_dir() and any(nurse_dir.glob("*.pdf")):
        nurse_kb = _load_reference_kb(nurse_dir, llm=llm, required=False, name="nurse")
        if nurse_kb is not None:
            kbs["nurse"] = nurse_kb

    return kbs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases_dir", default="./data/cases")
    parser.add_argument("--gold_dir", default="./data/gold")
    parser.add_argument("--references_dir", default="./data/references")
    parser.add_argument("--output_dir", default="./output")
    parser.add_argument("--case", default=None)
    parser.add_argument("--provider", default=os.getenv("TEACH_AGENT_PROVIDER", "dashscope"), choices=["openai", "dashscope"])
    parser.add_argument("--model", default=os.getenv("TEACH_AGENT_MODEL", ""))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--embedding_model",
        default=os.getenv(
            "TEACH_AGENT_EMBEDDING_MODEL",
            default_embedding_model(os.getenv("TEACH_AGENT_PROVIDER", "dashscope")),
        ),
    )
    parser.add_argument("--base_url", default=os.getenv("TEACH_AGENT_BASE_URL", ""))
    parser.add_argument("--api_key_env", default="")
    args = parser.parse_args()

    llm_config = LLMConfig(
        provider=args.provider,
        model=args.model,
        embedding_model=args.embedding_model,
        base_url=(args.base_url.strip() or default_base_url(args.provider)),
        api_key_env=args.api_key_env,
    )
    kb = GoldKnowledgeBase(args.gold_dir, llm=llm_config)
    ref_kbs = _build_reference_kbs(Path(args.references_dir), llm=llm_config)
    graph = build_graph()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.case:
        case_files = [Path(args.case)]
    else:
        case_files = _iter_case_files(Path(args.cases_dir))

    if not case_files:
        raise FileNotFoundError("未找到任何 .docx 病例文件")

    for fp in case_files:
        stem = fp.stem
        expected_case_docx = output_dir / f"{stem}_AI教学案例.docx"
        expected_report_json = output_dir / f"{stem}_高级医生结构化报告.json"
        if not args.overwrite and expected_case_docx.exists() and expected_report_json.exists():
            print(str(expected_case_docx))
            continue

        state = {
            "case_path": str(fp),
            "kb": kb,
            "ref_kb": ref_kbs["common"],
            "ref_kbs": ref_kbs,
            "output_dir": str(output_dir),
            "llm": llm_config,
        }
        try:
            result = graph.invoke(state)
        except Exception as e:
            print(f"FAILED {fp}: {str(e)[:300]}")
            continue
        print(result["output_path"])


if __name__ == "__main__":
    main()
