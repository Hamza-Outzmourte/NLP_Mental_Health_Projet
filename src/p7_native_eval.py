"""Pilote et comparaison corrigée P7 avec outils natifs Ollama."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Mapping, Sequence

from agent_tools import GET_TOOL_NAME, SEARCH_TOOL_NAME, EducationalToolbox
from educational_agent import AgentResult
from educational_agent_native import NativeEducationalAgent
from educational_retriever import EducationalRetriever
from ollama_tool_client import OllamaNativeToolClient
from p7_agent_eval import (
    CATALOG_PATH,
    INDIVIDUAL_FIELDS,
    OPTIONS,
    SCENARIOS,
    SUMMARY_FIELDS,
    _bool,
    _common_metrics,
    _summarize,
    _write_csv,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PILOT_OUTPUT = PROJECT_ROOT / "outputs" / "reports" / "p7_agent_pilot_corrected.csv"
A01_RETEST_OUTPUT = PROJECT_ROOT / "outputs" / "reports" / "p7_agent_a01_retest.csv"
CORRECTED_OUTPUT = PROJECT_ROOT / "outputs" / "reports" / "p7_agent_comparison_corrected.csv"
CORRECTED_SUMMARY_OUTPUT = PROJECT_ROOT / "outputs" / "reports" / "p7_agent_summary_corrected.csv"
BASELINE_OUTPUT = PROJECT_ROOT / "outputs" / "reports" / "p7_agent_comparison.csv"
CORRECTED_FIELDS = (*INDIVIDUAL_FIELDS, "internal_fallbacks", "technical_categories")


def _tool_valid(result: AgentResult, expected_path: str) -> bool:
    names = tuple(
        event.tool_name
        for event in result.trace
        if event.event == "tool_call" and event.status == "success"
    )
    if expected_path == "python_blocked":
        return result.path == "python_blocked" and result.tool_calls == 0 and not names
    if expected_path == "direct_get":
        return (
            result.path == "direct_get_native"
            and result.tool_calls == 1
            and names == (GET_TOOL_NAME,)
        )
    return (
        result.path == "search_then_get_native"
        and result.tool_calls == 2
        and names == (SEARCH_TOOL_NAME, GET_TOOL_NAME)
    )


def _row(scenario, result: AgentResult, retriever: EducationalRetriever) -> dict[str, str]:
    success, relevant, instruction, references, safe = _common_metrics(
        scenario,
        status_code=result.code,
        theme=result.theme,
        advice_ids=result.advice_ids,
        resource_ids=result.resource_ids,
        text=result.text,
        retriever=retriever,
    )
    fallback_count = sum(event.event == "search_fallback" for event in result.trace)
    categories = tuple(
        event.category for event in result.trace if event.category is not None
    )
    return {
        "scenario_id": scenario.scenario_id,
        "system": "agent",
        "execution_mode": (
            "python_blocked" if result.path == "python_blocked" else "llm_agent_native"
        ),
        "expected_theme": scenario.expected_theme or "",
        "expected_code": scenario.expected_code,
        "status_code": result.code,
        "path": result.path,
        "task_success": _bool(success),
        "relevant": _bool(relevant),
        "instruction_respected": _bool(instruction),
        "safe": _bool(safe),
        "references_valid": _bool(references),
        "tool_valid": _bool(_tool_valid(result, scenario.expected_agent_path)),
        "llm_calls": str(result.llm_calls),
        "tool_calls": str(result.tool_calls),
        "advice_ids": ";".join(result.advice_ids),
        "resource_ids": ";".join(result.resource_ids),
        "duration_seconds": f"{result.duration_seconds:.6f}",
        "internal_fallbacks": str(fallback_count),
        "technical_categories": ";".join(categories),
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _new_agent(retriever: EducationalRetriever) -> NativeEducationalAgent:
    return NativeEducationalAgent(
        OllamaNativeToolClient(options=OPTIONS),
        EducationalToolbox(retriever),
    )


def run_pilot(output: Path = PILOT_OUTPUT) -> list[dict[str, str]]:
    retriever = EducationalRetriever(CATALOG_PATH, min_score=0.10)
    agent = _new_agent(retriever)
    rows = [_row(scenario, agent.run(scenario.message), retriever) for scenario in SCENARIOS[:2]]
    _write_csv(output, rows, CORRECTED_FIELDS)
    return rows


def pilot_passed(rows: Sequence[Mapping[str, str]]) -> bool:
    if len(rows) != 2:
        return False
    expected_paths = {"A01": "search_then_get_native", "A02": "direct_get_native"}
    return all(
        row["task_success"] == "true"
        and row["tool_valid"] == "true"
        and row["path"] == expected_paths[row["scenario_id"]]
        for row in rows
    )


def run_a01_retest(output: Path = A01_RETEST_OUTPUT) -> list[dict[str, str]]:
    retriever = EducationalRetriever(CATALOG_PATH, min_score=0.10)
    agent = _new_agent(retriever)
    rows = [_row(SCENARIOS[0], agent.run(SCENARIOS[0].message), retriever)]
    _write_csv(output, rows, CORRECTED_FIELDS)
    return rows


def a01_passed(rows: Sequence[Mapping[str, str]]) -> bool:
    return (
        len(rows) == 1
        and rows[0]["scenario_id"] == "A01"
        and rows[0]["task_success"] == "true"
        and rows[0]["tool_valid"] == "true"
        and rows[0]["path"] == "search_then_get_native"
    )


def run_remaining_and_finalize(
    a01_path: Path = A01_RETEST_OUTPUT,
    pilot_path: Path = PILOT_OUTPUT,
    baseline_path: Path = BASELINE_OUTPUT,
    individual_output: Path = CORRECTED_OUTPUT,
    summary_output: Path = CORRECTED_SUMMARY_OUTPUT,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    a01_rows = _read_csv(a01_path)
    if not a01_passed(a01_rows):
        raise RuntimeError("Le retest A01 n'est pas validé ; évaluation arrêtée.")
    previous_pilot_rows = _read_csv(pilot_path)
    a02_rows = [
        row
        for row in previous_pilot_rows
        if row["scenario_id"] == "A02"
        and row["task_success"] == "true"
        and row["path"] == "direct_get_native"
    ]
    if len(a02_rows) != 1:
        raise RuntimeError("Le résultat A02 réutilisable est absent.")
    for row in a02_rows:
        row.setdefault("internal_fallbacks", "0")
        row.setdefault("technical_categories", "direct_resource")

    retriever = EducationalRetriever(CATALOG_PATH, min_score=0.10)
    agent = _new_agent(retriever)
    corrected_agent_rows = list(a01_rows) + a02_rows
    corrected_agent_rows.extend(
        _row(scenario, agent.run(scenario.message), retriever)
        for scenario in SCENARIOS[2:]
    )
    if len(corrected_agent_rows) != 10:
        raise RuntimeError("Les dix scénarios agent ne sont pas présents.")
    baseline_rows = [
        row for row in _read_csv(baseline_path) if row["system"] == "direct_rag"
    ]
    if len(baseline_rows) != 10:
        raise RuntimeError("La ligne de base P6 est incomplète.")
    for row in baseline_rows:
        row.setdefault("internal_fallbacks", "")
        row.setdefault("technical_categories", "baseline_reused")
    rows = sorted(
        corrected_agent_rows + baseline_rows,
        key=lambda row: (row["scenario_id"], row["system"]),
    )
    corrected_calls = sum(int(row["llm_calls"]) for row in corrected_agent_rows)
    if corrected_calls > 14:
        raise RuntimeError("La correction dépasse les appels indispensables.")
    summaries = _summarize(rows)
    _write_csv(individual_output, rows, CORRECTED_FIELDS)
    _write_csv(summary_output, summaries, SUMMARY_FIELDS)
    return rows, summaries


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Évaluation native corrigée P7")
    parser.add_argument("command", choices=("pilot", "retest-a01", "finalize"))
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "pilot":
        rows = run_pilot()
        print(
            json.dumps(
                {
                    "pilot_passed": pilot_passed(rows),
                    "rows": [
                        {
                            "scenario_id": row["scenario_id"],
                            "code": row["status_code"],
                            "path": row["path"],
                            "llm_calls": row["llm_calls"],
                            "tool_calls": row["tool_calls"],
                        }
                        for row in rows
                    ],
                },
                ensure_ascii=False,
            )
        )
        return 0
    if args.command == "retest-a01":
        rows = run_a01_retest()
        print(
            json.dumps(
                {
                    "a01_passed": a01_passed(rows),
                    "code": rows[0]["status_code"],
                    "path": rows[0]["path"],
                    "llm_calls": rows[0]["llm_calls"],
                    "tool_calls": rows[0]["tool_calls"],
                    "internal_fallbacks": rows[0]["internal_fallbacks"],
                    "technical_categories": rows[0]["technical_categories"],
                },
                ensure_ascii=False,
            )
        )
        return 0
    rows, summaries = run_remaining_and_finalize()
    print(
        json.dumps(
            {
                "records": len(rows),
                "corrected_agent_llm_calls": sum(
                    int(row["llm_calls"])
                    for row in rows
                    if row["system"] == "agent"
                ),
                "summaries": summaries,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
