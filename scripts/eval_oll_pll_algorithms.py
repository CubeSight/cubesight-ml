"""Evaluate OLL and PLL solvers (penalties, no_penalties, PyCuber) vs top-5.

Runs Beam Search (and/or PyCuber) in a single fixed cube orientation on every
OLL and PLL setup from data/algorithms/oll_pll.json, matches solutions against
SpeedCubeDB's top-5 algorithms while ignoring leading/trailing rotations and
U/U'/U2 moves, and writes structured summary + per-case results to JSON.

Example:
    uv run python scripts/eval_oll_pll_algorithms.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pycuber as pc
import torch
from pycuber.solver.cfop import OLLSolver, PLLSolver
from rich.console import Console
from rich.table import Table

from cubesight_ml.cube.layout import SOLVED_FLAT
from cubesight_ml.cube.moves import (
    MOVE_TO_INDEX,
    ROTATION_MOVE_SET,
    parse_move_penalties,
)
from cubesight_ml.cube.torch_ops import TorchCubeOps
from cubesight_ml.datasets.reco_scraper import (
    VALID_MOVE_SET,
    normalize_cube_move,
)
from cubesight_ml.search.beam_search.beam_search import BeamSearch
from cubesight_ml.search.beam_search.utils import BeamSearchRubiksCubeHandler
from cubesight_ml.stages.definitions import STAGES, Stage
from cubesight_ml.stages.goal_checker import StageGoalChecker
from cubesight_ml.training.checkpointing import load_model_from_checkpoint

if TYPE_CHECKING:
    import numpy as np

STRIP_EDGE_MOVES: frozenset[str] = frozenset(
    {"U", "U'", "U2", *ROTATION_MOVE_SET}
)


def strip_edge_moves(moves: list[str] | str) -> list[str]:
    """Strips consecutive leading and trailing U/U'/U2 and rotation moves."""
    tokens = moves.split() if isinstance(moves, str) else list(moves)
    start = 0
    end = len(tokens)
    while start < end and tokens[start] in STRIP_EDGE_MOVES:
        start += 1
    while end > start and tokens[end - 1] in STRIP_EDGE_MOVES:
        end -= 1
    return tokens[start:end]


def match_top5(
    solution_moves: list[str], reference_algs: list[str]
) -> tuple[int | None, str | None]:
    """Finds the 1-based rank of the solution among top-5 reference algs."""
    sol_core = strip_edge_moves(solution_moves)
    for rank, ref_alg in enumerate(reference_algs, start=1):
        if strip_edge_moves(ref_alg) == sol_core:
            return rank, ref_alg
    return None, None


def build_case_state(
    ops: TorchCubeOps, solved_46: torch.Tensor, setup_str: str
) -> torch.Tensor:
    """Applies a setup sequence to the solved 46-int state."""
    curr = solved_46.clone()
    for move in setup_str.split():
        idx = torch.tensor(
            [MOVE_TO_INDEX[move]], dtype=torch.long, device=curr.device
        )
        curr = ops.apply_moves(curr, idx)
    return curr[0]


def _build_stage_output(
    stage_cases: dict[str, dict[str, Any]],
    solved_outputs: dict[str, tuple[list[str], float] | None],
    extra_meta: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Builds summary and per-case top-5 match records for one solver/stage."""
    per_case: dict[str, dict[str, Any]] = {}
    rank_counts = {str(r): 0 for r in range(1, 6)}
    solved_count = 0
    in_top5_count = 0
    etm_lengths: list[int] = []
    stm_lengths: list[int] = []
    costs: list[float] = []

    for case_name, entry in stage_cases.items():
        outcome = solved_outputs[case_name]
        if outcome is not None:
            solved_count += 1
            move_names, raw_cost = outcome
            sol_str = " ".join(move_names)
            sol_stripped = " ".join(strip_edge_moves(move_names))
            rank, matched_ref = match_top5(move_names, entry["algorithms"])
            etm_len = len(move_names)
            stm_len = sum(1 for m in move_names if MOVE_TO_INDEX[m] < 45)
            cost = round(float(raw_cost), 4)
            etm_lengths.append(etm_len)
            stm_lengths.append(stm_len)
            costs.append(float(raw_cost))
            if rank is not None:
                in_top5_count += 1
                if str(rank) in rank_counts:
                    rank_counts[str(rank)] += 1
            per_case[case_name] = {
                "solved": True,
                "solution": sol_str,
                "solution_stripped": sol_stripped,
                "in_top5": rank is not None,
                "top5_rank": rank,
                "matched_reference": matched_ref,
                "etm_length": etm_len,
                "stm_length": stm_len,
                "cost": cost,
            }
        else:
            per_case[case_name] = {
                "solved": False,
                "solution": None,
                "solution_stripped": None,
                "in_top5": False,
                "top5_rank": None,
                "matched_reference": None,
                "etm_length": None,
                "stm_length": None,
                "cost": None,
            }

    total_cases = len(stage_cases)
    summary: dict[str, Any] = {
        **extra_meta,
        "total_cases": total_cases,
        "solved": solved_count,
        "solve_rate": (solved_count / total_cases if total_cases else 0.0),
        "in_top5": in_top5_count,
        "in_top1": rank_counts["1"],
        "top5_rate": (in_top5_count / total_cases if total_cases else 0.0),
        "top5_rate_of_solved": (
            in_top5_count / solved_count if solved_count else 0.0
        ),
        "rank_counts": rank_counts,
        "mean_etm_length": (
            round(sum(etm_lengths) / len(etm_lengths), 3)
            if etm_lengths
            else None
        ),
        "mean_stm_length": (
            round(sum(stm_lengths) / len(stm_lengths), 3)
            if stm_lengths
            else None
        ),
        "mean_cost": (round(sum(costs) / len(costs), 3) if costs else None),
    }
    return summary, per_case


def evaluate_model_on_stage(
    stage_enum: Stage,
    ckpt_path: Path,
    stage_cases: dict[str, dict[str, Any]],
    case_states: dict[str, torch.Tensor],
    beam_width: int,
    max_steps: int,
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Runs one stage checkpoint on all cases and returns summary + details."""
    model = load_model_from_checkpoint(ckpt_path, device=device)
    checker = StageGoalChecker(STAGES[stage_enum], device=device)
    checker.set_target_color(3)

    handler = BeamSearchRubiksCubeHandler(
        goal_checker=checker,
        use_stm=True,
        use_double_moves=True,
        include_rotations=True,
        device=device,
    )
    searcher = BeamSearch(
        model=model,
        puzzle_handler=handler,
        batch_size=batch_size,
        move_penalties=None,
        use_stm=True,
        device=device,
    )

    solved_outputs: dict[str, tuple[list[str], float] | None] = {}
    for case_name in stage_cases:
        sol, _steps, stats = searcher.find_solution(
            case_states[case_name],
            beam_width=beam_width,
            num_steps=max_steps,
        )
        if sol is not None:
            solved_outputs[case_name] = (
                list(stats["move_names"]),
                float(stats["total_cost"]),
            )
        else:
            solved_outputs[case_name] = None

    summary, per_case = _build_stage_output(
        stage_cases=stage_cases,
        solved_outputs=solved_outputs,
        extra_meta={"checkpoint": str(ckpt_path)},
    )

    del searcher, model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return summary, per_case


def evaluate_pycuber_on_stage(
    stage_name: str,
    stage_enum: Stage,
    stage_cases: dict[str, dict[str, Any]],
    case_states: dict[str, torch.Tensor],
    ops: TorchCubeOps,
    ergo_penalties: np.ndarray,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Runs PyCuber's OLLSolver or PLLSolver on all cases and verifies them."""
    solver_cls = OLLSolver if stage_name == "OLL" else PLLSolver
    checker = StageGoalChecker(STAGES[stage_enum], device="cpu")
    checker.set_target_color(3)

    solved_outputs: dict[str, tuple[list[str], float] | None] = {}
    for case_name, entry in stage_cases.items():
        cube = pc.Cube()
        cube(pc.Formula(entry["setup"]))
        try:
            formula = solver_cls(cube).solve()
        except Exception:  # noqa: BLE001
            solved_outputs[case_name] = None
            continue

        move_names: list[str] = []
        for step in formula:
            norm = normalize_cube_move(str(step))
            if not norm:
                continue
            if norm not in VALID_MOVE_SET:
                msg = (
                    f"Unrecognized PyCuber token {str(step)!r} "
                    f"(normalized: {norm!r}) on {stage_name} {case_name}"
                )
                raise ValueError(msg)
            move_names.append(norm)

        curr = case_states[case_name].unsqueeze(0).clone()
        for move in move_names:
            idx = torch.tensor([MOVE_TO_INDEX[move]], dtype=torch.long)
            curr = ops.apply_moves(curr, idx)
        if not bool(checker.is_goal(checker.align_to_d(curr))[0].item()):
            solved_outputs[case_name] = None
            continue

        cost = sum(
            1.0 + float(ergo_penalties[MOVE_TO_INDEX[m]]) for m in move_names
        )
        solved_outputs[case_name] = (move_names, cost)

    return _build_stage_output(
        stage_cases=stage_cases,
        solved_outputs=solved_outputs,
        extra_meta={"solver": f"pycuber.{solver_cls.__name__}"},
    )


def print_summary_table(
    summary: dict[str, dict[str, Any]], output_path: Path
) -> None:
    """Prints a rich summary table of OLL/PLL top-5 placements."""
    console = Console()
    table = Table(
        title="OLL & PLL Top-5 Algorithm Match Summary", border_style="cyan"
    )
    table.add_column("Stage", style="bold white")
    table.add_column("Model", style="bold")
    table.add_column("Solved", justify="right")
    table.add_column("In Top 5", justify="right", style="green")
    table.add_column("In Top 1", justify="right")
    table.add_column("Ranks (1/2/3/4/5)", justify="center")
    table.add_column("Mean ETM", justify="right")
    table.add_column("Mean Cost", justify="right")

    for stage_name in ("OLL", "PLL"):
        for model_key, s in summary[stage_name].items():
            rc = s["rank_counts"]
            ranks_str = "/".join(str(rc[str(r)]) for r in range(1, 6))
            mean_etm = (
                f"{s['mean_etm_length']:.2f}"
                if s["mean_etm_length"] is not None
                else "-"
            )
            mean_cost = (
                f"{s['mean_cost']:.2f}" if s["mean_cost"] is not None else "-"
            )
            table.add_row(
                stage_name,
                model_key,
                f"{s['solved']}/{s['total_cases']}",
                f"{s['in_top5']}/{s['total_cases']} ({s['top5_rate']:.1%})",
                f"{s['in_top1']}/{s['total_cases']}",
                ranks_str,
                mean_etm,
                mean_cost,
            )

    console.print(table)
    console.print(f"Results saved to: [bold]{output_path}[/bold]")


def parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Compare OLL and PLL solvers (penalties, no_penalties, PyCuber) "
            "against SpeedCubeDB top-5 algorithms."
        )
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["penalties", "no_penalties", "pycuber"],
        default=["penalties", "no_penalties", "pycuber"],
        help="Which solvers to evaluate (default: all three).",
    )
    parser.add_argument(
        "--ergonomic_penalties",
        type=Path,
        default=Path("presets/data_driven_penalties.json"),
        help="Penalties JSON used to score PyCuber move costs.",
    )
    parser.add_argument(
        "--algorithms",
        type=Path,
        default=Path("data/algorithms/oll_pll.json"),
        help="Path to downloaded OLL/PLL reference algorithms JSON.",
    )
    parser.add_argument(
        "--oll_penalties",
        type=Path,
        default=Path("runs/davi/oll/20261110_155947_penalties/final_model.pt"),
        help="Checkpoint path for OLL penalties model.",
    )
    parser.add_argument(
        "--oll_no_penalties",
        type=Path,
        default=Path(
            "runs/davi/oll/20261217_094448_no_penalties/final_model.pt"
        ),
        help="Checkpoint path for OLL no_penalties model.",
    )
    parser.add_argument(
        "--pll_penalties",
        type=Path,
        default=Path("runs/davi/pll/20261110_155947_penalties/final_model.pt"),
        help="Checkpoint path for PLL penalties model.",
    )
    parser.add_argument(
        "--pll_no_penalties",
        type=Path,
        default=Path(
            "runs/davi/pll/20261217_094448_no_penalties/final_model.pt"
        ),
        help="Checkpoint path for PLL no_penalties model.",
    )
    parser.add_argument(
        "--beam_width",
        type=int,
        default=5000,
        help="Beam search width (default: 5000).",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=25,
        help="Maximum search steps per case (default: 25).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4096,
        help="Batch size for beam search expansion (default: 4096).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run inference on.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/eval/oll_pll_comparison/results.json"),
        help="Output JSON path.",
    )
    return parser.parse_args()


def main() -> None:
    """Evaluates all four models on OLL/PLL cases and writes results JSON."""
    args = parse_args()
    device = torch.device(args.device)

    raw_data: dict[str, dict[str, dict[str, Any]]] = json.loads(
        args.algorithms.read_text(encoding="utf-8")
    )

    ops = TorchCubeOps(use_stm=True, device="cpu")
    solved_46 = torch.tensor(
        [*SOLVED_FLAT, 0, 1, 2, 3, 4, 5], dtype=torch.long
    ).unsqueeze(0)

    stage_configs = [
        (
            "OLL",
            Stage.OLL,
            {
                "penalties": args.oll_penalties,
                "no_penalties": args.oll_no_penalties,
            },
        ),
        (
            "PLL",
            Stage.PLL,
            {
                "penalties": args.pll_penalties,
                "no_penalties": args.pll_no_penalties,
            },
        ),
    ]

    ergo_penalties = parse_move_penalties(args.ergonomic_penalties)

    summary: dict[str, dict[str, Any]] = {}
    cases_out: dict[str, dict[str, dict[str, Any]]] = {}

    for stage_name, stage_enum, ckpts in stage_configs:
        stage_cases = raw_data[stage_name]
        case_states = {
            cname: build_case_state(ops, solved_46, entry["setup"])
            for cname, entry in stage_cases.items()
        }

        summary[stage_name] = {}
        model_results: dict[str, dict[str, dict[str, Any]]] = {}
        for model_key in args.models:
            if model_key == "pycuber":
                stage_summary, per_case = evaluate_pycuber_on_stage(
                    stage_name=stage_name,
                    stage_enum=stage_enum,
                    stage_cases=stage_cases,
                    case_states=case_states,
                    ops=ops,
                    ergo_penalties=ergo_penalties,
                )
            else:
                stage_summary, per_case = evaluate_model_on_stage(
                    stage_enum=stage_enum,
                    ckpt_path=ckpts[model_key],
                    stage_cases=stage_cases,
                    case_states=case_states,
                    beam_width=args.beam_width,
                    max_steps=args.max_steps,
                    batch_size=args.batch_size,
                    device=device,
                )
            summary[stage_name][model_key] = stage_summary
            model_results[model_key] = per_case

        cases_out[stage_name] = {
            cname: {
                "setup": entry["setup"],
                "reference_top5": entry["algorithms"],
                **{mk: model_results[mk][cname] for mk in args.models},
            }
            for cname, entry in stage_cases.items()
        }

    results = {
        "config": {
            "algorithms_file": str(args.algorithms),
            "models": list(args.models),
            "ergonomic_penalties_file": str(args.ergonomic_penalties),
            "beam_width": args.beam_width,
            "max_steps": args.max_steps,
            "batch_size": args.batch_size,
            "device": str(device),
            "fixed_target_color": 3,
            "strip_edge_moves": sorted(STRIP_EDGE_MOVES),
        },
        "summary": summary,
        "cases": cases_out,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    print_summary_table(summary, args.output)


if __name__ == "__main__":
    main()
