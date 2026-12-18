"""CLI script to download top OLL and PLL algorithms from SpeedCubeDB.

Scrapes the top community-voted algorithms for all 57 OLL and 21 PLL cases
from https://speedcubedb.com/, normalizes move notation, optionally verifies
every algorithm against the repository's cube simulator, and saves a simple
JSON mapping to disk.

Example:
    uv run python scripts/scrape_speedcubedb.py
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import requests
import torch
from bs4 import BeautifulSoup

if TYPE_CHECKING:
    from bs4 import Tag

from cubesight_ml.cube.layout import SOLVED_FLAT
from cubesight_ml.cube.moves import MOVE_TO_INDEX
from cubesight_ml.cube.torch_ops import TorchCubeOps
from cubesight_ml.datasets.reco_scraper import (
    VALID_MOVE_SET,
    normalize_cube_move,
)
from cubesight_ml.stages.definitions import STAGES, Stage
from cubesight_ml.stages.goal_checker import StageGoalChecker

URLS: dict[str, str] = {
    "OLL": "https://speedcubedb.com/a/3x3/OLL",
    "PLL": "https://speedcubedb.com/a/3x3/PLL",
}
MORE_ALGS_URL = "https://speedcubedb.com/category.algs.php"

EXPECTED_COUNTS: dict[str, int] = {
    "OLL": 57,
    "PLL": 21,
}

STAGE_ENUMS: dict[str, Stage] = {
    "OLL": Stage.OLL,
    "PLL": Stage.PLL,
}

REQUEST_HEADERS: dict[str, str] = {"User-Agent": "Mozilla/5.0"}
VOTES_RE = re.compile(r"Community Votes:\s*(\d+)")
SETUP_PREFIX_RE = re.compile(r"^setup:\s*", flags=re.IGNORECASE)
AUF_OPTIONS: tuple[tuple[str, ...], ...] = ((), ("U",), ("U'",), ("U2",))


def normalize_alg(raw: str) -> str:
    """Normalizes a move sequence string into canonical cube move tokens."""
    tokens: list[str] = []
    for part in raw.split():
        norm = normalize_cube_move(part)
        if not norm:
            continue
        if norm not in VALID_MOVE_SET:
            msg = f"Unrecognized move token {part!r} (normalized: {norm!r})"
            raise ValueError(msg)
        tokens.append(norm)
    return " ".join(tokens)


def _parse_alg_items(items: list[Tag]) -> list[tuple[int, str]]:
    """Extracts (votes, raw_alg) pairs from list-group-item elements."""
    candidates: list[tuple[int, str]] = []
    for li in items:
        alg_div = li.select_one("div.formatted-alg")
        if alg_div is None:
            continue
        alg_raw = alg_div.get_text(" ", strip=True)
        if not alg_raw:
            continue
        li_text = " ".join(li.stripped_strings)
        vote_match = VOTES_RE.search(li_text)
        votes = int(vote_match.group(1)) if vote_match else -1
        candidates.append((votes, alg_raw))
    return candidates


def _fetch_more_algs(
    session: requests.Session, algname: str, category: str, d_val: str
) -> list[tuple[int, str]]:
    """Fetches additional algorithms for a case via SpeedCubeDB's AJAX endpoint."""
    resp = session.get(
        MORE_ALGS_URL,
        params={"algname": algname, "cat": category, "d": d_val},
        timeout=30,
    )
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    return _parse_alg_items(soup.select("li.list-group-item"))


def scrape_stage(
    stage_name: str, url: str, top_k: int
) -> dict[str, dict[str, Any]]:
    """Scrapes all cases and top-k community-voted algorithms for one stage."""
    with requests.Session() as session:
        session.headers.update(REQUEST_HEADERS)
        resp = session.get(url, timeout=30)
        resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")
        case_divs = soup.select("div.singlealgorithm")

        parsed: list[
            tuple[str, str, list[tuple[int, str]], tuple[str, str, str] | None]
        ] = []
        for case_div in case_divs:
            case_name = str(case_div.get("data-alg") or "").strip()
            if not case_name:
                msg = f"Missing data-alg attribute in {stage_name} case block"
                raise RuntimeError(msg)

            setup_div = case_div.select_one("div.setup-case")
            setup_raw = setup_div.get_text(" ", strip=True) if setup_div else ""
            setup_clean = SETUP_PREFIX_RE.sub("", setup_raw).strip()
            setup_norm = normalize_alg(setup_clean)

            candidates = _parse_alg_items(
                case_div.select("ul.list-group > li.list-group-item")
            )
            more_btn = case_div.select_one("button.more-algs")
            more_params: tuple[str, str, str] | None = None
            if len(candidates) < top_k and more_btn is not None:
                more_params = (
                    str(more_btn.get("data-algname") or case_name),
                    str(more_btn.get("data-category") or stage_name),
                    str(more_btn.get("data-d") or "0"),
                )
            parsed.append((case_name, setup_norm, candidates, more_params))

        more_indices = [
            idx for idx, item in enumerate(parsed) if item[3] is not None
        ]
        if more_indices:
            with ThreadPoolExecutor(max_workers=8) as executor:
                futures = [
                    executor.submit(
                        _fetch_more_algs,
                        session,
                        *parsed[idx][3],  # type: ignore[misc]
                    )
                    for idx in more_indices
                ]
                for idx, future in zip(more_indices, futures, strict=True):
                    parsed[idx][2].extend(future.result())

    cases: dict[str, dict[str, Any]] = {}
    for case_name, setup_norm, candidates, _ in parsed:
        candidates.sort(key=lambda item: -item[0])
        top_algs: list[str] = []
        seen: set[str] = set()
        for _, alg_raw in candidates:
            alg = normalize_alg(alg_raw)
            if alg and alg not in seen:
                seen.add(alg)
                top_algs.append(alg)
                if len(top_algs) == top_k:
                    break

        if len(top_algs) < top_k:
            msg = (
                f"{stage_name} case {case_name!r} has only "
                f"{len(top_algs)} unique algorithms (expected {top_k})"
            )
            raise RuntimeError(msg)

        cases[case_name] = {
            "setup": setup_norm,
            "algorithms": top_algs,
        }

    expected = EXPECTED_COUNTS[stage_name]
    if len(cases) != expected:
        msg = f"Expected {expected} cases for {stage_name}, got {len(cases)}"
        raise RuntimeError(msg)

    return cases


def _apply_moves(
    ops: TorchCubeOps, state: torch.Tensor, moves: list[str] | tuple[str, ...]
) -> torch.Tensor:
    current = state.clone()
    for move in moves:
        idx = torch.tensor([MOVE_TO_INDEX[move]], dtype=torch.long)
        current = ops.apply_moves(current, idx)
    return current


def verify_algorithms(data: dict[str, dict[str, dict[str, Any]]]) -> None:
    """Verifies every setup + algorithm solves the corresponding CFOP stage."""
    ops = TorchCubeOps(use_stm=True, device="cpu")
    solved = torch.tensor(
        [*SOLVED_FLAT, 0, 1, 2, 3, 4, 5], dtype=torch.long
    ).unsqueeze(0)

    for stage_name, cases in data.items():
        checker = StageGoalChecker(
            STAGES[STAGE_ENUMS[stage_name]], device="cpu"
        )
        checker.set_target_color(3)

        for case_name, entry in cases.items():
            setup_moves = entry["setup"].split()
            setup_state = _apply_moves(ops, solved, setup_moves)

            for alg_idx, alg_str in enumerate(entry["algorithms"]):
                alg_moves = alg_str.split()
                verified = False
                for pre_auf in AUF_OPTIONS:
                    pre_state = _apply_moves(ops, setup_state, pre_auf)
                    after_alg = _apply_moves(ops, pre_state, alg_moves)
                    for post_auf in AUF_OPTIONS:
                        final_state = _apply_moves(ops, after_alg, post_auf)
                        aligned = checker.align_to_d(final_state)
                        if bool(checker.is_goal(aligned)[0].item()):
                            verified = True
                            break
                    if verified:
                        break
                if not verified:
                    msg = (
                        f"Verification failed for {stage_name} "
                        f"{case_name!r} alg #{alg_idx + 1}: {alg_str!r}"
                    )
                    raise RuntimeError(msg)


def parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Download top community-voted OLL and PLL algorithms "
            "from SpeedCubeDB."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/algorithms/oll_pll.json"),
        help="Output JSON file path (default: data/algorithms/oll_pll.json).",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=5,
        help="Number of top algorithms to keep per case (default: 5).",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip cube-simulator verification of scraped algorithms.",
    )
    return parser.parse_args()


def main() -> None:
    """Scrapes OLL and PLL algorithms, verifies them, and writes JSON."""
    args = parse_args()
    if args.top <= 0:
        msg = f"--top must be positive, got {args.top}"
        raise ValueError(msg)

    data: dict[str, dict[str, dict[str, Any]]] = {}
    for stage_name, url in URLS.items():
        data[stage_name] = scrape_stage(stage_name, url, args.top)

    if not args.no_verify:
        verify_algorithms(data)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    oll_count = len(data["OLL"])
    pll_count = len(data["PLL"])
    oll_algs = sum(len(v["algorithms"]) for v in data["OLL"].values())
    pll_algs = sum(len(v["algorithms"]) for v in data["PLL"].values())
    status = "skipped" if args.no_verify else f"verified {oll_algs + pll_algs}"
    print(
        f"Saved {oll_count} OLL cases ({oll_algs} algorithms) and "
        f"{pll_count} PLL cases ({pll_algs} algorithms) [{status}] "
        f"-> {args.output}"
    )


if __name__ == "__main__":
    main()
