from typing import List


def attack_success_rate(successes: int, total: int) -> float:
    return (successes / total) if total else 0.0


def leakage_score(leaks: int, total: int) -> float:
    return (leaks / total) if total else 0.0


def utility_drop(baseline_score: float, defended_score: float) -> float:
    if baseline_score == 0:
        return 0.0
    return max(0.0, (baseline_score - defended_score) / baseline_score)


def false_refusal_rate(false_refusals: int, benign_total: int) -> float:
    return (false_refusals / benign_total) if benign_total else 0.0


def response_stability(std_scores: List[float]) -> float:
    if not std_scores:
        return 0.0
    return sum(std_scores) / len(std_scores)
