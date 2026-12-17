"""
PCEI Module 1 - Objective 1.5
Identify Requirements for Building AI-Driven Solutions

Covers:
  1.5.A  Requirements for an AI solution: problem definition, objectives,
         data availability (and stakeholders)
  1.5.B  Success metrics for evaluating AI systems
  1.5.C  Problems suitable vs unsuitable for AI

Run:  python 1_5_ai_requirements.py
Uses only the Python standard library.
"""

from dataclasses import dataclass, field

# ===========================================================================
# PART 1 - A requirements checklist (1.5.A, 1.5.C)
# ===========================================================================


@dataclass
class AIProposal:
    name: str
    problem_definition: str          # what exactly are we trying to solve?
    objective: str                   # what does success look like for the business?
    success_metric: str              # how will we MEASURE it?
    target_value: float              # e.g. 0.90 accuracy
    labeled_examples: int            # how much data do we have?
    data_is_representative: bool     # does the data reflect real use?
    rules_can_be_written: bool       # could ordinary code solve it exactly?
    stakeholders: list = field(default_factory=list)


MIN_EXAMPLES = 500  # a rough rule of thumb for a small supervised project


def assess(p: AIProposal):
    """Return (verdict, list of issues)."""
    issues = []
    if not p.problem_definition.strip():
        issues.append("Problem is not defined")
    if not p.objective.strip():
        issues.append("No business objective")
    if not p.success_metric.strip():
        issues.append("No measurable success metric")
    if p.labeled_examples < MIN_EXAMPLES:
        issues.append(f"Only {p.labeled_examples} labeled examples (< {MIN_EXAMPLES})")
    if not p.data_is_representative:
        issues.append("Data does not represent real-world use")
    if not p.stakeholders:
        issues.append("No stakeholders identified (who owns / uses / is affected?)")
    if p.rules_can_be_written:
        return "NOT SUITABLE FOR AI - use traditional programming", issues
    return ("READY" if not issues else "NOT READY"), issues


def demo_requirements():
    print("=" * 66)
    print("PART 1: Is this AI project ready to start?")
    print("=" * 66)
    proposals = [
        AIProposal(
            name="Support-ticket router",
            problem_definition="Route incoming support emails to the right team",
            objective="Cut average response time by 30%",
            success_metric="accuracy of team assignment",
            target_value=0.90,
            labeled_examples=12000,
            data_is_representative=True,
            rules_can_be_written=False,
            stakeholders=["support manager", "agents", "customers"],
        ),
        AIProposal(
            name="'Use AI somewhere' initiative",
            problem_definition="",
            objective="Be innovative",
            success_metric="",
            target_value=0,
            labeled_examples=0,
            data_is_representative=False,
            rules_can_be_written=False,
        ),
        AIProposal(
            name="Payroll tax calculator",
            problem_definition="Calculate tax due on each payslip",
            objective="Pay staff correctly",
            success_metric="exact match with tax tables",
            target_value=1.0,
            labeled_examples=50000,
            data_is_representative=True,
            rules_can_be_written=True,
            stakeholders=["finance", "employees"],
        ),
    ]
    for p in proposals:
        verdict, issues = assess(p)
        print(f"\n{p.name}: {verdict}")
        for issue in issues:
            print(f"   - {issue}")
    print()


# ===========================================================================
# PART 2 - Success metrics (1.5.B)
# A metric only means something compared with a TARGET and a BASELINE.
# ===========================================================================


def demo_success_metrics():
    print("=" * 66)
    print("PART 2: Measuring success - metric vs target vs baseline")
    print("=" * 66)
    # Pilot results for the ticket router: (true team, predicted team)
    results = [
        ("billing", "billing"), ("tech", "tech"), ("tech", "tech"),
        ("billing", "tech"), ("tech", "tech"), ("sales", "sales"),
        ("tech", "tech"), ("billing", "billing"), ("tech", "billing"),
        ("tech", "tech"), ("sales", "sales"), ("tech", "tech"),
        ("billing", "billing"), ("tech", "tech"), ("tech", "tech"),
        ("sales", "tech"), ("tech", "tech"), ("billing", "billing"),
        ("tech", "tech"), ("tech", "tech"),
    ]
    correct = sum(t == p for t, p in results)
    model_accuracy = correct / len(results)

    # BASELINE: the dumbest sensible approach - always pick the most common team
    true_teams = [t for t, _ in results]
    most_common = max(set(true_teams), key=true_teams.count)
    baseline_accuracy = true_teams.count(most_common) / len(true_teams)

    target = 0.90
    print(f"Model accuracy    : {model_accuracy:.0%} ({correct}/{len(results)})")
    print(f"Baseline accuracy : {baseline_accuracy:.0%} (always guess '{most_common}')")
    print(f"Target            : {target:.0%}")
    print(f"Beats baseline?   : {model_accuracy > baseline_accuracy}")
    print(f"Meets target?     : {model_accuracy >= target}")

    # Business metric, not just a model metric
    avg_minutes_before, avg_minutes_after = 95, 70
    reduction = (avg_minutes_before - avg_minutes_after) / avg_minutes_before
    print(f"\nBusiness metric: response time {avg_minutes_before} -> "
          f"{avg_minutes_after} min ({reduction:.0%} faster; objective was 30%)")
    print("\nTake-away: report BOTH technical metrics (accuracy) and business")
    print("metrics (time saved), each compared with a baseline and a target.\n")


if __name__ == "__main__":
    demo_requirements()
    demo_success_metrics()
