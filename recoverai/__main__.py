"""Run pipeline steps from the repository root.

    python -m recoverai all            # every step, in order
    python -m recoverai train          # one step
    python -m recoverai --list
"""
import importlib
import sys

STEPS = {
    "dataset": "generate_dataset",
    "train": "train_recovery_model",
    "optimize": "intervention_optimizer",
    "policy": "policy_engine",
    "diagnose": "llm_diagnosis",
    "dashboard-data": "build_dashboard_data",
    "dashboard": "generate_dashboard_html",
    "experiment": "run_full_experiment",
    "failure-lab": "failure_lab",
    "failure-lab-html": "generate_failure_lab_html",
}


def run(step: str) -> None:
    print(f"== {step}")
    importlib.import_module(f"recoverai.{STEPS[step]}").main()


def main(argv: list[str]) -> int:
    # Reports print symbols such as ₹ and em dashes; Windows consoles default
    # to a legacy code page that cannot encode them.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if not argv or argv[0] in ("-h", "--help", "--list"):
        print(__doc__)
        print("steps:", ", ".join(["all", *STEPS]))
        return 0
    targets = list(STEPS) if argv[0] == "all" else argv
    unknown = [t for t in targets if t not in STEPS]
    if unknown:
        print(f"unknown step(s): {', '.join(unknown)}", file=sys.stderr)
        return 2
    for t in targets:
        run(t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
