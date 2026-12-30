import argparse
import subprocess
import sys
import time


def run(module, quick=False):
    """Runs one of the project's scripts and stops everything if it fails."""
    command = [sys.executable, "-m", module] + (["--quick"] if quick else [])
    print(f"\n===== {' '.join(command[1:])}", flush=True)
    start = time.time()
    subprocess.run(command, check=True)
    print(f"===== {module} finished in {time.time() - start:.0f} s", flush=True)


def main():
    """Runs all the steps of the project in order, leaving out the XAI figures in the quick
    version."""
    parser = argparse.ArgumentParser(
        description="Regenerate every result and figure of the project with one command.")
    parser.add_argument("--quick", action="store_true",
                        help="small and fast run, writes the *_quick files (only to check the code)")
    args = parser.parse_args()

    run("src.datasets.data_checks")
    run("src.experiments.run_experiments", args.quick)
    run("src.experiments.run_architectures", args.quick)
    run("src.experiments.report", args.quick)
    if not args.quick:
        run("src.experiments.run_xai")

    print("\nall done: see results/ and results/figures/")


if __name__ == "__main__":
    main()
