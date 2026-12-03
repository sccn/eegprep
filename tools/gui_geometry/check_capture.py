"""Check both capture revisions and the loaded EEGPrep package before opening a window."""

import argparse
import subprocess
from pathlib import Path

import eegprep


def check_capture(eeglab: Path, eegprep_root: Path) -> str:
    """Return the revisions used by a clean capture or stop with the failed check."""
    revisions = []
    for name, repo in (("EEGLAB", eeglab), ("EEGPrep", eegprep_root)):
        git = ["git", "-C", str(repo)]
        subprocess.run(
            [*git, "fetch", "--quiet", "origin", "refs/heads/develop:refs/remotes/origin/develop"], check=True
        )
        if subprocess.check_output(
            [*git, "status", "--porcelain", "--untracked-files=all", "--ignore-submodules=none"]
        ):
            raise SystemExit(f"{name} checkout has uncommitted changes: {repo}")
        behind = int(subprocess.check_output([*git, "rev-list", "--count", "HEAD..origin/develop"]))
        if behind:
            raise SystemExit(f"{name} checkout is {behind} commits behind origin/develop: {repo}")
        head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        revisions.append(f"{name}: {head} ({repo.resolve()})")

    loaded = Path(eegprep.__file__).resolve()
    if not loaded.is_relative_to((eegprep_root / "src").resolve()):
        raise SystemExit(f"Loaded EEGPrep from {loaded}. Set PYTHONPATH to {eegprep_root / 'src'}.")
    return "\n".join(revisions) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eeglab", type=Path)
    parser.add_argument("eegprep", type=Path)
    args = parser.parse_args()
    print(check_capture(args.eeglab, args.eegprep), end="")
