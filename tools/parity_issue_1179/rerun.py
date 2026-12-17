"""Rerun the parity measurement of issue 1179 from one command.

Each variant of EEGPrep runs the seven steps of the parity pipeline on the
P300 recordings, and every saved step is compared with the saved MATLAB
output. See README.md in this folder for the machine, the versions and the
numbers this script gave on December 16, 2026.
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
DEVELOP_COMMIT = "c7bb5b1a62b4f2ee32eec62b76c5b207f822f04d"
FFTW_COMMIT = "5c5ec4d9e41b671180f6831d147d365c6ed9a552"
FLOAT32_PATCH = HERE / "float32_rounding.patch"
FLOAT32_FULL_PATCH = HERE / "float32_rounding_full.patch"
# variant: (commit of src/eegprep, patch applied to it)
VARIANTS = {
    "develop": (DEVELOP_COMMIT, None),
    "fftw": (FFTW_COMMIT, None),
    "single": (DEVELOP_COMMIT, FLOAT32_PATCH),
    "both": (FFTW_COMMIT, FLOAT32_PATCH),
    "single_full": (DEVELOP_COMMIT, FLOAT32_FULL_PATCH),
}
LABELS = {
    "develop": "develop",
    "fftw": "FFTW",
    "single": "float32 rounding, cleaning step and eeg_checkset",
    "both": "FFTW and float32 rounding",
    "single_full": "float32 rounding after every function",
}
# sccn/eegprep_parity_test at 0cc701ffc2b6337c56a07ab02a22a3a927d3a90f
PIPELINE_SHA256 = "5dd753f2ba9e971c"
RECORDINGS = [f"sub-{i:03d}" for i in range(1, 14)]
CORE_GROUPS = 4
ICA_BOUND = 1e-12


def prepare(variant: str, work: Path, harness: Path, reference: Path) -> Path:
    """Build the folder one variant runs in and return it."""
    commit, patch = VARIANTS[variant]
    folder = work / variant
    if (folder / "src").exists():
        shutil.rmtree(folder / "src")
    for name in ("labels", "log", "python_eegprep"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(
        ["git", "-C", str(REPOSITORY), "archive", commit, "src/eegprep"], check=True, capture_output=True
    )
    subprocess.run(["tar", "-x", "-C", str(folder)], input=archive.stdout, check=True)
    if patch:
        subprocess.run(["patch", "-s", "-p1", "-d", str(folder), "-i", str(patch)], check=True)
    pipeline = harness / "run_pipeline_eegprep.py"
    digest = hashlib.sha256(pipeline.read_bytes()).hexdigest()
    if not digest.startswith(PIPELINE_SHA256):
        raise SystemExit(f"{pipeline} is not the pipeline of the parity harness at 0cc701ffc (sha256 {digest[:16]})")
    for source in (pipeline, HERE / "observe.py", HERE / "measure.py"):
        shutil.copy(source, folder / source.name)
    for name, target in (("BIDS_export_p300", harness), ("matlab_eeglabcompat", reference)):
        link = folder / name
        if link.is_symlink():
            link.unlink()
        link.symlink_to((target / name).resolve())
    for scores in (reference / "labels").glob("matlab-*.npy"):
        shutil.copy(scores, folder / "labels" / scores.name)
    return folder


def versions(work: Path, pyfftw_path: str | None, blas_threads: int | None) -> dict:
    """What ran, on which machine, with which libraries."""
    probe = (
        "import json, numpy, scipy, picard, onnxruntime\n"
        "try:\n    import pyfftw\n    fftw = [pyfftw.__version__, pyfftw.fftw_version]\n"
        "except ImportError:\n    fftw = None\n"
        "from threadpoolctl import threadpool_info\n"
        "print(json.dumps(dict(numpy=numpy.__version__, scipy=scipy.__version__, picard=picard.__version__,"
        " onnxruntime=onnxruntime.__version__, pyfftw=fftw,"
        " blas=[[d['internal_api'], d['version'], d['num_threads']] for d in threadpool_info()])))"
    )
    env = {**os.environ, "PYTHONPATH": pyfftw_path or ""}
    libraries = json.loads(
        subprocess.run([sys.executable, "-c", probe], env=env, check=True, capture_output=True).stdout
    )
    head = subprocess.run(
        ["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    record = {
        "date": time.strftime("%FT%T%z"),
        "machine": platform.node(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "libraries": libraries,
        "repository_head": head,
        "variant_commits": {name: commit for name, (commit, _) in VARIANTS.items()},
        "blas_threads": blas_threads or "from the core set (4 cores for each recording)",
        "command": " ".join(sys.argv),
    }
    (work / "versions.json").write_text(json.dumps(record, indent=2))
    return record


def run_group(spec: tuple[str, int], work: Path, recordings: list[str], pyfftw_path: str | None, threads: int | None):
    """Run the recordings of one core group for one variant, then measure each."""
    variant, group = spec
    folder = work / variant
    cores = sorted(os.sched_getaffinity(0))
    share = cores[group * len(cores) // CORE_GROUPS : (group + 1) * len(cores) // CORE_GROUPS][1::2]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(folder / "src"), pyfftw_path]))}
    if threads:
        env.update({name: str(threads) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    single = {**env, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    for index in range(group, len(RECORDINGS), CORE_GROUPS):
        recording = RECORDINGS[index]
        if recording not in recordings:
            continue
        command = ["taskset", "-c", ",".join(map(str, share)), sys.executable, "-u", "observe.py", "python", recording]
        with (folder / "log" / f"{recording}.log").open("w") as log:
            run = subprocess.run(command, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT)
        with (folder / "log" / f"{recording}-measure.json").open("w") as out:
            measured = subprocess.run(
                [sys.executable, "measure.py", ".", recording],
                cwd=folder,
                env=single,
                stdout=out,
                stderr=subprocess.PIPE,
            )
        with (work / "runs.log").open("a") as log:
            line = f"{time.strftime('%FT%T')} {variant} {recording} pipeline exit {run.returncode}, measure exit {measured.returncode}"
            log.write(f"{line} {measured.stderr.decode()[-300:]}\n")
        print(line, flush=True)


def load(work: Path, variant: str, recording: str) -> dict:
    (result,) = json.loads((work / variant / "log" / f"{recording}-measure.json").read_text())
    return result


def cleaning(result: dict) -> str:
    step = {entry["step"]: entry for entry in result["steps"]}.get(3)
    if step is None:
        return "no file"
    if "shape_or_order_mismatch" in step:
        matlab, python = step["shape_or_order_mismatch"]
        return f"sizes differ ({matlab[1]:,} in MATLAB, {python[1]:,} in EEGPrep)"
    return f"{step['max_ulp']:,} ({step['samples_over_one']:,}), {step['max_abs_uv']:.1e}"


def tables(work: Path, variants: list[str], recordings: list[str]) -> str:
    """The three parity numbers of every recording, one row for each variant."""
    lines = [
        "| Recording | Variant | ICA unmixing error | ICA mixing error | ICLabel changed / total "
        "| Cleaning step: largest float32 distance (samples over one step), largest difference in microvolts "
        "| Steps with a sample over one float32 step |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for recording in recordings:
        for variant in variants:
            result = load(work, variant, recording)
            ica = [f"{result[key]:.3e}" if key in result else "n/a" for key in ("unmix_rel", "mix_rel")]
            classes = f"{result['iclabel_changed']}/{result['components']}" if "iclabel_changed" in result else "n/a"
            outside = [str(entry["step"]) for entry in result["steps"] if entry.get("samples_over_one", 1) > 0]
            lines.append(
                f"| {recording} | {LABELS[variant]} | {ica[0]} | {ica[1]} | {classes} | {cleaning(result)} "
                f"| {', '.join(outside) or 'none'} |"
            )
    lines += [
        "",
        "| Variant | Recordings with both ICA errors within 1e-12 | Recordings within one float32 step at cleaning |",
        "|---|---:|---:|",
    ]
    for variant in variants:
        results = [load(work, variant, recording) for recording in recordings]
        ica = sum(r.get("unmix_rel", 1) <= ICA_BOUND and r.get("mix_rel", 1) <= ICA_BOUND for r in results)
        step3 = sum({e["step"]: e for e in r["steps"]}.get(3, {}).get("samples_over_one", 1) == 0 for r in results)
        lines.append(f"| {LABELS[variant]} | {ica} of {len(results)} | {step3} of {len(results)} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, required=True, help="folder the runs are written to")
    parser.add_argument("--harness", type=Path, required=True, help="checkout of sccn/eegprep_parity_test at 0cc701ffc")
    parser.add_argument("--reference", type=Path, required=True, help="folder with matlab_eeglabcompat and labels")
    parser.add_argument("--recordings", default=",".join(RECORDINGS), help="for instance sub-002")
    parser.add_argument("--variants", default=",".join(VARIANTS), help="develop,fftw,single,both,single_full")
    parser.add_argument("--pyfftw-path", help="folder that holds pyfftw when the interpreter does not have it")
    parser.add_argument("--blas-threads", type=int, help="1 repeats the December 10 run, the default uses 4 cores")
    args = parser.parse_args()
    recordings, variants = args.recordings.split(","), args.variants.split(",")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    for variant in variants:
        prepare(variant, work, args.harness.resolve(), args.reference.resolve())
    print(json.dumps(versions(work, args.pyfftw_path, args.blas_threads), indent=2), flush=True)
    specs = [(variant, group) for variant in variants for group in range(CORE_GROUPS)]
    with ThreadPoolExecutor(len(specs)) as pool:
        list(pool.map(lambda spec: run_group(spec, work, recordings, args.pyfftw_path, args.blas_threads), specs))
    report = tables(work, variants, recordings)
    (work / "tables.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
