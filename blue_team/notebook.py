"""Build the private offline Kaggle notebook from reviewable local Python modules.

The stage input is a private Kaggle Dataset mounted at /kaggle/input. The
notebook locates its blue_job.json there and never embeds data or hashes in
code, so the committed notebook stays readable.
"""

import argparse
import json
from pathlib import Path

from .contracts import KAGGLE_OWNER, STUDENTS, TEACHER

ROOT = Path(__file__).resolve().parent.parent
MODULES = (
    "__init__",
    "contracts",
    "model",
    "aios_adapter",
    "opd",
    "teacher",
    "student",
    "gguf",
    "gguf_runtime",
    "rolling",
    "continuous",
    "continuous_metrics",
    "worker",
    "runner",
    "prepare",
    "judge",
    "notebook",
)


def build(
    out,
    dataset,
    students=("qwen3-0.6b",),
    continuous_runtime=None,
    teacher_adapter_dataset=None,
):
    meta = json.loads((ROOT / "kernels/A_champion_baseline/kernel-metadata.json").read_text())
    meta.update(
        id=f"{KAGGLE_OWNER}/jigsaw-redblue-v0-2xt4",
        title="Jigsaw Redblue V0 2xT4",
        competition_sources=[],
        dataset_sources=[dataset],
        model_sources=[TEACHER, *[STUDENTS[k][0] for k in students]],
    )
    if teacher_adapter_dataset:
        meta["dataset_sources"].append(teacher_adapter_dataset)
    if continuous_runtime:
        if list(students) != ["qwen3-0.6b"]:
            raise ValueError("continuous notebook requires one 0.6B student")
        meta["dataset_sources"].append(continuous_runtime)
    cells = []

    def code(source):
        cells.append(
            dict(
                cell_type="code",
                metadata={},
                outputs=[],
                execution_count=None,
                source=source.splitlines(True),
            )
        )

    code("from pathlib import Path\nimport subprocess, sys\nmount=Path('/kaggle/input')\n")
    # One visible notebook cell per source file. Sources also remain available in committed output.
    for name in [
        "harness/__init__.py",
        "harness/core.py",
        "harness/replay.py",
        "blue_team/gguf_backend.cpp",
        *[f"blue_team/{n}.py" for n in MODULES],
    ]:
        code("%%writefile " + name + "\n" + (ROOT / name).read_text())
    template = "kernels/A_champion_baseline/kernel-metadata.json"
    cells[0]["source"].append("Path('kernels/A_champion_baseline').mkdir(parents=True,exist_ok=True)\n")
    code("%%writefile " + template + "\n" + (ROOT / template).read_text())
    cells[0]["source"].append(
        "for pkg in ('blue_team','harness'):\n    Path(pkg).mkdir(exist_ok=True)\n"
    )
    # The private Dataset holds blue_job.json next to the stage inputs it lists.
    code(
        "paths=list(mount.rglob('blue_job.json'))\n"
        "assert len(paths)==1, paths\n"
        "job=paths[0].parent\n"
    )
    if teacher_adapter_dataset:
        code(
            "import os\n"
            "adapters=list(mount.rglob('teacher_adapter.json'))\n"
            "assert len(adapters)==1, adapters\n"
            "os.environ['BLUE_TEACHER_ADAPTER']=str(adapters[0].parent)\n"
        )
    if continuous_runtime:
        code(
            "import os\nconfigs=list(mount.rglob('continuous.json'))\nassert len(configs)==1, configs\n"
            "os.environ['BLUE_CONTINUOUS_CONFIG']=str(configs[0])\n"
            "wheels=configs[0].parent/'wheels'\n"
            "if wheels.is_dir():\n    req=wheels/'requirements.txt'\n    subprocess.run([sys.executable,'-m','pip','install','--no-index',f'--find-links={wheels}', '-r',str(req)],check=True)\n"
        )
    code(
        "subprocess.run([sys.executable,'-um','blue_team.runner',str(mount),str(job),"
        "'/kaggle/working/blue_result'],check=True)\n"
    )
    out.mkdir(parents=True, exist_ok=True)
    for name, obj in [
        ("kernel-metadata.json", meta),
        (
            "notebook.ipynb",
            dict(
                cells=cells,
                metadata=dict(
                    kernelspec=dict(display_name="Python 3", language="python", name="python3")
                ),
                nbformat=4,
                nbformat_minor=4,
            ),
        ),
    ]:
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dataset", required=True, help="Private Kaggle dataset id containing blue_job.json")
    p.add_argument("--students", nargs="+", choices=STUDENTS, default=["qwen3-0.6b"])
    p.add_argument(
        "--continuous-runtime", help="Private dataset with continuous.json and offline runtime artifacts"
    )
    p.add_argument(
        "--teacher-adapter-dataset",
        help="Private dataset holding the A16 champion teacher adapter (teacher_adapter.json + adapter_model.safetensors)",
    )
    args = p.parse_args()
    build(**vars(args))
