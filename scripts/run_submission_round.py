"""Download the current challenge round and generate a validated submission CSV."""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUBMIT_DIR = ROOT / "submit"
ROUND_RE = re.compile(r"当前批次：第\s*(\d+)\s*批")
DOWNLOAD_RE = re.compile(r'href="([^"]*/download)"')


@dataclass
class RoundInspection:
    round_id: int
    num_users: int
    num_available_users: int
    num_missing_users: int
    missing_users: list[str]
    short_users: list[str]
    frame_min: int
    frame_max: int
    frame_mean: float


def log(message: str) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def parse_args() -> argparse.Namespace:
    env_values = load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(
        description="Download current CCAC round, run inference, validate CSV, and record stats."
    )
    parser.add_argument(
        "--team-url",
        default=os.environ.get("CCAC_TEAM_URL") or env_values.get("CCAC_TEAM_URL"),
        help="Team page URL. Can also be provided via CCAC_TEAM_URL or .env.",
    )
    parser.add_argument("--submit-dir", default=str(DEFAULT_SUBMIT_DIR), help="Submit workspace directory")
    parser.add_argument("--round", type=int, default=None, help="Expected round id, e.g. 6")
    parser.add_argument(
        "--device",
        default="auto",
        help="CUDA_VISIBLE_DEVICES value, or 'auto' to choose the lowest-memory GPU.",
    )
    parser.add_argument("--force-download", action="store_true", help="Overwrite an existing round zip/dir")
    parser.add_argument("--skip-download", action="store_true", help="Use an already existing round directory")
    parser.add_argument("--no-record", action="store_true", help="Do not append submit/submission_strategy.md")
    return parser.parse_args()


def load_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    with path.open(encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                values[key] = value
    return values


def fetch_text(url: str, timeout: int = 20) -> str:
    request = Request(url, headers={"User-Agent": "CCAC2026-MUD3-submission-helper/1.0"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.read().decode("utf-8")
    except (HTTPError, URLError, TimeoutError) as exc:
        raise RuntimeError(f"Failed to fetch page: {url}") from exc


def parse_current_round(page_html: str) -> int:
    match = ROUND_RE.search(page_html)
    if not match:
        raise RuntimeError("Could not parse current round from team page")
    return int(match.group(1))


def parse_download_url(team_url: str, page_html: str) -> str:
    match = DOWNLOAD_RE.search(page_html)
    if not match:
        raise RuntimeError("Could not find download link on team page")
    return urljoin(team_url, match.group(1))


def download_file(url: str, output_path: Path, force: bool) -> None:
    if output_path.exists() and not force:
        log(f"下载文件已存在，跳过下载: {output_path}")
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    request = Request(url, headers={"User-Agent": "CCAC2026-MUD3-submission-helper/1.0"})
    try:
        with urlopen(request, timeout=60) as response, tmp_path.open("wb") as f:
            total = int(response.headers.get("Content-Length") or 0)
            seen = 0
            while True:
                chunk = response.read(1024 * 128)
                if not chunk:
                    break
                f.write(chunk)
                seen += len(chunk)
                if total:
                    pct = seen * 100 / total
                    print(f"\r    {seen / 1024 / 1024:.1f}MB / {total / 1024 / 1024:.1f}MB ({pct:.1f}%)", end="", flush=True)
            if total:
                print()
        tmp_path.replace(output_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def extract_zip(zip_path: Path, submit_dir: Path, round_dir: Path, force: bool) -> None:
    if round_dir.exists() and not force:
        log(f"解压目录已存在，跳过解压: {round_dir}")
        return
    if round_dir.exists() and force:
        raise RuntimeError(f"Refusing to overwrite existing directory automatically: {round_dir}")
    if not zipfile.is_zipfile(zip_path):
        raise RuntimeError(f"Downloaded file is not a zip archive: {zip_path}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(submit_dir)
    if not round_dir.exists():
        raise RuntimeError(f"Expected extracted directory not found: {round_dir}")


def inspect_round(round_dir: Path, round_id: int) -> RoundInspection:
    log("正在检查数据结构和 manifest")
    manifest = round_dir / "manifest"
    counts_path = manifest / "user_counts.csv"
    missing_path = manifest / "missing_this_round.csv"
    available_path = manifest / "available_files.csv"
    for path in [counts_path, missing_path, available_path]:
        if not path.exists():
            raise FileNotFoundError(f"Missing manifest file: {path}")

    counts = pd.read_csv(counts_path)
    missing = pd.read_csv(missing_path)
    available = pd.read_csv(available_path)
    user_ids = counts["public_user_id"].astype(str).tolist()
    missing_users = missing["public_user_id"].astype(str).tolist()
    missing_set = set(missing_users)

    available_users = int(available["public_user_id"].nunique())
    if available_users != len(user_ids) - len(missing_users):
        raise RuntimeError(
            f"available user count mismatch: {available_users} vs {len(user_ids) - len(missing_users)}"
        )
    modality_counts = available["modality"].value_counts().to_dict()
    if modality_counts.get("audios", 0) != available_users or modality_counts.get("visuals", 0) != available_users:
        raise RuntimeError(f"available_files modality count mismatch: {modality_counts}")

    bad = []
    frame_counts = []
    short_users = []
    for user_id in user_ids:
        if user_id in missing_set:
            continue
        audio_path = round_dir / "audios" / user_id / f"audio_round_{round_id:02d}.npy"
        visual_path = round_dir / "visuals" / user_id / f"visual_round_{round_id:02d}.npy"
        if not audio_path.exists() or not visual_path.exists():
            bad.append((user_id, "missing_file", audio_path.exists(), visual_path.exists()))
            continue
        audio = np.load(audio_path)
        visual = np.load(visual_path)
        if (
            audio.ndim != 2
            or visual.ndim != 2
            or audio.shape[0] != visual.shape[0]
            or audio.shape[1] != 25
            or visual.shape[1] != 136
        ):
            bad.append((user_id, audio.shape, visual.shape))
            continue
        frames = int(audio.shape[0])
        frame_counts.append(frames)
        if frames <= 5:
            short_users.append(user_id)
    if bad:
        raise RuntimeError(f"Bad feature files: {bad[:10]}")
    if not frame_counts:
        raise RuntimeError("No non-missing feature files found")

    return RoundInspection(
        round_id=round_id,
        num_users=len(user_ids),
        num_available_users=available_users,
        num_missing_users=len(missing_users),
        missing_users=missing_users,
        short_users=short_users,
        frame_min=min(frame_counts),
        frame_max=max(frame_counts),
        frame_mean=float(sum(frame_counts) / len(frame_counts)),
    )


def choose_gpu(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    log("正在选择空闲 GPU")
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
    except Exception as exc:
        raise RuntimeError("Failed to query nvidia-smi; pass --device explicitly") from exc
    candidates = []
    for line in out.strip().splitlines():
        idx_str, mem_str = [part.strip() for part in line.split(",", 1)]
        candidates.append((int(mem_str), idx_str))
    if not candidates:
        raise RuntimeError("No GPU found by nvidia-smi")
    mem_used, gpu_id = min(candidates, key=lambda item: (item[0], int(item[1])))
    log(f"选择 GPU {gpu_id}，当前显存占用 {mem_used} MiB")
    return gpu_id


def run_command(command: list[str], env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print(proc.stdout, end="")
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}: {' '.join(command)}")
    return proc.stdout


def parse_validation_summary(output: str) -> dict[str, int]:
    match = re.search(r"\{[^{}]*'num_users'[^{}]*\}", output)
    if not match:
        raise RuntimeError("Could not parse validation summary")
    return ast.literal_eval(match.group(0))


def validate_csv(round_dir: Path, output_csv: Path) -> dict[str, int]:
    log("正在校验 CSV")
    command = [
        sys.executable,
        "scripts/make_submission.py",
        "--round-dir",
        str(round_dir),
        "--output",
        str(output_csv),
        "--validate-only",
    ]
    out = run_command(command)
    return parse_validation_summary(out)


def append_record(
    submit_dir: Path,
    inspection: RoundInspection,
    output_csv: Path,
    summary: dict[str, int],
    gpu_id: str,
) -> None:
    record_path = submit_dir / "submission_strategy.md"
    rounds_used = ", ".join(f"round_{i:02d}" for i in range(1, inspection.round_id + 1))
    positives = "\n".join(
        f"  - `pred_{i}={summary[f'pred_{i}_ones']}`" for i in range(1, 6)
    )
    block = f"""

## {time.strftime('%Y-%m-%d')} Round {inspection.round_id:02d}

### Round {inspection.round_id:02d} Output

- File: `submit/result_round_{inspection.round_id:02d}.csv`
- Rounds used: `{rounds_used}`
- Users: `{summary['num_users']}`
- Missing this round: `{summary['num_missing']}`
- Positive counts among non-missing users:
{positives}
- Missing users:
  - `{','.join(inspection.missing_users)}`
- Short-segment fallback users:
  - `{','.join(inspection.short_users) if inspection.short_users else '(none)'}`

### Command

```bash
CUDA_VISIBLE_DEVICES={gpu_id} .venv/bin/python scripts/make_submission.py \\
  --round-dir submit/round_{inspection.round_id:02d} \\
  --output submit/result_round_{inspection.round_id:02d}.csv
```
"""
    with record_path.open("a", encoding="utf-8") as f:
        f.write(block)


def main() -> None:
    args = parse_args()
    submit_dir = Path(args.submit_dir).resolve()
    if not args.team_url and not args.skip_download:
        raise SystemExit("请通过 --team-url 或 CCAC_TEAM_URL 提供队伍页面链接")

    if args.skip_download:
        if args.round is None:
            raise SystemExit("--skip-download 需要同时指定 --round")
        round_id = args.round
        download_url = None
    else:
        log("正在读取队伍页面")
        page_html = fetch_text(args.team_url)
        round_id = parse_current_round(page_html)
        if args.round is not None and args.round != round_id:
            raise RuntimeError(f"页面当前批次是 {round_id}，但 --round 指定了 {args.round}")
        download_url = parse_download_url(args.team_url, page_html)
        log(f"当前批次：第 {round_id} 批")

    zip_path = submit_dir / f"round_{round_id:02d}.zip"
    round_dir = submit_dir / f"round_{round_id:02d}"
    output_csv = submit_dir / f"result_round_{round_id:02d}.csv"

    if not args.skip_download and round_dir.exists() and not args.force_download:
        log(f"本地已存在第 {round_id} 批数据，跳过下载和解压: {round_dir}")
    elif not args.skip_download:
        log("正在下载数据")
        download_file(download_url, zip_path, force=args.force_download)
        log("正在解压数据")
        extract_zip(zip_path, submit_dir, round_dir, force=args.force_download)
    else:
        log("跳过下载，使用本地数据")

    inspection = inspect_round(round_dir, round_id)
    log(
        "数据检查通过："
        f"用户 {inspection.num_users}，有数据 {inspection.num_available_users}，"
        f"缺失 {inspection.num_missing_users}，帧数 {inspection.frame_min}-{inspection.frame_max}，"
        f"均值 {inspection.frame_mean:.2f}"
    )
    if inspection.short_users:
        log(f"短片段用户：{','.join(inspection.short_users)}")

    log("正在检查 GPU 状态")
    run_command(["nvidia-smi"])
    gpu_id = choose_gpu(args.device)

    log("正在推理并生成 CSV")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    command = [
        sys.executable,
        "scripts/make_submission.py",
        "--round-dir",
        str(round_dir),
        "--output",
        str(output_csv),
    ]
    run_command(command, env=env)
    summary = validate_csv(round_dir, output_csv)

    if not args.no_record:
        log("正在写入提交记录")
        append_record(submit_dir, inspection, output_csv, summary, gpu_id)

    log(f"完成：{output_csv}")


if __name__ == "__main__":
    main()
