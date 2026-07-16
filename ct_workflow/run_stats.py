from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


LOG_TIME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d{3})")


@dataclass
class RunStats:
    source: Path
    source_type: str
    step_count: int
    action_count: int
    duration_seconds: float | None
    start_time: str | None = None
    end_time: str | None = None
    agent_artifact_count: int = 0
    agent_call_count: int | None = None
    total_model_api_seconds: float | None = None
    total_thinking_seconds: float | None = None


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "未知"
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}小时 {minutes}分钟 {secs}秒"
    if minutes:
        return f"{minutes}分钟 {secs}秒"
    return f"{secs}秒"


def find_latest_trajectory(root: Path) -> Path | None:
    candidates = [
        p
        for p in root.rglob("trajectory.json")
        if p.is_file() and "__pycache__" not in p.parts
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def find_latest_log(root: Path) -> Path | None:
    log_dir = root / "logs"
    if not log_dir.exists():
        return None
    candidates = [p for p in log_dir.glob("zeiss_powder.log*") if p.is_file()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _coerce_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _coerce_int(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def find_agent_artifacts(source: Path, root: Path) -> list[Path]:
    """Find agent call artifacts near an SDK run or direct legacy run."""
    candidate_dirs: list[Path] = []
    search_bases = [source.parent, *source.parents, root]
    for base in search_bases:
        candidate_dirs.append(base / "artifacts" / "agent")
        candidate_dirs.append(base / "agent_artifacts" / "agent")

    files: list[Path] = []
    seen: set[str] = set()
    for directory in candidate_dirs:
        if not directory.is_dir():
            continue
        for path in directory.glob("*.json"):
            key = str(path.resolve())
            if key in seen:
                continue
            seen.add(key)
            files.append(path)
    return files


def attach_agent_timing_stats(stats: RunStats, root: Path) -> RunStats:
    artifact_files = find_agent_artifacts(stats.source, root)
    stats.agent_artifact_count = len(artifact_files)
    if not artifact_files:
        return stats

    max_call_index: int | None = None
    max_total_api: float | None = None
    max_total_thinking: float | None = None
    sum_api_elapsed = 0.0
    sum_thinking_elapsed = 0.0
    timed_artifact_count = 0

    for path in artifact_files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        call_debug = data.get("call_debug") if isinstance(data, dict) else None
        if not isinstance(call_debug, dict):
            continue
        timing = call_debug.get("timing")
        if not isinstance(timing, dict):
            continue

        timed_artifact_count += 1
        call_index = _coerce_int(timing.get("call_index"))
        if call_index is not None:
            max_call_index = call_index if max_call_index is None else max(max_call_index, call_index)

        api_elapsed = _coerce_float(timing.get("api_elapsed_seconds"))
        if api_elapsed is not None:
            sum_api_elapsed += api_elapsed
        thinking_elapsed = _coerce_float(timing.get("thinking_time_seconds"))
        if thinking_elapsed is not None:
            sum_thinking_elapsed += thinking_elapsed

        total_api = _coerce_float(timing.get("total_model_api_seconds"))
        if total_api is not None:
            max_total_api = total_api if max_total_api is None else max(max_total_api, total_api)
        total_thinking = _coerce_float(timing.get("total_thinking_time_seconds"))
        if total_thinking is not None:
            max_total_thinking = (
                total_thinking
                if max_total_thinking is None
                else max(max_total_thinking, total_thinking)
            )

    if timed_artifact_count == 0:
        return stats

    stats.agent_call_count = max_call_index or timed_artifact_count
    stats.total_model_api_seconds = (
        max_total_api if max_total_api is not None else sum_api_elapsed
    )
    stats.total_thinking_seconds = (
        max_total_thinking if max_total_thinking is not None else sum_thinking_elapsed
    )
    return stats


def resolve_input_path(path: str | None, root: Path) -> tuple[Path | None, str | None]:
    if path:
        target = Path(path).expanduser()
        if not target.is_absolute():
            target = root / target
        if target.is_file():
            if target.name.lower().endswith(".json"):
                return target, "trajectory"
            return target, "log"
        if target.is_dir():
            direct = target / "trajectory.json"
            if direct.exists():
                return direct, "trajectory"
            found = find_latest_trajectory(target)
            if found is not None:
                return found, "trajectory"
            latest_log = find_latest_log(target)
            if latest_log is not None:
                return latest_log, "log"
        raise FileNotFoundError(f"找不到可统计的文件或目录: {target}")

    latest = find_latest_trajectory(root)
    if latest is not None:
        return latest, "trajectory"
    latest_log = find_latest_log(root)
    if latest_log is not None:
        return latest_log, "log"
    return None, None


def analyze_trajectory(path: Path) -> RunStats:
    data = json.loads(path.read_text(encoding="utf-8"))
    trajectory = data.get("trajectory", data if isinstance(data, list) else [])
    if not isinstance(trajectory, list):
        trajectory = []

    step_count = len(trajectory)
    action_count = 0
    elapsed_values: list[float] = []
    timestamps: list[float] = []

    for item in trajectory:
        if not isinstance(item, dict):
            continue
        actions = item.get("action", [])
        if isinstance(actions, list):
            action_count += len(actions)
        elif actions:
            action_count += 1

        elapsed = item.get("elapsed_time")
        if isinstance(elapsed, (int, float)):
            elapsed_values.append(float(elapsed))

        timestamp = item.get("timestamp")
        if isinstance(timestamp, (int, float)):
            timestamps.append(float(timestamp))

    start_time = None
    end_time = None
    duration_seconds: float | None = None

    if timestamps:
        start_ts = min(timestamps)
        end_ts = max(timestamps)
        duration_seconds = max(0.0, end_ts - start_ts)
        start_time = datetime.fromtimestamp(start_ts).strftime("%Y-%m-%d %H:%M:%S")
        end_time = datetime.fromtimestamp(end_ts).strftime("%Y-%m-%d %H:%M:%S")
    elif elapsed_values:
        duration_seconds = max(elapsed_values)
    elif step_count > 0:
        duration_seconds = None

    return RunStats(
        source=path,
        source_type="trajectory",
        step_count=step_count,
        action_count=action_count,
        duration_seconds=duration_seconds,
        start_time=start_time,
        end_time=end_time,
    )


def parse_log_time(line: str) -> datetime | None:
    match = LOG_TIME_RE.match(line)
    if not match:
        return None
    base, millis = match.groups()
    return datetime.strptime(f"{base}.{millis}", "%Y-%m-%d %H:%M:%S.%f")


def analyze_log(path: Path) -> RunStats:
    times: list[datetime] = []
    step_count = 0
    action_count = 0

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parsed = parse_log_time(line)
            if parsed is not None:
                times.append(parsed)
            if "执行操作:" in line:
                step_count += 1
                action_count += 1

    duration_seconds: float | None = None
    start_time = None
    end_time = None
    if times:
        start = min(times)
        end = max(times)
        duration_seconds = max(0.0, (end - start).total_seconds())
        start_time = start.strftime("%Y-%m-%d %H:%M:%S")
        end_time = end.strftime("%Y-%m-%d %H:%M:%S")

    return RunStats(
        source=path,
        source_type="log",
        step_count=step_count,
        action_count=action_count,
        duration_seconds=duration_seconds,
        start_time=start_time,
        end_time=end_time,
    )


def print_stats(stats: RunStats, as_json: bool = False) -> None:
    payload = {
        "source": str(stats.source),
        "source_type": stats.source_type,
        "step_count": stats.step_count,
        "action_count": stats.action_count,
        "duration_seconds": stats.duration_seconds,
        "duration": format_duration(stats.duration_seconds),
        "start_time": stats.start_time,
        "end_time": stats.end_time,
        "agent_artifact_count": stats.agent_artifact_count,
        "agent_call_count": stats.agent_call_count,
        "total_model_api_seconds": stats.total_model_api_seconds,
        "total_model_api_time": format_duration(stats.total_model_api_seconds),
        "total_thinking_seconds": stats.total_thinking_seconds,
        "total_thinking_time": format_duration(stats.total_thinking_seconds),
    }
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print("运行统计")
    print("=" * 40)
    print(f"数据来源: {payload['source']}")
    print(f"来源类型: {payload['source_type']}")
    print(f"运行耗时: {payload['duration']}")
    if stats.start_time or stats.end_time:
        print(f"开始时间: {stats.start_time or '未知'}")
        print(f"结束时间: {stats.end_time or '未知'}")
    print(f"操作步骤数: {stats.step_count}")
    print(f"动作记录数: {stats.action_count}")
    if stats.agent_artifact_count:
        print(f"模型调用数: {stats.agent_call_count or '未知'}")
        print(f"模型API总耗时: {payload['total_model_api_time']}")
        print(f"模型总思考时间: {payload['total_thinking_time']}")
        print("思考时间口径: thinking 开启时，模型请求发出到响应返回的累计墙钟时间")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="统计 ZEISS workflow 运行耗时和操作步骤数。"
    )
    parser.add_argument(
        "path",
        nargs="?",
        help="可选：trajectory.json、运行目录、save_zeiss_powder/runs 子目录或日志文件。",
    )
    parser.add_argument(
        "--root",
        default=".",
        help="自动搜索根目录，默认当前目录。",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 格式输出统计结果。",
    )
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    target, target_type = resolve_input_path(args.path, root)
    if target is None or target_type is None:
        print("未找到 trajectory.json 或 logs/zeiss_powder.log。")
        return 1

    if target_type == "trajectory":
        stats = analyze_trajectory(target)
    else:
        stats = analyze_log(target)
    stats = attach_agent_timing_stats(stats, root)
    print_stats(stats, as_json=args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
