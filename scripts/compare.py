"""Sample the two ResNet18 HTTP APIs with identical image bytes (stdlib only)."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import statistics
import time
from pathlib import Path
from urllib.request import Request, urlopen


def summarize(samples_us):
    if not samples_us:
        raise ValueError("no latency samples")
    values = sorted(samples_us)
    def percentile(q):
        return values[math.ceil(len(values) * q) - 1] / 1000
    return {"mean_ms": statistics.mean(values) / 1000,
            "p50_ms": percentile(.50), "p95_ms": percentile(.95), "p99_ms": percentile(.99)}


def sample(url, image, timeout):
    request = Request(url, data=image, headers={"Content-Type": "application/octet-stream"})
    start = time.perf_counter_ns()
    with urlopen(request, timeout=timeout) as response:
        if response.status != 200:
            raise ValueError(f"{url}: HTTP {response.status}")
        body = response.read()
    elapsed = (time.perf_counter_ns() - start) / 1000
    data = json.loads(body)
    if not isinstance(data, dict):
        raise ValueError(f"{url}: invalid response")
    indices = data.get("top5_indices")
    values = data.get("top5_values")
    probs = data.get("top5_probabilities")
    if (not isinstance(probs, list) or len(probs) != 5
            or not all(type(v) in (float, int) and 0 <= v <= 1 for v in probs)
            or probs != sorted(probs, reverse=True) or sum(probs) > 1.00001):
        raise ValueError(f"{url}: invalid Top-5 probabilities")
    latency = data.get("inference_time_us")
    if (not isinstance(indices, list) or len(indices) != 5
            or not all(type(i) is int and 0 <= i < 1000 for i in indices)
            or len(set(indices)) != 5 or not isinstance(values, list) or len(values) != 5
            or not all(type(v) in (float, int) and math.isfinite(v) for v in values)
            or values != sorted(values, reverse=True)):
        raise ValueError(f"{url}: invalid Top-5")
    if type(latency) is not int or latency <= 0:
        raise ValueError(f"{url}: invalid inference_time_us")
    row = {"inference_us": latency, "http_us": elapsed, "indices": indices, "values": values, "probabilities": probs}
    if "timings_us" in data:
        phases = data["timings_us"]
        if (not isinstance(phases, dict) or set(phases) != {"decode", "preprocess", "model", "postprocess"}
                or any(type(v) is not int or v < 0 for v in phases.values())
                or phases["model"] != latency or sum(phases.values()) > elapsed):
            raise ValueError(f"{url}: invalid stage timings")
        row["timings_us"] = phases
    return row


def compare(cpp, python, image, count=100, warmup=5, timeout=10, interval=0):
    if interval < 0 or not math.isfinite(interval):
        raise ValueError("invalid interval")
    started = datetime.now(timezone.utc).isoformat()
    if count < 1 or warmup < 0 or timeout <= 0 or not math.isfinite(timeout) or not image:
        raise ValueError("invalid sample count, timeout or empty image")
    endpoints = [("cpp", cpp), ("python", python)]
    rows = []
    for i in range(-warmup, count):
        # Alternate order to avoid consistently favoring the same backend.
        order = endpoints if i % 2 == 0 else endpoints[::-1]
        pair = {name: sample(url, image, timeout) for name, url in order}
        a, b = pair["cpp"], pair["python"]
        if a["indices"] != b["indices"]:
            raise ValueError(f"pair {i}: Top-5 mismatch {a['indices']} vs {b['indices']}")
        if not all(math.isclose(x, y, abs_tol=.001, rel_tol=.0001)
                   for x, y in zip(a["values"], b["values"])):
            raise ValueError(f"pair {i}: Top-5 scores differ beyond tolerance")
        delta = max(abs(x-y) for x, y in zip(a["probabilities"], b["probabilities"]))
        if delta > 1e-4:
            raise ValueError(f"pair {i}: Top-5 probabilities differ beyond tolerance")
        pair.update(first=order[0][0], max_probability_delta=delta)
        if i >= 0:
            rows.append(pair)
        if interval and i < count - 1:
            time.sleep(interval)
    stats = {name: {kind: summarize([r[name][kind+"_us"] for r in rows])
                    for kind in ("inference", "http")} for name, _ in endpoints}
    if all("timings_us" in r[name] for name, _ in endpoints for r in rows):
        for name, _ in endpoints:
            stats[name]["phases"] = {
                phase: summarize([r[name]["timings_us"][phase] for r in rows])
                for phase in ("decode", "preprocess", "model", "postprocess")
            }
    return {"schema": 2, "started_utc": started, "image_bytes": len(image),
            "interval_s": interval, "timeout_s": timeout, "concurrency": 1,
            "max_probability_delta": max(row["max_probability_delta"] for row in rows),
            "image_sha256": hashlib.sha256(image).hexdigest(), "warmup": warmup,
            "count": count, "percentile": "nearest-rank", "stats": stats, "samples": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--cpp", default="http://localhost:8080/api/inference")
    parser.add_argument("--python", default="http://localhost:8081/api/inference")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=10)
    parser.add_argument("--interval", type=float, default=0, help="Seconds between pairs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("output already exists")
        report = compare(args.cpp, args.python, args.image.read_bytes(),
                         args.count, args.warmup, args.timeout, args.interval)
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(report, out, indent=2, allow_nan=False)
        for name, metrics in report["stats"].items():
            for kind in ("inference", "http"):
                item = metrics[kind]
                print(f"{name} {kind}: P50 {item['p50_ms']:.2f} ms, "
                      f"P95 {item['p95_ms']:.2f} ms, P99 {item['p99_ms']:.2f} ms, mean {item['mean_ms']:.2f} ms")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"comparison failed: {exc}\n")
