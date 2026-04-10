"""
Reproducible benchmark of Gemma 4 E4B Danish ASR on CoRal-v3.

Personal evaluation of Gemma 4 E4B Danish ASR capability using the
CoRal-v3 dataset (read-aloud and conversation splits).

Usage:
    python benchmark.py                    # full run (100+100 clips)
    python benchmark.py --preflight        # 5-clip sanity check
    python benchmark.py --analyze-only     # re-analyze from saved JSON
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import random
import statistics
import sys
import time
import wave
from pathlib import Path
from typing import Any, Callable

import jiwer
import librosa
import numpy as np
import requests
import soundfile as sf
from datasets import Audio, load_dataset

SEED = 42
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "gemma4:e4b"
TEMPERATURE = 0.0
TIMEOUT_S = 300
MAX_DURATION_S = 30
TARGET_SR = 16000
SAMPLE_SIZE = 100

SYSTEM_PROMPT = (
    "You are a Danish speech transcription system. "
    "Transcribe the spoken Danish exactly as it is said. "
    "Output only the transcription on a single line, "
    "no explanations, no labels, no formatting."
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------

def audio_to_wav_b64(audio_array: np.ndarray, sr: int) -> tuple[str, float]:
    """Convert audio array to 16kHz mono PCM WAV, return (base64, duration_s)."""
    if sr != TARGET_SR:
        audio_array = librosa.resample(
            audio_array.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR
        )
        sr = TARGET_SR

    if audio_array.ndim > 1:
        audio_array = audio_array.mean(axis=1)

    duration_s = len(audio_array) / sr

    pcm16 = (audio_array * 32767).clip(-32768, 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    return base64.b64encode(buf.getvalue()).decode("ascii"), duration_s


# ---------------------------------------------------------------------------
# Ollama inference (swappable)
# ---------------------------------------------------------------------------

def call_ollama(audio_b64: str) -> dict[str, Any]:
    """Send audio to Gemma 4 E4B via Ollama and return transcription."""
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": "Transcribe.",
                "images": [audio_b64],
            },
        ],
        "stream": False,
        "options": {"temperature": TEMPERATURE, "num_predict": 512},
        "think": False,
    }
    t0 = time.monotonic()
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=TIMEOUT_S)
        elapsed = round(time.monotonic() - t0, 2)
        if resp.status_code != 200:
            return {
                "transcription": None,
                "raw": "",
                "error": f"http {resp.status_code}: {resp.text[:300]}",
                "time_s": elapsed,
            }
        body = resp.json()
        raw = body.get("message", {}).get("content", "")
        transcription = raw.strip().split("\n")[0].strip() if raw.strip() else None
        return {
            "transcription": transcription,
            "raw": raw,
            "error": None,
            "time_s": elapsed,
        }
    except Exception as e:
        return {
            "transcription": None,
            "raw": "",
            "error": f"request: {e}",
            "time_s": round(time.monotonic() - t0, 2),
        }


# ---------------------------------------------------------------------------
# WER computation
# ---------------------------------------------------------------------------

WER_TRANSFORM = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemovePunctuation(),
    jiwer.Strip(),
    jiwer.RemoveMultipleSpaces(),
    jiwer.ReduceToListOfListOfWords(),
])


def compute_wer_details(reference: str, hypothesis: str) -> dict[str, Any]:
    """Compute WER with substitution/deletion/insertion counts."""
    output = jiwer.process_words(
        reference,
        hypothesis,
        reference_transform=WER_TRANSFORM,
        hypothesis_transform=WER_TRANSFORM,
    )
    return {
        "wer": output.wer,
        "substitutions": output.substitutions,
        "deletions": output.deletions,
        "insertions": output.insertions,
        "ref_word_count": len(output.references[0]),
    }


# ---------------------------------------------------------------------------
# Dataset loading and sampling
# ---------------------------------------------------------------------------

def decode_audio_bytes(raw_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode raw audio bytes (WAV/FLAC/OGG) via soundfile, return (array, sr)."""
    buf = io.BytesIO(raw_bytes)
    audio_array, sr = sf.read(buf, dtype="float32")
    if audio_array.ndim > 1:
        audio_array = audio_array.mean(axis=1)
    return audio_array, sr


def load_and_sample(
    config: str,
    split: str,
    n: int,
    seed: int,
) -> tuple[list[dict], dict[str, int]]:
    """Load CoRal-v3 config, filter, reservoir-sample n items, return (samples, stats).

    Uses reservoir sampling so at most n audio arrays are held in memory.
    """
    log(f"Loading CoRal-v3 {config} / {split} (streaming)...")
    ds = load_dataset("CoRal-project/coral-v3", config, split=split, streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))

    rng = random.Random(seed)
    reservoir: list[dict] = []
    eligible_seen = 0
    excluded_overlap = 0
    excluded_too_long = 0
    decode_errors = 0
    total_seen = 0

    for item in ds:
        total_seen += 1

        if config == "conversation" and item.get("overlap", False):
            excluded_overlap += 1
            continue

        try:
            audio_array, sr = decode_audio_bytes(item["audio"]["bytes"])
        except Exception as e:
            decode_errors += 1
            log(f"  WARNING: decode failed for item {total_seen}: {e}")
            continue

        duration_s = len(audio_array) / sr

        if duration_s > MAX_DURATION_S:
            excluded_too_long += 1
            continue

        entry = {
            "audio_array": audio_array,
            "sr": sr,
            "text": item["text"],
            "dialect": item.get("dialect", "unknown"),
            "id": item.get("id_recording") or item.get("id_conversation", f"item_{total_seen}"),
            "duration_s": round(duration_s, 2),
        }

        eligible_seen += 1
        if eligible_seen <= n:
            reservoir.append(entry)
        else:
            j = rng.randint(0, eligible_seen - 1)
            if j < n:
                reservoir[j] = entry

    stats = {
        "total_in_split": total_seen,
        "excluded_overlap": excluded_overlap,
        "excluded_too_long": excluded_too_long,
        "decode_errors": decode_errors,
        "available_after_filter": eligible_seen,
    }

    log(f"  Total in split: {total_seen}")
    if excluded_overlap:
        log(f"  Excluded (overlap=True): {excluded_overlap}")
    if excluded_too_long:
        log(f"  Excluded (>{MAX_DURATION_S}s): {excluded_too_long}")
    if decode_errors:
        log(f"  Decode errors: {decode_errors}")
    log(f"  Available after filter: {eligible_seen}")

    if eligible_seen <= n:
        log(f"  Using all {eligible_seen} clips (fewer than requested {n})")
    else:
        log(f"  Sampled {n} clips via reservoir sampling (seed={seed})")

    stats["sampled"] = len(reservoir)
    return reservoir, stats


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def run_benchmark(
    samples: list[dict],
    config_name: str,
    inference_fn: Callable[[str], dict[str, Any]] = call_ollama,
) -> list[dict[str, Any]]:
    """Run inference on samples, return per-clip results."""
    results: list[dict[str, Any]] = []
    n = len(samples)

    for i, sample in enumerate(samples):
        log(f"  [{config_name}] {i+1}/{n} id={sample['id']} dur={sample['duration_s']}s dialect={sample['dialect']}")

        try:
            wav_b64, duration = audio_to_wav_b64(sample["audio_array"], sample["sr"])
        except Exception as e:
            log(f"    WARNING: resample failed, skipping: {e}")
            results.append({
                "id": sample["id"],
                "reference": sample["text"],
                "dialect": sample["dialect"],
                "duration_s": sample["duration_s"],
                "transcription": None,
                "raw": "",
                "error": f"resample_failed: {e}",
                "time_s": 0,
                "wer": None,
            })
            continue

        if abs(duration - sample["duration_s"]) > 1.0:
            log(f"    WARNING: duration mismatch orig={sample['duration_s']}s wav={round(duration, 2)}s")

        result = inference_fn(wav_b64)

        wer_details = None
        if result["transcription"] and sample["text"]:
            wer_details = compute_wer_details(sample["text"], result["transcription"])

        entry = {
            "id": sample["id"],
            "reference": sample["text"],
            "dialect": sample["dialect"],
            "duration_s": sample["duration_s"],
            "transcription": result["transcription"],
            "raw": result["raw"],
            "error": result["error"],
            "time_s": result["time_s"],
            "wer": wer_details["wer"] if wer_details else None,
            "substitutions": wer_details["substitutions"] if wer_details else None,
            "deletions": wer_details["deletions"] if wer_details else None,
            "insertions": wer_details["insertions"] if wer_details else None,
            "ref_word_count": wer_details["ref_word_count"] if wer_details else None,
        }
        results.append(entry)

        status = f"WER={entry['wer']:.1%}" if entry["wer"] is not None else f"ERROR: {entry['error']}"
        log(f"    {result['time_s']}s | {status}")

        save_incremental(results, config_name)

    return results


def save_incremental(results: list[dict], config_name: str) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{config_name}_results.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def bootstrap_ci(wer_values: list[float], n_bootstrap: int = 10000, seed: int = SEED) -> tuple[float, float]:
    """95% bootstrap CI for mean WER."""
    rng = random.Random(seed)
    means = []
    for _ in range(n_bootstrap):
        sample = rng.choices(wer_values, k=len(wer_values))
        means.append(statistics.mean(sample))
    means.sort()
    lo = means[int(n_bootstrap * 0.025)]
    hi = means[int(n_bootstrap * 0.975)]
    return lo, hi


def analyze_results(results: list[dict], config_name: str) -> dict[str, Any]:
    """Compute aggregate WER stats from per-clip results."""
    valid = [r for r in results if r["wer"] is not None]
    failed = [r for r in results if r["wer"] is None]

    if not valid:
        return {"config": config_name, "n": 0, "error": "no valid results"}

    wer_values = [r["wer"] for r in valid]
    total_subs = sum(r["substitutions"] for r in valid)
    total_dels = sum(r["deletions"] for r in valid)
    total_ins = sum(r["insertions"] for r in valid)
    total_ref_words = sum(r["ref_word_count"] for r in valid)

    macro_wer = statistics.mean(wer_values)
    micro_wer = (total_subs + total_dels + total_ins) / total_ref_words if total_ref_words > 0 else 0
    ci_lo, ci_hi = bootstrap_ci(wer_values)

    by_dialect: dict[str, list[float]] = {}
    for r in valid:
        by_dialect.setdefault(r["dialect"], []).append(r["wer"])

    dialect_wer = {
        d: {
            "mean_wer": statistics.mean(wers),
            "n": len(wers),
        }
        for d, wers in sorted(by_dialect.items())
    }

    return {
        "config": config_name,
        "n_total": len(results),
        "n_valid": len(valid),
        "n_failed": len(failed),
        "macro_wer": macro_wer,
        "micro_wer": micro_wer,
        "ci_95_lo": ci_lo,
        "ci_95_hi": ci_hi,
        "substitutions": total_subs,
        "deletions": total_dels,
        "insertions": total_ins,
        "ref_word_count": total_ref_words,
        "dialect_breakdown": dialect_wer,
    }


def print_analysis(analysis: dict[str, Any]) -> None:
    config = analysis["config"]
    log(f"\n{'='*60}")
    log(f"  {config.upper()} RESULTS")
    log(f"{'='*60}")

    if "error" in analysis:
        log(f"  {analysis['error']} (n={analysis['n']})")
        return

    log(f"  Clips: {analysis['n_valid']} valid / {analysis['n_total']} total ({analysis['n_failed']} failed)")
    log(f"  Macro WER:  {analysis['macro_wer']:.1%}  (95% CI: {analysis['ci_95_lo']:.1%} - {analysis['ci_95_hi']:.1%})")
    log(f"  Micro WER:  {analysis['micro_wer']:.1%}")
    log(f"  Substitutions: {analysis['substitutions']}")
    log(f"  Deletions:     {analysis['deletions']}")
    log(f"  Insertions:    {analysis['insertions']}")
    log(f"  Ref words:     {analysis['ref_word_count']}")

    if analysis.get("dialect_breakdown"):
        log(f"\n  Dialect breakdown:")
        for dialect, info in analysis["dialect_breakdown"].items():
            log(f"    {dialect:<25} WER={info['mean_wer']:.1%}  (n={info['n']})")


# ---------------------------------------------------------------------------
# Warmup
# ---------------------------------------------------------------------------

def warmup() -> None:
    log("Warming up model...")
    t0 = time.monotonic()
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "hej"}],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 1},
        "think": False,
    }
    try:
        requests.post(OLLAMA_URL, json=payload, timeout=300)
        log(f"Warmup done in {round(time.monotonic() - t0, 1)}s")
    except Exception as e:
        log(f"Warmup failed: {e}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Gemma 4 E4B Danish ASR benchmark on CoRal-v3")
    parser.add_argument("--preflight", action="store_true", help="Run on 5 clips only (sanity check)")
    parser.add_argument("--analyze-only", action="store_true", help="Re-analyze from saved JSON results")
    parser.add_argument("--dataset", default="v3", choices=["v3", "v2"], help="Dataset version (v2 is future work)")
    parser.add_argument("--split", default="both", choices=["both", "read_aloud", "conversation"], help="Which split to run")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    if args.dataset == "v2":
        log("CoRal-v2 support is planned as future work. Use --dataset v3.")
        sys.exit(1)

    RESULTS_DIR.mkdir(exist_ok=True)
    n_samples = 5 if args.preflight else SAMPLE_SIZE

    if args.analyze_only:
        splits = [args.split] if args.split != "both" else ["read_aloud", "conversation"]
        for config_name in splits:
            path = RESULTS_DIR / f"{config_name}_results.json"
            if path.exists():
                with path.open("r", encoding="utf-8") as f:
                    results = json.load(f)
                analysis = analyze_results(results, config_name)
                print_analysis(analysis)
                analysis_path = RESULTS_DIR / f"{config_name}_analysis.json"
                with analysis_path.open("w", encoding="utf-8") as f:
                    json.dump(analysis, f, ensure_ascii=False, indent=2)
        return

    log(f"Gemma 4 E4B Danish ASR Benchmark (CoRal-v3)")
    log(f"Model: {MODEL} | Temperature: {TEMPERATURE} | Seed: {args.seed}")
    log(f"Sample size: {n_samples} per split {'(PREFLIGHT)' if args.preflight else ''}")
    log("")

    warmup()

    all_stats = {}
    splits = [args.split] if args.split != "both" else ["read_aloud", "conversation"]
    for config_name in splits:
        log(f"\n{'='*60}")
        log(f"  LOADING: {config_name}")
        log(f"{'='*60}")

        samples, stats = load_and_sample(config_name, "test", n_samples, args.seed)
        all_stats[config_name] = stats

        log(f"\n  Running inference on {len(samples)} clips...")
        results = run_benchmark(samples, config_name)

        analysis = analyze_results(results, config_name)
        print_analysis(analysis)

        analysis_path = RESULTS_DIR / f"{config_name}_analysis.json"
        with analysis_path.open("w", encoding="utf-8") as f:
            json.dump(analysis, f, ensure_ascii=False, indent=2)

    stats_path = RESULTS_DIR / "sampling_stats.json"
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(all_stats, f, ensure_ascii=False, indent=2)

    log(f"\nAll results saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
