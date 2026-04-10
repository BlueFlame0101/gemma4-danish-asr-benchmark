# Gemma 4 E4B Danish ASR Benchmark on CoRal-v3

Personal evaluation of Gemma 4 E4B's Danish speech recognition capability, benchmarked on CoRal-v3 (read-aloud and conversation test splits). The goal is reproducible measurement, not model tuning.

## Results Summary

### Read-Aloud Split

| Metric | Value |
|--------|-------|
| Micro WER | 52.9% |
| Macro WER | 53.6% |
| 95% CI | 47.9% - 59.5% |
| Substitutions | 411 |
| Deletions | 131 |
| Insertions | 37 |
| Reference words | 1094 |
| Clips evaluated | 100 |

### Conversation Split

| Metric | Value |
|--------|-------|
| Micro WER | 63.2% |
| Macro WER | 75.8% |
| 95% CI | 61.9% - 94.8% |
| Substitutions | 365 |
| Deletions | 228 |
| Insertions | 55 |
| Reference words | 1025 |
| Clips evaluated | 100 |

### Dialect Breakdown: Read-Aloud

| Dialect | Mean WER | n |
|---------|----------|---|
| sjællandsk | 24.5% | 2 |
| vendsysselsk (m. hanherred og læsø) | 24.5% | 6 |
| himmerlandsk | 33.2% | 5 |
| fynsk | 36.4% | 1 |
| nordfalstersk | 37.7% | 4 |
| lollandsk | 41.8% | 5 |
| østjysk | 44.1% | 14 |
| sønderjysk | 45.5% | 4 |
| nordsjællandsk | 49.7% | 10 |
| amagermål | 52.6% | 12 |
| bornholmsk | 52.7% | 8 |
| vestjysk | 65.2% | 6 |
| nørrejysk | 72.7% | 12 |
| langelandsk | 74.7% | 5 |
| syd for rigsgrænsen: mellemslesvisk, angelmål, fjoldemål | 90.0% | 1 |
| morsingmål | 103.5% | 3 |
| østligt sønderjysk (m. als) | 108.0% | 2 |

### Dialect Breakdown: Conversation

| Dialect | Mean WER | n |
|---------|----------|---|
| lollandsk | 19.9% | 3 |
| langelandsk | 48.3% | 7 |
| morsingmål | 54.8% | 2 |
| sønderjysk | 54.9% | 16 |
| himmerlandsk | 60.3% | 4 |
| syd for rigsgrænsen: mellemslesvisk, angelmål, fjoldemål | 60.4% | 6 |
| nordsjællandsk | 64.9% | 2 |
| østligt sønderjysk (m. als) | 66.2% | 2 |
| bornholmsk | 67.1% | 28 |
| nordfalstersk | 71.0% | 16 |
| vendsysselsk (m. hanherred og læsø) | 90.5% | 1 |
| vestjysk | 95.6% | 6 |
| nørrejysk | 235.8% | 7 |

## Comparison with Published Baselines

The table below compares Gemma 4 E4B results against published WER figures from CoRal-v2 benchmarks (with n-gram LM post-processing). See caveats section for important notes on comparability.

### Read-Aloud

| Model | WER |
|-------|-----|
| Røst-whisper-large-v1 | 10.4% |
| Hviske-v2 | 11.8% |
| Røst-wav2vec2-2B-v2 | 16.0% |
| Røst-wav2vec2-1B-v2 | 16.4% |
| Whisper-large-v3 | 28.3% |
| **Gemma 4 E4B** | **52.9%** |

### Conversation

| Model | WER |
|-------|-----|
| Røst-wav2vec2-2B-v2 | 34.3% |
| Røst-wav2vec2-1B-v2 | 36.7% |
| Whisper-large-v3 | 57.4% |
| **Gemma 4 E4B** | **63.2%** |
| Hviske-v2 | 72.6% |
| Røst-whisper-large-v1 | 121% |

## Caveats

- **LM post-processing**: Published baseline figures use n-gram language model rescoring. Gemma 4 E4B runs without any LM post-processing. This comparison is indicative, not head-to-head.

- **Dataset version**: Baseline figures are measured on CoRal-v2; this benchmark uses CoRal-v3. Dataset version differences may affect comparability.

- **Conversation filtering**: The conversation split is filtered to `overlap=False` segments only. 3,060 overlapping segments were excluded from the sampling pool (out of 8,438 total).

- **Duration limit**: Clips longer than 30 seconds are excluded.

- **Sample size**: 100 clips per split, selected via reservoir sampling with seed=42.

- **Inference hardware**: Inference was run on CPU via Ollama. This affects only speed, not accuracy.

## Methodology

1. **Data loading**: CoRal-v3 dataset loaded via HuggingFace `datasets` library in streaming mode
2. **Sampling**: Reservoir sampling (n=100, seed=42) to select clips without loading the entire dataset
3. **Audio preprocessing**: Resampled to 16kHz mono, converted to PCM WAV, base64 encoded
4. **Inference**: Ollama API (`/api/chat`) with audio in the `images` field (Gemma 4 E4B's multimodal input)
5. **WER computation**: jiwer library with normalization (lowercase + punctuation removal)
6. **Metrics**: Micro WER (total errors / total reference words), macro WER (mean of per-clip WER), 95% bootstrap CI

System prompt used for transcription:
```
You are a Danish speech transcription system.
Transcribe the spoken Danish exactly as it is said.
Output only the transcription on a single line,
no explanations, no labels, no formatting.
```

## Reproduction

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.ai/) installed and running
- Gemma 4 E4B model pulled: `ollama pull gemma4:e4b`

### Setup

```bash
git clone <this-repo>
cd coral-benchmark

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Running the benchmark

```bash
# Full benchmark (100 clips per split, ~3-4 hours on CPU)
python benchmark.py

# Quick sanity check (5 clips only)
python benchmark.py --preflight

# Run only one split
python benchmark.py --split read_aloud
python benchmark.py --split conversation

# Re-analyze from saved results (no inference)
python benchmark.py --analyze-only
```

Results are saved incrementally to `results/` as JSON files.

### Command-line options

```
--preflight       Run on 5 clips only (sanity check)
--analyze-only    Re-analyze from saved JSON results
--split           Which split to run: both, read_aloud, conversation
--seed            Random seed for sampling (default: 42)
```

## License

Code in this repository is released under the MIT License.

The CoRal-v3 dataset is licensed under [OpenRAIL-D](https://huggingface.co/datasets/CoRal-project/coral-v3) and is not distributed in this repository.
