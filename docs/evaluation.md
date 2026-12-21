# Evaluation: local LLM vs NLLB, Whisper, ECAPA

Stage 4 compares the translation backends on the same sentences and measures the speech
backends on FLEURS. All numbers come from `python -m mcp_asr_mt.evaluation` (commands at the
end) on one laptop: RTX 4060 Laptop (8 GB), 32 CPU threads.

## Translation

**Data.** FLEURS validation sentences that exist in English, Polish and Belarusian: FLEURS
keeps the FLORES sentence id in every language, so the three transcripts of one id are
translations of each other. 143 sentences, 6 directions, 858 translations per system, one
sentence per request.

**Systems.**

| System | Model | Where | Memory |
|---|---|---|---|
| `llm-gemma4-e4b` | Gemma 4 E4B instruct, Q4_0 GGUF, llama-server, prompt from `backends/llm.py` | GPU | 3.5 GB VRAM |
| `nllb-cpu` | NLLB-200-distilled-600M, CTranslate2 int8, beam 4, 4 threads | CPU | 0.7 GB RAM |
| `nllb-cuda` | the same model, int8_float16 | GPU | 1.0 GB VRAM + 0.7 GB RAM |

**Metric.** chrF (sacrebleu, corpus level): character n-gram overlap with the reference,
robust for inflected languages like Polish and Belarusian. Latency is per sentence, as the tool call sees
it, without MCP overhead (~ms).

| Direction | chrF LLM | chrF NLLB | p50 LLM | p50 NLLB CPU | p50 NLLB GPU |
|---|---|---|---|---|---|
| en → pl | **51.6** | 49.9 | 0.80 s | 1.11 s | 0.16 s |
| pl → en | **59.7** | 57.8 | 0.53 s | 0.81 s | 0.12 s |
| be → en | **52.4** | 51.4 | 0.47 s | 0.81 s | 0.13 s |
| be → pl | **44.2** | 42.4 | 0.68 s | 1.02 s | 0.16 s |
| en → be | 34.5 | **42.7** | 0.77 s | 1.26 s | 0.19 s |
| pl → be | 33.4 | **38.9** | 0.75 s | 1.21 s | 0.18 s |

The NLLB chrF column is `nllb-cpu`; `nllb-cuda` scores within 0.3 chrF of it (same weights,
different arithmetic).

**What it shows.**

- **Into English and Polish, the LLM is slightly ahead,** by 1–2 chrF: a small margin on 143
  sentences. Its translations are freer; NLLB is more literal.
- **Into Belarusian, NLLB wins clearly:** +8 chrF from English, +5.5 from Polish. Gemma E4B
  writes Belarusian with Russian and Ukrainian forms ("Ускоро", "афектыраваным", "команд";
  22 of 286 outputs contain и / щ / ъ, which Belarusian does not use, against 5 for NLLB) and
  invents words. Twice it looped until `max_tokens`; the backend returned a tool error, which
  is the behavior stage 2 designed for.
- **Speed:** NLLB on the GPU is 3.5–5× faster than the LLM per sentence with under a third
  of the VRAM; NLLB on 4 CPU threads is 1.4–1.7× slower than the LLM on the GPU, with no GPU
  at all.
- **License:** NLLB weights are CC-BY-NC; Gemma's terms allow commercial use.

**Takeaway for the server:** the best setup is per target language: NLLB into Belarusian, the
LLM (with its glossary support) into English and Polish. With 3.5 + 1.0 GB they fit on one 8 GB
GPU together.

## Speech

**Data.** FLEURS, one recording per sentence id, the first 50 per language: English and
Polish from validation, Belarusian from test.

**Setup.** whisper.cpp large-v3-turbo q5_0 on CPU (16 threads; see below), given the true
language so WER measures ASR alone; ECAPA language ID over the candidates en / pl / be, scored
separately on the same clips. WER and CER after lowercasing and removing punctuation.

| Language | WER | CER | Real-time factor (CPU) | Language ID accuracy |
|---|---|---|---|---|
| en | 5.0% | 2.3% | 0.62 | 50/50 |
| pl | 6.9% | 2.5% | 0.61 | 50/50 |
| be | **51.6%** | 12.8% | 0.40 | 50/50 |

- English and Polish are solid. Belarusian is the weak link of the whole pipeline: every
  second word is wrong (CER 13%: words come out in Russian-like spelling, merged or split),
  which then garbles the translation (stage 3's live run showed this).
- ECAPA, restricted to the three candidates, identified all 150 clips, Belarusian included.
- The fine-tuned [whisper-small-belarusian-v2](https://huggingface.co/sheptai/whisper-small-belarusian-v2)
  is routed for Belarusian in the config; its row is added once the ggml file is uploaded
  (command below). Note it was fine-tuned on FLEURS, so it is evaluated in-domain here.

**Why CPU.** The PyPI pywhispercpp wheel has no CUDA, and rebuilding it with CUDA failed on this
machine: CUDA 12.9's math headers conflict with glibc 2.43 (`cospi` / `sinpi` exception
specifications). Fixing that means patching the CUDA installation or moving to a CUDA release
that supports glibc 2.43; the CPU real-time factors above are an upper bound.

## Reproduce

```bash
uv sync --all-extras
uv run python -m mcp_asr_mt.evaluation mt --system nllb --name nllb-cpu
uv run python -m mcp_asr_mt.evaluation mt --system llm --name llm-gemma4-e4b   # llama-server on 8081
uv run python -m mcp_asr_mt.evaluation asr --limit 50 --name whisper-turbo
uv run python -m mcp_asr_mt.evaluation asr --languages be --limit 50 \
  --whisper-model models/whisper/ggml-small-be-q5_0.bin --name whisper-small-be
uv run python -m mcp_asr_mt.evaluation report                                 # markdown tables
```

`-c` points at another config (model paths, `device: cuda`); `--download` fetches FLEURS files
missing from the Hugging Face cache. Results go to `results/` (not tracked): one JSONL line per
segment with source, reference, hypothesis and latency, so any number above can be traced to
the sentences behind it.
