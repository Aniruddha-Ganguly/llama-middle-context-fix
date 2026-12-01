# Windowed RoPE Interpolation (WRI) for Middle-Context Fix

## 📖 Overview

This project implements **Windowed Rotary Position Embedding Interpolation (WRI)** to address middle-context collapse in large language models when extrapolating beyond training context length.

**Research Paper:** "Middle-Context Collapse in Extrapolated RoPE: Diagnostics and a Windowed Interpolation Fix"

## 🎯 Problem Statement

Standard RoPE (Rotary Position Embedding) exhibits **15-25% F1 score degradation** for tokens in middle contexts when sequence lengths exceed training distribution by 2×+. This project quantifies and fixes this phenomenon.

## 🔬 Method

WRI introduces three key innovations:

1. **Window-based position reset**: Reset absolute position indexing every K tokens
2. **Adaptive frequency allocation**: Low-frequency bands for global context, high-frequencies for local positions  
3. **Cross-window attention heads**: Subset of heads attend across window boundaries

### Core Formula

```
θ_m^WRI = θ_m · w(i), where w(i) = fmod(i+K/2, K) - K/2
```

## 📁 Project Structure

```
llama-middle-context-fix/
├── src/
│   ├── rope_extensions.py      # WRI implementation
│   ├── baselines.py            # RoFormer, LongRoPE references
│   └── utils.py                # Position masking helpers
├── experiments/
│   ├── config.yaml             # Experiment configurations
│   ├── run_diagnostics.py      # Phase 1: N-IH probes
│   ├── train_wri.py            # Fine-tuning pipeline
│   └── evaluate.py             # Unified evaluation suite
├── tests/
│   ├── test_wri_math.py        # Rotation matrix correctness
│   └── test_nih_probes.py      # Probe sanity checks
├── notebooks/
│   └── analysis.ipynb          # Results visualization
├── docs/
│   └── paper_draft.md          # Paper write-up
└── data/                       # Cached metrics & logs
```

## 🚀 Quick Start

### Installation

```bash
pip install torch transformers accelerate numpy matplotlib seaborn scikit-learn
```

### Phase 1: Run Diagnostics

```bash
cd experiments
python run_diagnostics.py --model LLaMA-7B --context-lengths 8192,16384,32768
```

This produces:
- `data/nih_f1_scores.json` — F1 per position bin
- `notebooks/analysis.ipynb` — Visualization of middle-context collapse

### Phase 2: Baseline Reproduction

```bash
python evaluate.py --baseline longrope --model LLaMA-7B --verify-arxiv-scores
```

Should reproduce Ding et al. (2024) scores within ±2%.

### Phase 3: WRI Ablation Study

```bash
python train_wri.py --sweep-k "512,1024,2048,4096" --cross-window-percent 0.2
```

## 📊 Expected Results

| Metric | Baseline | WRI Goal | Improvement |
|--------|----------|----------|-------------|
| N-IH F1 (middle context) | RoPE baseline | **+15-17%** | ✅ Target |
| Perplexity @32K tokens | Match baseline | ≤ +0.03 | Negligible |
| Middle-end variance | — | **Reduce >40%** | ✅ Target |
| Inference overhead | Baseline | < 5% | Acceptable |

## 📋 Tasks & Progress

See GitHub Issues for task breakdown (T-01 to T-10):

- [x] T-01: Create GitHub repo
- [ ] T-02: Environment setup (`src/env_check.py`) ← **PR Ready**
- [ ] T-03: Diagnostic Suite (Phase 1)
- [ ] T-04: RoFormer baseline (Phase 2)
- [ ] T-05: LongRoPE baseline (Phase 2)
- [ ] T-06: WRI core implementation (Phase 3)
- [ ] T-07: Cross-window attention (Phase 3)
- [ ] T-08: Ablation study (Phase 3)
- [ ] T-09: Evaluation suite (Phase 4)
- [ ] T-10: Paper draft & analysis notebook

## 📚 References

1. **Su et al. (2021)**. RoFormer: Enhanced Transformer with Rotary Position Embedding. arXiv:2104.09864
2. **Ding et al. (2024)**. LongRoPE: Extending Context Window Beyond 2M Tokens. arXiv:2402.13753  
3. **Huang et al. (2025)**. NeXt RoPE: Towards High-Resolution Rotary Position Embedding. arXiv:2408.23698

## 🛠️ Developer Agent Integration

This project is managed by the Hermes Agent team:
- **Literature Researcher**: Found research gaps & baselines
- **Experimenter**: Will run code, generate metrics/plots
- **Writer**: Will draft paper sections
- **Reviewer**: Quality checks & claim verification
- **Project Manager**: Coordinates tasks via GitHub Projects

## 📄 License

MIT

## 👥 Author

Research project managed by Hermes Agent framework  
Repository: `@Aniruddha-Ganguly/llama-middle-context-fix`

---

*Last updated: December 1, 2026*  
*Abstract v1.0 | Project Status: Planning Phase Complete*
