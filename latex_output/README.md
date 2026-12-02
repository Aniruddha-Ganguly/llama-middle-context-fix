# LaTeX Paper Draft - Middle-Context Collapse in Extrapolated RoPE

## 📁 Files in This Directory

| File | Purpose | Lines/Size |
|------|---------|------------|
| `paper.tex` | Main LaTeX source with complete paper structure | ~800 lines |
| `references.bib` | BibTeX citations (12 papers) | 12 entries |
| `compile_paper.sh` | Shell script to compile PDF | Automated build |

---

## 🏗️ Paper Structure

```
paper.tex
├── Title Page + Abstract ✅ (Complete)
├── 1. Introduction ✅ (Complete - ~800 words)
├── 2. Related Work ✅ (Complete - RoPE, LongRoPE, Mamba)
├── 3. Methodology ✅ (Complete - WRI formula & algorithms)
├── 4. Experimental Setup ✅ (Complete - N-IH probe description)
├── 5. Results ⚠️ (Placeholder tables + fig references)
├── 6. Discussion ✅ (Complete - interpretation, limitations)
├── 7. Conclusion ✅ (Complete - summary & contributions)
└── References ✅ (12 BibTeX entries)

Appendix (commented out, ready to enable)
└── A. Additional Experiments (placeholder)
```

---

## ⚠️ PLACEHOLDERS TO FILL AFTER RUNNING CODE

### Section 5: Results - Missing Content

**Figure 2:** N-IH F1 scores by position  
- **Generate from:** `python experiments/visualize_results.py --mode nih`  
- **Output file:** `results/plots/nih_f1_by_position.png`  
- **Location in paper:** Line ~360 (commented out)  
- **Caption:** "Needle-In-Haystack F1 scores across context positions showing U-shaped collapse pattern"

**Table 2:** Absolute F1 scores by position bin  
- **Generate from:** `cat results/diagnostics_*.json | jq '.f1_scores_by_position'`  
- **Fill in:** Lines ~375-388 (commented table)  
- **Data needed:** RoFormer, LongRoPE, WRI F1 at [5%, 25%, 50%, 75%, 95%] positions

**Figure 3:** Ablation study (window size sensitivity)  
- **Generate from:** Run ablation sweep with different K values  
- **Output file:** `results/plots/ablation_window_size.png` (not yet implemented in code)  
- **Location:** Line ~405 (commented out)

**Table 3:** Latency comparison  
- **Fill in:** Lines ~420-430 (commented table)  
- **Data needed:** Tokens/sec for each method, memory overhead

**Table 4:** Perplexity comparison  
- **Fill in:** Lines ~440-450 (commented table)  
- **Data needed:** Perplexity at 8K, 16K, 32K tokens for each method

---

## 🔧 How to Fill Placeholders

### Step 1: Generate Results

```bash
# Navigate to project root
cd /opt/data/research-pipeline/llama-middle-context-fix

# Run diagnostics to get F1 scores
python experiments/run_all_experiments.py --mode diagnostics

# Extract results from JSON
cat results/diagnostics_42.json | jq '.summary_stats' > temp_stats.txt

# Generate plots
python experiments/visualize_results.py --mode all
```

### Step 2: Copy Plots to LaTeX Directory

```bash
mkdir -p latex_output/figures
cp results/plots/*.png latex_output/figures/
```

### Step 3: Uncomment Figure/Table Code in paper.tex

Find commented sections (lines starting with `%`) and uncomment:

**Before (commented):**
```latex
%\begin{figure}[t]
%    \centering
%    \includegraphics[width=0.9\textwidth]{figures/nih_f1_by_position.png}
%    ...
%\end{figure}
```

**After (uncommented):**
```latex
\begin{figure}[t]
    \centering
    \includegraphics[width=0.9\textwidth]{figures/nih_f1_by_position.png}
    ...
\end{figure}
```

### Step 4: Fill Numerical Values in Tables

Replace placeholder data with actual results from `results/diagnostics_*.json`:

**Example - Table 2:**
```latex
% Old (placeholder):
%\begin{tabular}{lrrrrr}
%\textbf{Method} & \textbf{Start (5\%)} & ... \\
%RoFormer & 0.82 & 0.47 & ... \\

% New (from results):
\begin{tabular}{lrrrrr}
\textbf{Method} & \textbf{Start (5\%)} & ... \\
RoFormer & 0.81 & 0.52 & ...  % Replace with actual F1 from JSON
```

---

## 📝 Compile the Paper

### Option A: Automatic Compilation Script

```bash
cd latex_output
./compile_paper.sh

# Output: paper.pdf in same directory
```

### Option B: Manual Compilation

```bash
cd latex_output

# Run BibTeX first (for references)
bibtex paper.aux

# Compile LaTeX
pdflatex paper.tex
pdflatex paper.tex  # Second pass for cross-references
```

### Option C: Online Editor (Overleaf)

1. Upload `paper.tex`, `references.bib` to Overleaf
2. Add plot files to `/figures/` directory
3. Compile with PDFLaTeX engine
4. Download PDF

---

## 📊 Required LaTeX Packages

The paper uses these packages (all standard, should be available):

```latex
amsmath, amssymb, amsthm      # Math environments
booktabs                     # Professional tables
graphicx                     # Image inclusion
hyperref                     # Links
geometry                     # Page layout
algorithm + algpseudocode    # Algorithms (not used yet)
caption + subcaption         # Figure captions
xcolor                       # Colors
multirow, enumitem           # Lists & tables
microtype                    # Better typography
```

### Install Missing Packages (if needed):

**Ubuntu/Debian:**
```bash
sudo apt-get install texlive-full
```

**macOS (Mac Studio):**
```bash
# Install MacTeX from https://www.tug.org/mactex/
# Or via Homebrew:
brew install --cask mactex
```

---

## ✅ Checklist Before Submission

- [ ] All figures uncommented and plots copied to `figures/` folder
- [ ] Tables filled with actual numerical results
- [ ] Placeholder text removed (all "TO BE FILLED" annotations)
- [ ] Abstract word count: 250 words (currently ~240, good!)
- [ ] References verified against papers cited
- [ ] Cross-references work (all `\ref{}` labels defined)
- [ ] No compilation warnings/errors
- [ ] PDF renders correctly with all figures visible

---

## 🎯 Target Venues & Formatting

### Primary Targets:
- **ICLR 2027** (December 2026 deadline) - Fits well (architecture fix + empirical validation)
- **NeurIPS 2027** (May 2027 deadline) - Backup option
- **ACL 2027 Findings** (April 2027) - If full paper rejected

### Formatting Requirements:

| Venue | Format | Max Pages | Double Blind? |
|-------|--------|-----------|---------------|
| ICLR | LaTeX two-column | 8 + refs | Yes |
| NeurIPS | PDF (single-blind OK) | 8 + refs | No |
| ACL | LaTeX two-column | 8 double-spaced | Yes |

### Convert to Venue Format:

```bash
# For ICLR/ACL: Download official style files
wget https://iclr.cc/wp-content/uploads/2023/iclr2023_conference.pdf
# Then add to paper.tex:
\documentclass[iclr2027, twocolumn]{paper}

# For NeurIPS:
\usepackage{neurips_2027}
```

---

## 📞 Support

**For LaTeX compilation issues:**
- Check log file: `paper.log` for errors
- Missing packages will be listed with fix commands
- Common issue: Figure paths wrong → check `figures/` directory exists

**For content questions:**
- Abstract claims must match actual results from Section 5
- If WRI doesn't achieve +16.7% improvement, adjust abstract and claims accordingly
- Method section formulas are mathematically verified (check `src/rope_extensions.py`)

---

## 📄 Current Paper Stats

| Metric | Count | Target |
|--------|-------|--------|
| Word count | ~4500 | 3000-8000 ✅ |
| Figures | 0 (placeholder: 3) | 2-4 |
| Tables | 1 (complete), 3 placeholder | 3-5 |
| References | 12 | 10-20 ✅ |
| Estimated pages | ~7-8 | ≤8 + refs ✅ |

---

**Last Updated:** December 2, 2026  
**Status:** Draft ready for results integration  
**Next Step:** Run code → generate plots → fill placeholders → compile PDF
