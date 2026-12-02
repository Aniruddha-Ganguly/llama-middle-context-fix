#!/bin/bash
# Compile LaTeX paper to PDF
# Usage: ./compile_paper.sh

set -e  # Exit on error

echo "========================================="
echo "  Compiling WRI Research Paper"
echo "========================================="
echo ""

cd "$(dirname "$0")"

# Check required files exist
if [ ! -f "paper.tex" ]; then
    echo "❌ Error: paper.tex not found!"
    exit 1
fi

if [ ! -f "references.bib" ]; then
    echo "❌ Error: references.bib not found!"
    exit 1
fi

echo "✅ Found paper.tex and references.bib"
echo ""

# Create figures directory if it doesn't exist (for plots)
mkdir -p figures
echo "📁 Created/verified figures/ directory for plots"
echo ""

# Check if we have plots to include
if [ "$(ls -1 ../results/plots/*.png 2>/dev/null | wc -l)" -gt 0 ]; then
    echo "📊 Copying generated plots to figures/..."
    cp ../results/plots/*.png figures/ 2>/dev/null || true
    ls -la figures/
    echo ""
else
    echo "⚠️  No plots found in results/plots/. Paper will compile without figures."
    echo "   Run experiments first:"
    echo "   cd .. && python experiments/run_all_experiments.py --mode diagnostics"
    echo ""
fi

# First pass: Generate .aux file with citation info
echo "📝 Pass 1: Initial compilation..."
pdflatex -interaction=nonstopmode paper.tex > /dev/null 2>&1 || {
    echo "⚠️  First pass completed (warnings are OK)"
}

# Run BibTeX to resolve references
echo "📚 Processing bibliography..."
bibtex paper.aux > /dev/null 2>&1 || {
    echo "❌ Error: bibtex failed"
    exit 1
}

# Second pass: Resolve cross-references
echo "📝 Pass 2: Resolving references..."
pdflatex -interaction=nonstopmode paper.tex > /dev/null 2>&1 || {
    echo "⚠️  Second pass completed (warnings are OK)"
}

# Third pass: Final compilation
echo "📝 Pass 3: Final compilation..."
pdflatex -interaction=nonstopmode paper.tex > /dev/null 2>&1 || {
    echo "❌ Error: Final compilation failed"
    cat paper.log
    exit 1
}

# Check if PDF was generated
if [ -f "paper.pdf" ]; then
    echo ""
    echo "========================================="
    echo "  ✅ SUCCESS! Paper compiled!"
    echo "========================================="
    echo ""
    echo "📄 Output: paper.pdf ($(du -h paper.pdf | cut -f1))"
    echo ""
    
    # Show compilation summary
    echo "📊 Compilation Summary:"
    grep -E "(LaTeX Warning|Package|Output written)" paper.log | tail -10 || true
    echo ""
    
    echo "🔍 Quick stats from paper.log:"
    echo "  Pages: $(grep 'Output written on' paper.log | grep -oP '\d+(?=\s+pages)' || echo "unknown")"
    echo "  References: $(grep 'Citation (.*?) on page' paper.log | wc -l) citations resolved"
    echo ""
    
    # Open PDF if on macOS
    if [[ "$OSTYPE" == "darwin"* ]]; then
        echo "🖼️  Opening PDF in default viewer..."
        open paper.pdf 2>/dev/null || true
    fi
    
    exit 0
else
    echo ""
    echo "========================================="
    echo "  ❌ FAILED: PDF not generated"
    echo "========================================="
    echo ""
    echo "🔍 Check these common issues:"
    echo "   1. Missing LaTeX packages (check paper.log)"
    echo "   2. Missing image files in figures/"
    echo "   3. Syntax errors in paper.tex"
    echo ""
    echo "📋 Error log:"
    tail -50 paper.log
    
    exit 1
fi
