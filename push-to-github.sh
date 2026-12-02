#!/bin/bash
# Push local project to GitHub
# Run this after authenticating with: gh auth login

cd /opt/data/research-pipeline/llama-middle-context-fix

echo "=== Git Setup ==="
git status
git log --oneline -1

echo ""
echo "=== Checking GitHub Auth ==="
gh auth status 2>&1 || echo "Not authenticated - run: gh auth login"

if gh auth status > /dev/null 2>&1; then
    echo ""
    echo "✓ Authenticated! Pushing to GitHub..."
    
    # Rename branch if needed
    git branch -M main 2>/dev/null || true
    
    # Add any new files
    git add .
    git commit -m "WIP: Project initialization" --allow-empty
    
    # Push to remote
    git push -u origin main
    
    echo ""
    echo "=== Repository Created ==="
    echo "✓ Code pushed successfully!"
    echo "🔗 https://github.com/Aniruddha-Ganguly/llama-middle-context-fix"
else
    echo ""
    echo "⚠️  Not authenticated with GitHub CLI"
    echo ""
    echo "Please run in your terminal:"
    echo "  gh auth login"
    echo ""
    echo "Then run this script again."
fi
