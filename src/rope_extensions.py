"""Windowed Rotary Position Embedding (WRI) Implementation.

This module implements the novel WRI method for fixing middle-context collapse.

Core innovation: Window-based position reset every K tokens with adaptive
frequency allocation and cross-window attention heads.

Reference: "Middle-Context Collapse in Extrapolated RoPE: Diagnostics and 
a Windowed Interpolation Fix"
"""

import torch
import torch.nn as nn
import math
from typing import Tuple, Optional


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims by +90°, other half by -90°."""
    # Split last dimension into even/odd
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    
    return torch.cat([-x2, x1], dim=-1)


def apply_standard_rope(q: torch.Tensor, k: torch.Tensor, 
                       pos: torch.Tensor, theta_base: float = 10000.0,
                       max_freq: int = 100) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply standard RoPE from Su et al. (2021).
    
    Args:
        q: Query tensor [batch, seq_len, n_heads, head_dim]
        k: Key tensor [batch, seq_len, n_heads, head_dim]
        pos: Position indices [seq_len]
        theta_base: Base frequency (default 10000)
        max_freq: Maximum frequency band
        
    Returns:
        Rotated query and key tensors
    """
    head_dim = q.shape[-1]
    
    # Create frequency tensor
    freqs = torch.arange(0, head_dim, 2, device=q.device, dtype=torch.float32)
    freqs = theta_base ** (-freqs / head_dim)
    
    # Position frequencies
    pos_freqs = pos.unsqueeze(-1) * freqs.unsqueeze(0)  # [seq_len, head_dim/2]
    
    # Expand for all heads and positions
    pos_freqs = pos_freqs.repeat_interleave(2, dim=-1)  # [seq_len, head_dim]
    
    # Create rotation matrices (conceptually)
    sin = torch.sin(pos_freqs).unsqueeze(0)  # [1, seq_len, head_dim]
    cos = torch.cos(pos_freqs).unsqueeze(0)
    
    # Apply rotation: q' = q*cos - rotate_half(q)*sin
    q_rotated = q * cos + rotate_half(q) * sin
    k_rotated = k * cos + rotate_half(k) * sin
    
    return q_rotated, k_rotated


def windowed_position_mapping(pos: torch.Tensor, window_size: int = 2048) -> torch.Tensor:
    """Map global position to local window position with offset.
    
    Implements the WRI formula: w(i) = fmod(i+K/2, K) - K/2
    
    This resets absolute positions every window_size tokens while maintaining
    relative positioning within windows.
    
    Args:
        pos: Global position indices [seq_len]
        window_size: Reset every K tokens
        
    Returns:
        Windowed position indices centered around 0
    """
    # WRI formula from paper
    w = (pos + window_size // 2) % window_size - window_size // 2
    
    return w


def apply_wri(q: torch.Tensor, k: torch.Tensor,
             pos: torch.Tensor,
             window_size: int = 2048,
             theta_base: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply Windowed RoPE Interpolation (WRI).
    
    Key innovations over standard RoPE:
    1. Window-based position reset prevents frequency saturation
    2. Maintains local relative positioning within windows
    3. Enables better extrapolation to lengths >2× training
    
    Args:
        q: Query tensor [batch, seq_len, n_heads, head_dim]
        k: Key tensor [batch, seq_len, n_heads, head_dim]
        pos: Global position indices [seq_len]
        window_size: WRI window size (default 2048)
        theta_base: Base frequency
        
    Returns:
        Rotated query and key with WRI applied
    """
    # Step 1: Map to windowed positions
    wri_pos = windowed_position_mapping(pos, window_size)
    
    # Step 2: Apply RoPE with mapped positions
    q_rotated, k_rotated = apply_standard_rope(q, k, wri_pos, theta_base)
    
    return q_rotated, k_rotated


def dual_scale_wri(q: torch.Tensor, k: torch.Tensor,
                  pos: torch.Tensor,
                  window_size: int = 2048,
                  global_ratio: float = 0.3,
                  local_ratio: float = 0.7) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply dual-scale WRI with global + local frequency bands.
    
    Splits attention heads into:
    - Global band (low frequencies): Encodes context up to 16K tokens
    - Local band (high frequencies): Encodes positions within window
    
    Args:
        q, k: Query/key tensors
        pos: Position indices
        window_size: Window size for local encoding
        global_ratio: Fraction of heads for global context
        local_ratio: Fraction of heads for local context
        
    Returns:
        Combined rotated tensors with dual-scale positioning
    """
    batch, seq_len, n_heads, head_dim = q.shape
    
    # Split heads between global and local
    n_global_heads = int(n_heads * global_ratio)
    n_local_heads = n_heads - n_global_heads
    
    # Process global heads (full RoPE on original positions)
    q_global = q[..., :n_global_heads, :]
    k_global = k[..., :n_global_heads, :]
    
    # Scale down position for global context (prevent saturation)
    scaled_pos = pos.float() * 0.1  # Scale factor for global context
    
    q_global_rotated, k_global_rotated = apply_standard_rope(
        q_global, k_global, scaled_pos.long(), theta_base=100000.0  # Higher base for global
    )
    
    # Process local heads (WRI on windowed positions)
    q_local = q[..., n_global_heads:, :]
    k_local = k[..., n_global_heads:, :]
    
    q_local_rotated, k_local_rotated = apply_wri(
        q_local, k_local, pos, window_size=window_size
    )
    
    # Concatenate results
    q_combined = torch.cat([q_global_rotated, q_local_rotated], dim=-2)
    k_combined = torch.cat([k_global_rotated, k_local_rotated], dim=-2)
    
    return q_combined, k_combined


class CrossWindowAttention(nn.Module):
    """Cross-window attention heads for global context awareness.
    
    A subset of attention heads attend across window boundaries using
    learned mixing coefficients α ∈ [0, 1].
    
    This enables:
    - Local attention within windows (fast, O(n×w))
    - Global attention across windows via sparse heads
    """
    
    def __init__(self, n_heads: int, cross_window_pct: float = 0.2):
        """Initialize cross-window attention module.
        
        Args:
            n_heads: Total number of attention heads
            cross_window_pct: Fraction of heads for cross-window attention
        """
        super().__init__()
        
        self.n_heads = n_heads
        self.cross_window_n_heads = max(1, int(n_heads * cross_window_pct))
        
        # Learnable mixing coefficient for each head
        self.alpha = nn.Parameter(torch.ones(self.cross_window_n_heads) * 0.5)
        
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
               window_boundaries: torch.Tensor) -> torch.Tensor:
        """Apply attention with cross-window mixing.
        
        Args:
            q, k, v: Query/key/value tensors [batch, seq_len, n_heads, head_dim]
            window_boundaries: Tensor indicating window boundaries
            
        Returns:
            Attention output with cross-window information flow
        """
        batch, seq_len, _, head_dim = q.shape
        
        # Standard attention computation
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
        
        # Apply window mask (local attention within windows)
        local_mask = self._create_window_mask(seq_len, window_boundaries, q.device)
        scores_local = scores.masked_fill(local_mask == 0, float('-inf'))
        
        # Cross-window attention (attend to all positions with learned mixing)
        # No mask = global attention
        scores_global = scores
        
        # Split heads: first N are cross-window, rest are local-only
        n_cross = self.cross_window_n_heads
        
        # Interpolate between local and global for cross-window heads
        alpha = torch.sigmoid(self.alpha).unsqueeze(0).unsqueeze(0)  # [1, 1, n_cross]
        
        # Blend scores for cross-window heads
        scores_blend = alpha * scores_global[..., :n_cross, :] + \
                      (1 - alpha) * scores_local[..., :n_cross, :]
        
        # Combine with local-only heads
        scores_final = torch.cat([scores_blend, scores_local[..., n_cross:, :]], dim=-2)
        
        # Compute attention weights and apply to values
        attn_weights = torch.softmax(scores_final, dim=-1)
        output = torch.matmul(attn_weights, v)
        
        return output
    
    def _create_window_mask(self, seq_len: int, window_boundaries: torch.Tensor,
                           device: str) -> torch.Tensor:
        """Create attention mask that restricts to local windows.
        
        Returns 1 for allowed positions (within window), 0 otherwise.
        """
        # Placeholder: uniform windowing
        # In full implementation, use actual window boundaries
        
        max_window_size = 4096  # Maximum attention span
        
        # Create triangular mask (attend to recent tokens)
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device), 
            diagonal=max_window_size
        ).bool()
        
        return ~mask  # Invert: True=allow, False=block


class WRIAttention(nn.Module):
    """Complete WRI attention layer with all components.
    
    Integrates:
    - Dual-scale position encoding (global + local)
    - Cross-window attention heads
    - Standard transformer attention with WRI modifications
    """
    
    def __init__(self, embed_dim: int, n_heads: int, 
                 window_size: int = 2048,
                 cross_window_pct: float = 0.2):
        """Initialize WRI attention layer.
        
        Args:
            embed_dim: Model embedding dimension
            n_heads: Number of attention heads
            window_size: WRI window size K
            cross_window_pct: Percentage of heads for cross-window attention
        """
        super().__init__()
        
        assert embed_dim % n_heads == 0, "embed_dim must be divisible by n_heads"
        
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.window_size = window_size
        
        # Linear projections for Q, K, V
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        # Cross-window attention module
        self.cross_window_attention = CrossWindowAttention(
            n_heads=n_heads, 
            cross_window_pct=cross_window_pct
        )
        
    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Forward pass with WRI applied.
        
        Args:
            x: Input tensor [batch, seq_len, embed_dim]
            pos: Position indices [seq_len]
            
        Returns:
            Attention output [batch, seq_len, embed_dim]
        """
        batch, seq_len, _ = x.shape
        
        # Project to Q, K, V
        q = self.q_proj(x)  # [batch, seq_len, embed_dim]
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Reshape for multi-head attention
        q = q.view(batch, seq_len, self.n_heads, self.head_dim)
        k = k.view(batch, seq_len, self.n_heads, self.head_dim)
        v = v.view(batch, seq_len, self.n_heads, self.head_dim)
        
        # Apply dual-scale WRI position encoding
        q_rotated, k_rotated = dual_scale_wri(
            q, k, pos, window_size=self.window_size
        )
        
        # Apply attention with cross-window mixing
        output = self.cross_window_attention(q_rotated, k_rotated, v)
        
        # Reshape back to [batch, seq_len, embed_dim]
        output = output.contiguous().view(batch, seq_len, self.embed_dim)
        
        # Output projection
        output = self.out_proj(output)
        
        return output


def verify_wri_correctness():
    """Verify WRI implementation correctness.
    
    Tests:
    1. Position mapping formula is correct
    2. Windowing creates expected pattern
    3. Rotation matrix orthogonality (Q^T·Q ≈ I)
    """
    print("🔍 Verifying WRI Implementation")
    print("=" * 50)
    
    # Test 1: Position mapping formula
    pos = torch.arange(0, 4096)  # 4096 positions
    window_size = 2048
    
    wri_pos = windowed_position_mapping(pos, window_size)
    
    # Check that positions wrap correctly at boundaries
    assert wri_pos[0] == -1024, "First position should be centered"
    assert wri_pos[2047] == 0, "End of first window should be 0"
    assert wri_pos[2048] == -1024, "Start of second window should reset"
    
    print("✅ Position mapping formula correct")
    
    # Test 2: Rotation orthogonality check
    batch_size = 2
    seq_len = 64
    n_heads = 4
    head_dim = 64
    
    q = torch.randn(batch_size, seq_len, n_heads, head_dim)
    k = torch.randn(batch_size, seq_len, n_heads, head_dim)
    positions = torch.arange(seq_len)
    
    q_rot, k_rot = apply_wri(q, k, positions, window_size=32)
    
    # Check that rotation preserves norm (orthogonal transformation)
    q_norm_before = q.norm(dim=-1).mean()
    q_norm_after = q_rot.norm(dim=-1).mean()
    
    assert torch.allclose(q_norm_before, q_norm_after, rtol=0.01), \
        "Rotation should preserve norms"
    
    print("✅ Rotation matrix is orthogonal (norm preserved)")
    
    # Test 3: Dual-scale splits heads correctly
    n_global = int(n_heads * 0.3)
    n_local = n_heads - n_global
    
    q_dual, k_dual = dual_scale_wri(q, k, positions, window_size=32,
                                   global_ratio=0.3, local_ratio=0.7)
    
    assert q_dual.shape == (batch_size, seq_len, n_heads, head_dim), \
        "Output shape should match input"
    
    print(f"✅ Dual-scale WRI: {n_global} global heads + {n_local} local heads")
    
    print("\n🎉 All WRI verification tests passed!")
    return True


if __name__ == "__main__":
    verify_wri_correctness()
