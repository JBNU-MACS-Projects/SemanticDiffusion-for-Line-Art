import torch
import torch.nn as nn
from ..modules.layers import PatchEmbed, TransformerBlock


class ContiEncoder(nn.Module):
    """
    Section 5.1.1: Conti Encoder
    Lightweight ViT architecture for encoding storyboard sketches.
    """

    def __init__(
            self,
            img_size=512,
            patch_size=16,
            in_ch=3,
            embed_dim=384,
            depth=12,
            num_heads=6,
            mlp_ratio=4.0,
            drop_rate=0.0
    ):
        super().__init__()
        self.embed_dim = embed_dim

        # [cite_start]Patch Embedding [cite: 1664]
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_ch=in_ch,
            embed_dim=embed_dim
        )

        # [cite_start]Transformer Blocks [cite: 1694]
        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                drop=drop_rate
            ) for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) Conti image
        Returns:
            z: (B, N, D) Sequence of visual tokens
            g: (B, D) Global average pooled feature
        """
        z = self.patch_embed(x)  # (B, N, D)

        for blk in self.blocks:
            z = blk(z)

        z = self.norm(z)

        # [cite_start]Global pooling for query construction [cite: 1708]
        g = z.mean(dim=1)

        return z, g


class TextEncoder(nn.Module):
    """
    Section 5.1.2: Text Encoder
    Transformer-based encoder for character text descriptions.
    """

    def __init__(
            self,
            vocab_size=32000,
            max_len=64,
            embed_dim=512,
            depth=6,
            num_heads=8,
            mlp_ratio=4.0
    ):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_len, embed_dim)  # Learned 1D absolute [cite: 1719]

        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio
            ) for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.proj_global = nn.Linear(embed_dim, embed_dim)

    def forward(self, token_ids):
        """
        Args:
            token_ids: (B, L) LongTensor
        Returns:
            z: (B, L, D) Text token sequence
            e_text: (B, D) Global semantic embedding
        """
        B, L = token_ids.shape
        device = token_ids.device

        # Positional Encoding
        pos = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        x = self.token_emb(token_ids) + self.pos_emb(pos)

        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)

        # [cite_start]Global embedding via Mean Pooling + Linear Projection [cite: 1800]
        global_mean = x.mean(dim=1)
        e_text = self.proj_global(global_mean)

        return x, e_text


class LineArtEncoder(nn.Module):
    """
    Section 5.1.3: Line-art Encoder (CNN-Transformer Hybrid)
    Used for encoding both Static References and Dynamic Generated crops.
    """

    def __init__(
            self,
            in_ch=1,
            base_ch=64,
            feature_dim=256,
            depth=6,
            num_heads=8,
            mlp_ratio=4.0,
            *args,
            **kwargs,
    ):
        super().__init__()

        # [cite_start]CNN Stem for local stroke patterns [cite: 1756]
        self.conv1 = nn.Conv2d(in_ch, base_ch, kernel_size=3, stride=2, padding=1)
        self.norm1 = nn.GroupNorm(8, base_ch)

        self.conv2 = nn.Conv2d(base_ch, base_ch * 2, kernel_size=3, stride=2, padding=1)
        self.norm2 = nn.GroupNorm(8, base_ch * 2)

        self.conv3 = nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=3, stride=2, padding=1)
        self.norm3 = nn.GroupNorm(8, base_ch * 4)

        self.act = nn.GELU()

        # [cite_start]Projection to feature dimension [cite: 1795]
        self.proj = nn.Linear(base_ch * 4, feature_dim)

        # Positional Embedding (initialized dynamically or fixed max size)
        self.pos_embed = None

        # Transformer Blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim=feature_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio
            ) for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, x):
        """
        Args:
            x: (B, 1, H, W) Line art image (Grayscale)
        Returns:
            f: (B, D) Global identity feature
        """
        # CNN Stem Forward
        x = self.act(self.norm1(self.conv1(x)))
        x = self.act(self.norm2(self.conv2(x)))
        x = self.act(self.norm3(self.conv3(x)))

        # Flatten and Project
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        x = self.proj(x)  # (B, N, D)

        # Add Positional Embedding
        # Note: Implementing dynamic interpolation/creation as per appendix code logic
        if self.pos_embed is None or self.pos_embed.shape[1] != H * W:
            self.pos_embed = nn.Parameter(
                torch.zeros(1, H * W, x.size(-1), device=x.device)
            )
            nn.init.trunc_normal_(self.pos_embed, std=0.02)

        x = x + self.pos_embed

        # Transformer Forward
        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)

        # [cite_start]Global pooling [cite: 1871]
        f = x.mean(dim=1)

        return f