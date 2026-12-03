
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    LSTM_HIDDEN,
    LSTM_LAYERS,
    LSTM_DROPOUT,
    ATTN_HEADS,
    SENTIMENT_DIM,
    MACRO_DIM,
)

HORIZONS = [1, 5, 10, 30]
N_CLASSES = 3


class HybridStockModel(nn.Module):
    """
    Architecture reconstructed to match the November 27 checkpoints.

    BiLSTM -> Attention -> Sentiment/Macro branches -> Fusion
    -> 4 price heads and 4 trend heads.
    """

    def __init__(self, input_size):
        super().__init__()

        H = LSTM_HIDDEN
        EMBED_DIM = H * 2

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=H,
            num_layers=LSTM_LAYERS,
            batch_first=True,
            bidirectional=True,
            dropout=LSTM_DROPOUT if LSTM_LAYERS > 1 else 0.0,
        )

        # Multi-head attention
        self.attn = nn.MultiheadAttention(
            embed_dim=EMBED_DIM,
            num_heads=ATTN_HEADS,
            dropout=0.10,
            batch_first=True,
        )

        self.attn_norm = nn.LayerNorm(EMBED_DIM)

        # Sentiment branch
        self.sent_net = nn.Sequential(
            nn.Linear(SENTIMENT_DIM, 32),
            nn.GELU(),
            nn.Linear(32, 64),
            nn.GELU(),
        )

        # Macro branch
        self.macro_net = nn.Sequential(
            nn.Linear(MACRO_DIM, 32),
            nn.GELU(),
        )

        # Fusion: BiLSTM context + sentiment + macro features
        FUSION_DIM = 128
        self.fusion = nn.Sequential(
            nn.Linear(EMBED_DIM + 64 + 32, FUSION_DIM),
            nn.GELU(),
            nn.Dropout(0.2),
        )

        # Four independent price outputs
        self.price_heads = nn.ModuleList([
            nn.Linear(FUSION_DIM, 1)
            for _ in HORIZONS
        ])

        # Four independent trend outputs
        self.trend_heads = nn.ModuleList([
            nn.Linear(FUSION_DIM, N_CLASSES)
            for _ in HORIZONS
        ])

    def forward(self, x, sentiment, macro=None):
        batch_size = x.size(0)

        # LSTM
        lstm_out, _ = self.lstm(x)

        # Attention + residual
        attn_out, _ = self.attn(
            lstm_out,
            lstm_out,
            lstm_out,
            need_weights=False,
        )

        attended = self.attn_norm(lstm_out + attn_out)
        ctx = attended[:, -1, :]

        # Sentiment
        if sentiment.dim() == 3:
            sentiment = sentiment[:, -1, :]

        sentiment = torch.nan_to_num(
            sentiment,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        sent_feat = self.sent_net(sentiment)

        # Macro
        if macro is None:
            macro = torch.zeros(
                batch_size,
                MACRO_DIM,
                dtype=x.dtype,
                device=x.device,
            )

        macro = torch.nan_to_num(
            macro,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        macro_feat = self.macro_net(macro)

        # Fusion
        fused_input = torch.cat(
            [ctx, sent_feat, macro_feat],
            dim=1,
        )

        fused = self.fusion(fused_input)

        # Price predictions: (batch, 4)
        prices = torch.cat(
            [head(fused) for head in self.price_heads],
            dim=1,
        )

        # Trend logits: (batch, 4, 3)
        trends = torch.stack(
            [head(fused) for head in self.trend_heads],
            dim=1,
        )

        return prices, trends


class HybridLoss(nn.Module):
    """Combined Huber price loss and cross-entropy trend loss."""

    def __init__(self, price_w=1.0, trend_w=1.0):
        super().__init__()

        self.price_loss = nn.HuberLoss(delta=1.0)
        self.trend_loss = nn.CrossEntropyLoss()

        self.price_w = price_w
        self.trend_w = trend_w

    def forward(self, pred_p, pred_t, y_p, y_t):
        price_loss = self.price_loss(pred_p, y_p)

        # Average trend loss over all four horizons
        pred_t_flat = pred_t.reshape(-1, N_CLASSES)
        y_t_flat = y_t.reshape(-1).long()

        trend_loss = self.trend_loss(
            pred_t_flat,
            y_t_flat,
        )

        total_loss = (
            self.price_w * price_loss
            + self.trend_w * trend_loss
        )

        return total_loss, price_loss, trend_loss
