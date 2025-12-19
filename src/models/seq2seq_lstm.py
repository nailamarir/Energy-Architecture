import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)

    def forward(self, x):
        # x: [B, T, F]
        outputs, (h, c) = self.lstm(x)
        return h, c

class Decoder(nn.Module):
    def __init__(self, hidden_size=128, out_size=1, num_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(out_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, out_size)

    def forward(self, y0, hidden, steps):
        # y0: [B, 1, 1] start token (last observed target)
        # hidden: (h, c)
        outputs = []
        y_t = y0
        h, c = hidden
        for _ in range(steps):
            out, (h, c) = self.lstm(y_t, (h, c))
            y_t = self.fc(out)  # [B, 1, 1]
            outputs.append(y_t)
        return torch.cat(outputs, dim=1).squeeze(-1)  # [B, steps]

class Seq2SeqLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.1):
        super().__init__()
        self.encoder = Encoder(input_size, hidden_size, num_layers, dropout)
        self.decoder = Decoder(hidden_size, 1, num_layers, dropout)

    def forward(self, x, y_last, horizon=96):
        # x: [B, T, F], y_last: [B, 1] last observed target
        h, c = self.encoder(x)
        y0 = y_last.unsqueeze(1).unsqueeze(-1)  # [B,1,1]
        out = self.decoder(y0, (h, c), steps=horizon)
        return out
