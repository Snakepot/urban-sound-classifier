import numpy as np
import librosa
import torch
import torch.nn as nn


CLASS_NAMES = [
    "空调 Air Conditioner",
    "车喇叭 Car Horn",
    "儿童玩耍 Children Playing",
    "狗叫 Dog Bark",
    "钻孔 Drilling",
    "引擎空转 Engine Idling",
    "枪声 Gun Shot",
    "手持钻 Jackhammer",
    "警笛 Siren",
    "街头音乐 Street Music",
]

CLASS_EMOJIS = ["❄️", "📯", "👦", "🐕", "🔩", "🚗", "💥", "🔨", "🚨", "🎵"]


class SpecAugment(nn.Module):
    """推理时直接跳过，训练时才生效。"""
    def __init__(self, freq_mask=20, time_mask=20):
        super().__init__()
        self.freq_mask = freq_mask
        self.time_mask = time_mask

    def forward(self, x):
        return x  # 推理模式下不做增强


class AudioCNN(nn.Module):
    """与 notebook 中 AudioCNNv2 完全一致的架构。"""
    def __init__(self):
        super().__init__()
        self.augment = SpecAugment(freq_mask=10, time_mask=15)
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        x = self.augment(x)
        return self.fc(self.conv(x))


def extract_mel(file_path, sr=22050, n_mels=128, max_len=128):
    y, _ = librosa.load(file_path, sr=sr, mono=True)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    if mel_db.shape[1] < max_len:
        mel_db = np.pad(mel_db, ((0, 0), (0, max_len - mel_db.shape[1])))
    else:
        mel_db = mel_db[:, :max_len]

    return mel_db


def load_model(model_path: str, device: str = None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AudioCNN()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model, device


def predict(file_path: str, model: AudioCNN, device: str, top_k: int = 3):
    """
    Returns:
        top_k_results: list of (class_name, emoji, probability)
        mel_db: raw mel spectrogram array for visualization
    """
    mel_db = extract_mel(file_path)

    # normalize and reshape for model
    X = mel_db.copy()
    X = (X - X.min()) / (X.max() - X.min() + 1e-8)
    X = torch.FloatTensor(X).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,128,128)

    with torch.no_grad():
        logits = model(X)
        probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    top_k_idx = probs.argsort()[::-1][:top_k]
    results = [
        (CLASS_NAMES[i], CLASS_EMOJIS[i], float(probs[i]))
        for i in top_k_idx
    ]
    return results, mel_db
