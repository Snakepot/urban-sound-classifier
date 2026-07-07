"""
UrbanSound8K Classifier — Gradio Demo
用法: python app.py
默认监听 http://localhost:7860
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr

from model import load_model, predict, CLASS_NAMES, CLASS_EMOJIS

# ── 配置 ──────────────────────────────────────────────────
MODEL_PATH = os.environ.get("MODEL_PATH", "best_model.pth")
DEVICE = None  # None = 自动选 cuda / cpu

# ── 加载模型（启动时一次） ────────────────────────────────
print(f"加载模型：{MODEL_PATH}")
model, device = load_model(MODEL_PATH, DEVICE)
print(f"模型已加载，设备：{device}")


# ── 工具函数 ─────────────────────────────────────────────

def make_mel_figure(mel_db: np.ndarray) -> plt.Figure:
    """把 mel 频谱画成 matplotlib 图，返回 Figure 对象。"""
    fig, ax = plt.subplots(figsize=(6, 2.4))
    img = ax.imshow(
        mel_db,
        aspect="auto",
        origin="lower",
        cmap="magma",
        vmin=-80,
        vmax=0,
    )
    ax.set_xlabel("Time frames", fontsize=9)
    ax.set_ylabel("Mel bins", fontsize=9)
    ax.set_title("Mel Spectrogram (dB)", fontsize=10)
    plt.colorbar(img, ax=ax, format="%+2.0f dB", pad=0.02)
    fig.tight_layout()
    return fig


def make_bar_figure(results: list) -> plt.Figure:
    """把 top-k 预测概率画成横向条形图。"""
    labels = [f"{emoji} {name.split()[0]}" for name, emoji, _ in results]
    probs  = [p for _, _, p in results]

    colors = ["#6366f1" if i == 0 else "#c7d2fe" for i in range(len(results))]

    fig, ax = plt.subplots(figsize=(6, 1.8))
    bars = ax.barh(labels[::-1], probs[::-1], color=colors[::-1], height=0.55)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Confidence", fontsize=9)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    for bar, p in zip(bars, probs[::-1]):
        ax.text(
            bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
            f"{p:.1%}", va="center", fontsize=9,
        )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# ── 主推理函数（Gradio 调用） ─────────────────────────────

def classify_audio(audio_path: str):
    """
    audio_path: Gradio 传入的临时文件路径（str）
    返回: (结果文本, mel图, bar图)
    """
    if audio_path is None:
        return "请先上传或录制一段音频。", None, None

    try:
        results, mel_db = predict(audio_path, model, device, top_k=3)
    except Exception as e:
        return f"推理出错：{e}", None, None

    # ── 结果文字 ──
    top_name, top_emoji, top_prob = results[0]
    summary = (
        f"## {top_emoji} {top_name}\n\n"
        f"**置信度：{top_prob:.1%}**\n\n"
        "---\n"
        "**Top-3 预测：**\n\n"
        + "\n".join(
            f"- {emoji} {name}：{prob:.1%}"
            for name, emoji, prob in results
        )
    )

    mel_fig = make_mel_figure(mel_db)
    bar_fig = make_bar_figure(results)

    return summary, mel_fig, bar_fig


# ── 示例音频（可选，放到 examples/ 目录下） ───────────────
EXAMPLES = []
examples_dir = "examples"
if os.path.isdir(examples_dir):
    for fname in sorted(os.listdir(examples_dir)):
        if fname.endswith((".wav", ".mp3", ".ogg")):
            EXAMPLES.append(os.path.join(examples_dir, fname))


# ── Gradio UI ─────────────────────────────────────────────

with gr.Blocks(
    title="🎧 Urban Sound Classifier",
    theme=gr.themes.Soft(primary_hue="indigo"),
) as demo:

    gr.Markdown(
        """
        # 🎧 Urban Sound Classifier
        上传一段环境音频（≤10 秒），模型会自动识别它属于哪一类城市声音。

        > 模型：3 层 CNN · 训练集：UrbanSound8K（8732 条样本）· 测试准确率：**~87%**
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            audio_input = gr.Audio(
                label="上传音频 / 直接录音",
                type="filepath",
                sources=["upload", "microphone"],
            )
            run_btn = gr.Button("🔍 开始识别", variant="primary", size="lg")

            gr.Markdown("### 支持的声音类别")
            gr.Markdown(
                "\n".join(
                    f"- {e} {n}" for e, n in zip(CLASS_EMOJIS, CLASS_NAMES)
                )
            )

        with gr.Column(scale=2):
            result_md  = gr.Markdown(label="识别结果")
            bar_plot   = gr.Plot(label="置信度分布")
            mel_plot   = gr.Plot(label="Mel 频谱图")

    run_btn.click(
        fn=classify_audio,
        inputs=[audio_input],
        outputs=[result_md, mel_plot, bar_plot],
    )
    audio_input.change(
        fn=classify_audio,
        inputs=[audio_input],
        outputs=[result_md, mel_plot, bar_plot],
    )

    if EXAMPLES:
        gr.Examples(examples=EXAMPLES, inputs=audio_input)

    gr.Markdown(
        """
        ---
        **技术栈**：PyTorch · librosa · Gradio · UrbanSound8K  
        **源码**：[GitHub](https://github.com/your-username/urban-sound-classifier)
        """
    )

if __name__ == "__main__":
    demo.launch(share=False)
