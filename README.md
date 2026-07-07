# 🎧 Urban Sound Classifier

一个基于深度学习的城市环境声音分类器，能识别 10 类常见城市声音。

[![Demo](https://img.shields.io/badge/🤗%20HuggingFace-Demo-blue)](https://huggingface.co/spaces/your-username/urban-sound-classifier)

---

## 效果演示

上传一段音频，模型会输出：
- 预测类别 + 置信度
- Top-3 候选结果条形图
- Mel 频谱可视化

## 支持的类别

| 序号 | 类别 | 英文 |
|------|------|------|
| 0 | ❄️ 空调 | Air Conditioner |
| 1 | 📯 车喇叭 | Car Horn |
| 2 | 👦 儿童玩耍 | Children Playing |
| 3 | 🐕 狗叫 | Dog Bark |
| 4 | 🔩 钻孔 | Drilling |
| 5 | 🚗 引擎空转 | Engine Idling |
| 6 | 💥 枪声 | Gun Shot |
| 7 | 🔨 手持钻 | Jackhammer |
| 8 | 🚨 警笛 | Siren |
| 9 | 🎵 街头音乐 | Street Music |

## 模型架构

```
输入音频
  └─ Mel 频谱图 (128×128, dB)
       └─ CNN × 3 层 (32→64→128 通道, MaxPool)
            └─ 全连接层 (256) + Dropout(0.5)
                 └─ 输出 (10 类)
```

**训练细节：**
- 数据集：[UrbanSound8K](https://urbansounddataset.weizingchen.net/urbansound8k.html)（8732 条样本）
- 评估方式：fold10 作为测试集（官方推荐方式）
- 测试准确率：~87%（随机划分）/ ~72%（fold 划分）
- 训练设备：NVIDIA GPU（CUDA）

## 本地运行

```bash
# 1. 克隆项目
git clone https://github.com/your-username/urban-sound-classifier
cd urban-sound-classifier

# 2. 安装依赖
pip install -r requirements.txt

# 3. 把训练好的模型文件放到当前目录
cp /path/to/best_model.pth .

# 4. 启动 demo
python app.py
# 浏览器打开 http://localhost:7860
```

## 项目结构

```
urban-sound-classifier/
├── app.py            # Gradio demo 主入口
├── model.py          # 模型定义 + 推理逻辑
├── requirements.txt
├── best_model.pth    # 训练好的权重（需自行训练）
├── examples/         # 示例音频（可选）
│   └── *.wav
└── README.md
```

## 技术栈

- **深度学习**：PyTorch
- **音频处理**：librosa
- **Web Demo**：Gradio
- **数据集**：UrbanSound8K

## 下一步计划

- [ ] 接入 Whisper 实现语音转文字功能
- [ ] 增加实时麦克风流式推理
- [ ] 用 CLAP 实现"以文搜音"
