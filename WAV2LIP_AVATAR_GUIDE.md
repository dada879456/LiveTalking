# Wav2Lip 新人物形象生成指南

## 重要说明

**Wav2Lip 不需要训练模型本身**，它使用的是预训练模型 `wav2lip.pth`。你只需要为新的视频/人物生成 avatar 数据即可。

## 步骤 1: 准备视频

准备一个包含人物说话的视频文件，要求：
- 视频中人物面部清晰可见
- 人物在视频中说话（有口型变化）
- 视频质量尽量高
- 建议时长：10-30秒（至少包含一个完整的说话周期）
- 格式：mp4, avi 等常见视频格式

## 步骤 2: 生成 Avatar 数据

使用项目提供的 `genavatar.py` 脚本从视频生成 avatar 数据：

```bash
python wav2lip/genavatar.py --video_path your_video.mp4 --avatar_id my_new_character
```

### 参数说明：

- `--video_path`: 你的视频文件路径（必需）
- `--avatar_id`: avatar 的 ID 名称，将作为文件夹名称（默认：wav2lip_avatar1）
- `--img_size`: 人脸图像尺寸（默认：96，建议保持默认）
- `--pads`: 人脸检测的填充值，格式为 `[top, bottom, left, right]`（默认：[0, 10, 0, 0]）
  - 如果检测到的人脸区域不完整（比如下巴被截断），可以调整这个参数
  - 例如：`--pads 0 20 0 0` 表示在底部增加 20 像素的填充
- `--nosmooth`: 禁用面部检测的平滑处理（一般不推荐）
- `--face_det_batch_size`: 人脸检测的批次大小（默认：16）

### 示例：

```bash
# 基本用法
python wav2lip/genavatar.py --video_path ./my_video.mp4 --avatar_id my_character

# 如果人脸检测不完整，调整填充
python wav2lip/genavatar.py --video_path ./my_video.mp4 --avatar_id my_character --pads 0 20 0 0

# 使用更大的图像尺寸（如果视频质量很高）
python wav2lip/genavatar.py --video_path ./my_video.mp4 --avatar_id my_character --img_size 256
```

## 步骤 3: 验证生成的文件结构

脚本会自动在 `./data/avatars/{avatar_id}/` 目录下生成文件，无需手动移动。

确保 `./data/avatars/{avatar_id}/` 目录下包含以下内容：

```
data/avatars/my_character/
├── full_imgs/          # 完整视频帧（按序号命名：00000000.png, 00000001.png, ...）
├── face_imgs/          # 裁剪后的人脸图像（按序号命名：00000000.png, 00000001.png, ...）
└── coords.pkl          # 人脸坐标信息（pickle 格式）
```

## 步骤 5: 运行 LiveTalking

使用新生成的 avatar 运行项目：

```bash
python app.py --transport webrtc --model wav2lip --avatar_id my_character
```

## 常见问题

### 1. 人脸检测失败

**问题**：提示 "Face not detected!"

**解决方案**：
- 确保视频中人物面部清晰可见
- 尝试调整 `--pads` 参数，增加填充区域
- 检查视频是否包含足够的人脸画面

### 2. 生成的人脸区域不完整

**问题**：生成的人脸图像缺少下巴或其他部分

**解决方案**：
- 增加底部填充：`--pads 0 20 0 0` 或更多
- 如果还是不够，可以尝试 `--pads 0 30 0 0`

### 3. 视频质量要求

**建议**：
- 分辨率：至少 480p，推荐 720p 或更高
- 帧率：25fps 或 30fps
- 人物在画面中央，面部清晰
- 光线充足，避免阴影遮挡

### 4. 视频时长

- 最短：建议至少 5-10 秒
- 推荐：10-30 秒
- 最长：理论上没有限制，但太长的视频处理时间会很长

### 5. 多个 Avatar

你可以为不同的人物生成多个 avatar，只需要：
1. 使用不同的 `--avatar_id` 参数
2. 将每个 avatar 都放在 `./data/avatars/` 目录下
3. 运行时通过 `--avatar_id` 参数切换

## 高级用法

### 自定义图像尺寸

如果视频质量很高，可以使用更大的图像尺寸：

```bash
python wav2lip/genavatar.py --video_path ./my_video.mp4 --avatar_id my_character --img_size 256
```

注意：更大的尺寸会占用更多内存，但可能提高质量。

### 批量生成

如果有多个视频需要处理，可以编写脚本：

```bash
# Windows PowerShell 示例
$videos = @("video1.mp4", "video2.mp4", "video3.mp4")
foreach ($video in $videos) {
    $name = [System.IO.Path]::GetFileNameWithoutExtension($video)
    python wav2lip/genavatar.py --video_path $video --avatar_id $name
}
```

## 技术说明

### Wav2Lip 工作原理

1. **预训练模型**：`wav2lip.pth` 是一个已经训练好的模型，可以生成口型同步
2. **Avatar 数据**：`genavatar.py` 从视频中提取：
   - `full_imgs/`: 完整的视频帧，用于背景
   - `face_imgs/`: 裁剪的人脸区域，用于口型生成
   - `coords.pkl`: 人脸在原始图像中的位置坐标

3. **推理过程**：
   - 模型接收音频特征
   - 生成对应的人脸口型
   - 将生成的人脸贴回原始视频帧的对应位置

### 为什么不需要训练？

Wav2Lip 是一个通用的人脸口型同步模型，它已经学习了如何根据音频生成口型。你只需要提供：
- 目标人物的视频帧（用于提取人脸和背景）
- 音频（用于生成口型）

模型会自动将生成的口型应用到目标人物上。

## 参考

- 项目文档：https://livetalking-doc.readthedocs.io/
- Wav2Lip 原始项目：https://github.com/Rudrabha/Wav2Lip
- 常见问题：查看 `assets/faq.md`

