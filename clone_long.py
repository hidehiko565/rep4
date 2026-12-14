import os
import re
import torch
import numpy as np
import soundfile as sf

from pathlib import Path
from qwen_tts import Qwen3TTSModel

# ========================================
# 1. 基本設定
# ========================================

BASE_DIR = Path(r"D:\Python\qwen_clone")

MODEL_NAME = BASE_DIR / "models" / "Qwen3-TTS-12Hz-0.6B-Base"

REF_AUDIO = BASE_DIR / "sample2.mp3"
INPUT_FILE = BASE_DIR / "input.txt"
OUTPUT_FILE = BASE_DIR / "output.wav"

# 分割した音声の保存先
TEMP_DIR = BASE_DIR / "temp_audio"

# 分割した音声連番の初期値
TEMP_NUMBER = 11

# 1回の生成で読み上げる最大文字数
MAX_CHARS = 40

# 文章間の無音時間（秒）
PAUSE_SECONDS = 0.4

# 段落間の無音時間（秒）
PARAGRAPH_PAUSE = 0.8

# ========================================
# 2. 参照音声の文字起こし
# ========================================

# sample.wavで実際に話している文章に変更
REF_TEXT = (
    "「本日はご来場いただきまして、誠にありがとうございます。開演に先立ちまして、お客様にお願い申し上げます。携帯電話など、音の出るものの電源はお切りください。また許可のない録音・撮影はご遠慮ください。皆様のご協力をよろしくお願いいたします。"
)

# ========================================
# 3. 原稿を読み込む
# ========================================

print("原稿を読み込んでいます...")

with open(INPUT_FILE, "r", encoding="utf-8-sig") as f:
    text = f.read()

text = text.replace("\r\n", "\n").replace("\r", "\n")

if not text.strip():
    raise ValueError("input.txt が空です。")

print("原稿文字数:", len(text))

# ========================================
# 4. 原稿を分割する
# ========================================

def split_text(text, max_chars=100):

    chunks = []

    # 空行を段落の区切りとして扱う
    paragraphs = re.split(r"\n\s*\n", text)

    for paragraph in paragraphs:

        paragraph = paragraph.strip()

        if not paragraph:
            continue

        # 段落内の改行を整理
        paragraph = re.sub(r"\s*\n\s*", "", paragraph)

        # 句読点で文章を分割
        sentences = re.split(
            r"(?<=[。！？!?])",
            paragraph
        )

        buffer = ""

        for sentence in sentences:

            sentence = sentence.strip()

            if not sentence:
                continue

            # 文字数が上限を超える場合
            if len(buffer) + len(sentence) > max_chars:

                if buffer:
                    chunks.append((buffer, False))
                    buffer = ""

                # 長すぎる文章は強制分割
                while len(sentence) > max_chars:

                    chunks.append(
                        (sentence[:max_chars], False)
                    )

                    sentence = sentence[max_chars:]

            buffer += sentence

        if buffer:
            chunks.append((buffer, True))

        elif chunks:
            # 段落末尾を記録
            last_text, _ = chunks[-1]
            chunks[-1] = (last_text, True)

    return chunks


chunks = split_text(text, MAX_CHARS)

print("分割数:", len(chunks))

for i, (chunk, _) in enumerate(chunks, 1):
    print(f"{i}: {chunk}")

# ========================================
# 5. モデルを読み込む
# ========================================

print("\nモデルを読み込んでいます...")

device = "cuda:0" if torch.cuda.is_available() else "cpu"

print("使用デバイス:", device)

model = Qwen3TTSModel.from_pretrained(
    str(MODEL_NAME),
    device_map=device,
    dtype=torch.float16 if device == "cuda:0" else torch.float32,
    local_files_only=True
)

print("モデル読み込み完了")

# ========================================
# 6. 音声生成
# ========================================

TEMP_DIR.mkdir(exist_ok=True)

audio_parts = []
sample_rate = None

cnt = TEMP_NUMBER
for i, (chunk, is_paragraph_end) in enumerate(chunks, 1):

    print("\n--------------------------------")
    print(f"生成中 {i}/{len(chunks)}")
    print(chunk)
    print("--------------------------------")

    try:

        wavs, sr = model.generate_voice_clone(
            text=chunk,
            language="Japanese",
            ref_audio=str(REF_AUDIO),
            ref_text=REF_TEXT
        )

        audio = np.asarray(wavs[0]).reshape(-1)

        if sample_rate is None:
            sample_rate = sr

        elif sr != sample_rate:
            raise ValueError("サンプリング周波数が一致しません。")

        # 個別音声を保存
        temp_file = TEMP_DIR / f"part_{cnt:04d}.wav"

        sf.write(temp_file, audio, sr)

        audio_parts.append(audio)

        # 無音時間
        pause = (
            PARAGRAPH_PAUSE
            if is_paragraph_end
            else PAUSE_SECONDS
        )

        silence = np.zeros(
            int(sr * pause),
            dtype=np.float32
        )

        audio_parts.append(silence)

        print(f"完了: {temp_file.name}")
        
        cnt += 1

    except Exception as e:

        print(f"エラー発生: {e}")
        print("生成済みの音声を保存して終了します。")
        break

# ========================================
# 7. 音声を結合する
# ========================================

if audio_parts:

    print("\n音声を結合しています...")

    final_audio = np.concatenate(audio_parts)

    sf.write(
        OUTPUT_FILE,
        final_audio,
        sample_rate
    )

    duration = len(final_audio) / sample_rate

    print("\n================================")
    print("音声生成完了")
    print("================================")
    print("出力ファイル:", OUTPUT_FILE)
    print(f"再生時間: {duration:.1f}秒")

else:

    print("音声を生成できませんでした。")
