from pathlib import Path
from moviepy import (
    ImageClip,
    AudioFileClip,
    concatenate_videoclips
)

# ==========================================
# 設定
# ==========================================

# 素材フォルダ
MATERIAL_DIR = Path(r"D:\Python\_mov_matel\matel")

# 出力MP4ファイル
OUTPUT_FILE = Path(r"D:\Python\_mov_matel\output.mp4")

# 動画設定
FPS = 24
VIDEO_WIDTH = 1920
VIDEO_HEIGHT = 1080

# ==========================================
# メイン処理
# ==========================================

def main():

    clips = []
    audio_clips = []

    # WAVファイルをファイル名順に取得
    wav_files = sorted(MATERIAL_DIR.glob("*.wav"))

    if not wav_files:
        raise RuntimeError("WAVファイルが見つかりません。")

    try:
        for wav_path in wav_files:

            # 対応するPNGファイル
            png_path = wav_path.with_suffix(".png")

            if not png_path.exists():
                raise FileNotFoundError(
                    f"対応するPNGがありません: {png_path}"
                )

            print(f"処理中: {wav_path.name}")

            # 音声読み込み
            audio = AudioFileClip(str(wav_path))
            audio_clips.append(audio)

            # WAVの再生時間を取得
            duration = audio.duration

            print(f"  再生時間: {duration:.3f}秒")

            # PNG画像を動画クリップにする
            image = (
                ImageClip(str(png_path))
                .resized(
                    new_size=(VIDEO_WIDTH, VIDEO_HEIGHT)
                )
                .with_duration(duration)
                .with_audio(audio)
            )

            clips.append(image)

        # 全クリップを連結
        final_video = concatenate_videoclips(
            clips,
            method="compose"
        )

        # MP4出力
        final_video.write_videofile(
            str(OUTPUT_FILE),
            fps=FPS,
            codec="libx264",
            audio_codec="aac",
            audio_fps=48000,
            preset="medium",
            threads=4
        )

        final_video.close()

    finally:
        for clip in clips:
            clip.close()

        for audio in audio_clips:
            audio.close()

    print("動画作成完了！")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
