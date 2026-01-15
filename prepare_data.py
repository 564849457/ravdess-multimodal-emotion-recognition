import os
import csv
from pathlib import Path

# ================= CONFIG =================
DATA_ROOT = Path("data/raw")
AUDIO_DIR = DATA_ROOT / "Audio_Speech_Actors_01-11"
VIDEO_DIR = DATA_ROOT / "Video_Speech_Actors_01-11"
OUTPUT_FILE = Path("data/metadata.csv")
# ==========================================

# RAVDESS emotion mapping (from official dataset documentation)
EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}


def extract_emotion_from_filename(filename: str) -> str:
    """Parse emotion ID from filename like '03-01-03-01-01-01-01.wav'"""
    try:
        emotion_id = filename.split("-")[2]
        return EMOTION_MAP.get(emotion_id, "unknown")
    except Exception:
        return "unknown"


def normalize_stem(name: str) -> str:
    """
    Normalize file stem by removing the first segment (modality prefix).
    Example:
        '03-01-03-01-01-01-01' -> '01-03-01-01-01-01'
        '01-01-03-01-01-01-01' -> '01-03-01-01-01-01'
    This allows matching between audio (03-) and video (01-) files.
    """
    parts = name.split("-")
    if len(parts) == 7:
        return "-".join(parts[1:])  # ignore the first field (01 or 03)
    return name


def build_metadata():
    """Scan audio/video directories and build metadata.csv"""
    print("🔍 Scanning directories...")
    print("Audio dir exists:", AUDIO_DIR.exists())
    print("Video dir exists:", VIDEO_DIR.exists())

    audio_files = list(AUDIO_DIR.rglob("*.wav"))
    video_files = list(VIDEO_DIR.rglob("*.mp4"))

    print(f"Found {len(audio_files)} audio files, {len(video_files)} video files")

    # Normalize names for matching
    audio_map = {normalize_stem(Path(f).stem): f for f in audio_files}
    video_map = {normalize_stem(Path(f).stem): f for f in video_files}

    matched, missing_audio, missing_video = [], [], []

    for stem, video_path in video_map.items():
        if stem in audio_map:
            emotion = extract_emotion_from_filename(stem)
            actor = stem.split("-")[-1]
            matched.append({
                "id": len(matched) + 1,
                "actor": actor,
                "emotion": emotion,
                "audio_path": str(audio_map[stem]).replace("\\", "/"),
                "video_path": str(video_path).replace("\\", "/")
            })
        else:
            missing_audio.append(stem)

    for stem in audio_map:
        if stem not in video_map:
            missing_video.append(stem)

    # Save CSV
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "actor", "emotion", "audio_path", "video_path"])
        writer.writeheader()
        writer.writerows(matched)

    print("\n✅ Metadata file created:", OUTPUT_FILE)
    print(f"Matched pairs: {len(matched)}")
    print(f"Missing audio files: {len(missing_audio)}")
    print(f"Missing video files: {len(missing_video)}")


if __name__ == "__main__":
    if not AUDIO_DIR.exists() or not VIDEO_DIR.exists():
        print("❌ Please check that your audio/video folders exist under data/raw/")
        print("Expected structure:")
        print("  data/raw/Audio_Speech_Actors_01-04/Actor_01/03-01-03-01-01-01-01.wav")
        print("  data/raw/Video_Speech_Actors_01-04/Actor_01/01-01-03-01-01-01-01.mp4")
    else:
        build_metadata()
