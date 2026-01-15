import os
import csv
import numpy as np
import pandas as pd
import librosa
import cv2
import mediapipe as mp
from tqdm import tqdm
from pathlib import Path

# ================= CONFIG =================
METADATA_FILE = Path("data/metadata.csv")
AUDIO_FEATURE_FILE = Path("features/audio_features.csv")
VIDEO_FEATURE_FILE = Path("features/video_features.csv")
FUSION_FEATURE_FILE = Path("features/fusion_features.csv")
# ==========================================

# Initialize MediaPipe FaceMesh
mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def extract_audio_features(audio_path):
    """Extract MFCC, Chroma, Spectral Contrast features from audio"""
    try:
        y, sr = librosa.load(audio_path, sr=None)
        # Trim silence
        y, _ = librosa.effects.trim(y)
        # Extract features
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        spec_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)

        features = np.hstack([
            np.mean(mfcc, axis=1),
            np.mean(chroma, axis=1),
            np.mean(spec_contrast, axis=1)
        ])
        return features
    except Exception as e:
        print(f"⚠️ Audio feature extraction failed: {audio_path} ({e})")
        return np.zeros(13 + 12 + 7)

def extract_video_features(video_path):
    """Extract mean 3D face landmarks using MediaPipe"""
    try:
        cap = cv2.VideoCapture(video_path)
        frame_features = []
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = mp_face_mesh.process(rgb)
            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    coords = np.array([[lm.x, lm.y, lm.z] for lm in face_landmarks.landmark]).flatten()
                    frame_features.append(coords)
        cap.release()
        if frame_features:
            return np.mean(frame_features, axis=0)
        else:
            return np.zeros(468 * 3)
    except Exception as e:
        print(f"⚠️ Video feature extraction failed: {video_path} ({e})")
        return np.zeros(468 * 3)

def main():
    df = pd.read_csv(METADATA_FILE)
    print(f"✅ Loaded metadata: {len(df)} paired samples")

    audio_features, video_features, fusion_features = [], [], []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting features"):
        audio_path = row["audio_path"]
        video_path = row["video_path"]
        emotion = row["emotion"]
        actor = row["actor"]

        # Extract features
        a_feat = extract_audio_features(audio_path)
        v_feat = extract_video_features(video_path)
        f_feat = np.concatenate([a_feat, v_feat])

        # Append with labels
        audio_features.append(np.concatenate([[actor, emotion], a_feat]))
        video_features.append(np.concatenate([[actor, emotion], v_feat]))
        fusion_features.append(np.concatenate([[actor, emotion], f_feat]))

    # Save all to CSV
    AUDIO_FEATURE_FILE.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(audio_features).to_csv(AUDIO_FEATURE_FILE, index=False)
    pd.DataFrame(video_features).to_csv(VIDEO_FEATURE_FILE, index=False)
    pd.DataFrame(fusion_features).to_csv(FUSION_FEATURE_FILE, index=False)

    print(f"\n✅ Audio features saved: {AUDIO_FEATURE_FILE}")
    print(f"✅ Video features saved: {VIDEO_FEATURE_FILE}")
    print(f"✅ Fusion features saved: {FUSION_FEATURE_FILE}")

if __name__ == "__main__":
    main()
