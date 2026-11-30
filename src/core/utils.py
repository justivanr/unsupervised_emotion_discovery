import os
import re
import av
import sys
import glob
import torch
import ctypes
import numpy as np
import pandas as pd
import soundfile as sf
import huggingface_hub
from pathlib import Path


ROOT_DIR = Path(__file__).parent.parent.parent
DEF_DATA_DIR = ROOT_DIR / "data" 
DEF_AUD_OUT_DIR = DEF_DATA_DIR / "audio"
DEF_ANALYSIS_DIR = DEF_DATA_DIR / "analysis"
CLUST_CONFIG_DEFAULT = ROOT_DIR / "configs" / "clustering_config.yaml"

MODALITY_PATTERNS = [
    (r"text[_\-]?audio", "Text-Audio"),
    (r"pure[_\-]?audio", "Pure Audio"),
    (r"audio[_\-]?only", "Pure Audio"),
    (r"text[_\-]?only", "Text Only"),
]


def get_device():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {dev}" + (f" ({torch.cuda.get_device_name(dev)})" if dev == "cuda" else ""))
    return dev


def preload_cudnn():
    """Work around ctranslate2>=4.5 failing to dlopen cuDNN 9 libs
    installed via the nvidia-cudnn-cu12 pip wheel (not on default
    linker path). Must run before importing whisperx/ctranslate2."""
    try:
        import nvidia.cudnn.lib as cudnn_lib
        
        # Check for __file__ first; if None, fall back to __path__
        if getattr(cudnn_lib, "__file__", None):
            lib_dir = os.path.dirname(cudnn_lib.__file__)
        elif getattr(cudnn_lib, "__path__", None):
            # __path__ is an iterable, so we grab the first directory
            lib_dir = list(cudnn_lib.__path__)[0]
        else:
            return # Could not resolve package path, exit silently
            
    except ImportError:
        return

    for so_file in glob.glob(os.path.join(lib_dir, "libcudnn_cnn.so*")):
        ctypes.CDLL(so_file, mode=ctypes.RTLD_GLOBAL)


"""Shim for pyannote.audio<=3.4.0 calling huggingface_hub.hf_hub_download
with the removed `use_auth_token` kwarg. huggingface_hub>=1.0 only accepts
`token`. Must run before importing whisperx.diarize / pyannote.audio."""
_original_hf_hub_download = huggingface_hub.hf_hub_download

def _patched_hf_hub_download(*args, **kwargs):
    if "use_auth_token" in kwargs:
        kwargs["token"] = kwargs.pop("use_auth_token")
    return _original_hf_hub_download(*args, **kwargs)

huggingface_hub.hf_hub_download = _patched_hf_hub_download

if hasattr(huggingface_hub, "snapshot_download"):
    _original_snapshot_download = huggingface_hub.snapshot_download

    def _patched_snapshot_download(*args, **kwargs):
        if "use_auth_token" in kwargs:
            kwargs["token"] = kwargs.pop("use_auth_token")
        return _original_snapshot_download(*args, **kwargs)

    huggingface_hub.snapshot_download = _patched_snapshot_download

        
def check_audio_path(audio_path, aud_out_dir=None):
        
    if not audio_path.suffix.lower() in ['.wav', '.mp3', '.flac', '.m4a']:
        if audio_path.suffix.lower() == '.mp4':
            print(f"[MP4 FILE] Input file is an MP4 video. Extracting audio...")
            audio_path = extract_wav_from_mp4(str(audio_path), aud_out_dir if aud_out_dir else DEF_AUD_OUT_DIR)
            return audio_path
        else:
            raise ValueError(f"Unsupported audio file format: {audio_path.suffix}")
    
    print(f"[INFO] Audio file found: {audio_path}")
    return audio_path


def extract_wav_from_mp4(mp4_path, output_dir=DEF_AUD_OUT_DIR, target_sr=16000):
    """
    Extracts audio from an MP4 video file and saves it as a WAV file in the specified output directory.

    Args:
        mp4_path (str): Path to the input MP4 video file.
        output_dir (str): Directory where the extracted WAV file will be saved.
        target_sr (int): Target sample rate for the output WAV (default: 16000).
    Returns:
        Path: Path to the extracted WAV file.
    """
    mp4_path = Path(mp4_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    wav_path = output_dir / f"{mp4_path.stem}_tmp.wav"

    try:
        container = av.open(str(mp4_path))
        audio_stream = next((s for s in container.streams if s.type == 'audio'), None)

        if audio_stream is None:
            print(f"Error: No audio stream found in {mp4_path}")
            sys.exit(1)

        resampler = av.audio.resampler.AudioResampler(
            format='s16',
            layout='mono',
            rate=target_sr,
        )

        frames = []
        for packet in container.demux(audio_stream):
            for frame in packet.decode():
                resampled_frames = resampler.resample(frame)
                # resample() can return a list of frames or a single frame depending on av version
                if not isinstance(resampled_frames, list):
                    resampled_frames = [resampled_frames]
                for rf in resampled_frames:
                    frames.append(rf.to_ndarray())

        container.close()

        if not frames:
            print(f"Error: No audio frames decoded from {mp4_path}")
            sys.exit(1)

        audio_array = np.concatenate(frames, axis=1).flatten()
        sf.write(str(wav_path), audio_array, target_sr, subtype='PCM_16')

    except av.AVError as e:
        print(f"Error: Failed to extract audio with PyAV.\n{e}")
        sys.exit(1)

    print(f"[MP4 FILE] Audio extracted to: {wav_path}")
    return wav_path
    
    
def infer_modality(filename: str) -> str:
    name = filename.lower()
    for pattern, label in MODALITY_PATTERNS:
        if re.search(pattern, name):
            return label
    return "Unknown"


def results_to_md(output_files, output_dir=None):
    written = []
    for csv_path in output_files:
        df = pd.read_csv(csv_path)
        base_name = os.path.splitext(os.path.basename(csv_path))[0]
        modality = infer_modality(base_name)

        target_dir = output_dir if output_dir else os.path.dirname(csv_path)
        if target_dir:
            os.makedirs(target_dir, exist_ok=True)
        md_path = os.path.join(target_dir, base_name + ".md") if target_dir else base_name + ".md"

        lines = [f"# Emotional Analysis - {modality} Approach", ""]
        df_sorted = df.sort_values(by="cluster", key=lambda s: s.astype(int))
        for _, row in df_sorted.iterrows():
            lines.append(f"## Cluster {row['cluster']}")
            lines.append("")
            lines.append(str(row.get("llm_response", "")).strip())
            lines.append("")

        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines).rstrip() + "\n")
        written.append(md_path)
        
    print(f"[INFO] Markdown files generated: {written}")
    
    return written