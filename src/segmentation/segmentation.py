import os
import sys
import torch
import argparse
from tqdm import tqdm
from pathlib import Path
from dotenv import load_dotenv

from src.segmentation.utils import WhisperXConfig, WhisperXProcessor, AudioSegmenter

ROOT_DIR = Path(__file__).parent.parent.parent
load_dotenv(dotenv_path=ROOT_DIR / ".env")


def process_audio_file(audio_file, output_dir, num_speakers=None, device=None,
                       model_name="large-v3-turbo", language="it", hf_token=None):
    """ Process a single audio file for segmentation, transcription, alignment, and diarization.
    Args:
        audio_file (str): Audio file path
        output_dir (str): Audio file directory
        num_speakers (int, optional): Number of speakers (if known)
        device (torch.device, optional): Device to use for processing (default: auto)
        model_name (str): WhisperX model name
        language (str): language code (default: "it")
        hf_token (str): HuggingFace token for diarization (if not in .env file)
    Returns:
        pd.DataFrame: DataFrame with segmented audio information
    """
    # Get HuggingFace token from env if not provided
    if not hf_token:
        hf_token = os.getenv('HF_TOKEN')
    if not hf_token:
        raise ValueError("HuggingFace token required. Set HF_TOKEN in .env file or provide via hf_token parameter")
    
    # Verify audio file exists
    if not Path(audio_file).exists():
        raise FileNotFoundError(f"Audio file not found: {audio_file}")
    
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    comp_type = "float16" if (device == "cuda" or getattr(device, "type", None) == "cuda") else "int8"
        
    config = WhisperXConfig(
        model_name=model_name,
        language=language,
        device=device,
        compute_type=comp_type,
    )
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Initialize processor
    processor = WhisperXProcessor(config, hf_token)
    processor.load_model()
    segmenter = AudioSegmenter(config)
    
    print(f"Processing: {Path(audio_file).name}")
    
    try:
        # Step 1: Process transcription (includes transcribe, align, diarize, segment processing)
        print("Transcribing & processing segments...")
        transcript_df = processor.process_file(str(audio_file), num_speakers)
        audio_name = Path(audio_file).stem
        
        # Step 2: Create audio segments  
        print("Creating audio clips...")
        segments_dir = output_path / f"segmented_{audio_name}"
        segments_report_df = segmenter.segment_audio(str(audio_file), transcript_df, str(segments_dir))
        
        # Step 3: Save results
        print("Saving results...")
        segments_report_path = output_path / f"segmented_{audio_name}.csv"
        segments_report_df.to_csv(segments_report_path, index=False)
        
        successful_segments = segments_report_df['success'].sum()
        print(f"Audio segments created: {successful_segments}/{len(segments_report_df)}")
        print(f"Results saved: {segments_report_path}")
        
        return segments_report_df
        
    except Exception as e:
        print(f"[ERROR] Error processing {audio_file}: {str(e)}")
        raise


def parse_args():
    parser = argparse.ArgumentParser(
        description="Segmentation Process - Audio transcription, alignment, diarization and segmentation",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--audio", "-a", help="Path to single audio file (e.g. song.mp3)")
    input_group.add_argument("--input-dir", "-i", help="Directory containing audio files to process")
    
    parser.add_argument("--speakers", "-s", type=int, help="Number of speakers (if known)")
    parser.add_argument("--output", "-o", required=True, help="Output directory for results")
    parser.add_argument("--language", "-l", default="it", help="Audio language code (default: it)")
    parser.add_argument("--token", "-t", help="HuggingFace token for diarization (if not in .env file)")
    parser.add_argument("--model", default="large-v3-turbo", help="WhisperX model name (default: large-v3-turbo)")
    parser.add_argument("--device", choices=["cuda", "cpu", "auto"], default=None, help="Processing device (default: auto)")
    args = parser.parse_args()

    return args

def main():
    """
    Audio Segmentation - Transcription, alignment, diarization and segmentation.

    Usage:
        # Single file segmentation:
        python segmentation.py --audio audio_file.wav --output results/

        # Multiple files segmentation:
        python segmentation.py --input-dir audio_files/ --output results/

        # Example with specific parameters:
        python segmentation.py --audio audio_file.mp3 --output results/ --speakers 3 --language it
    """
    args = parse_args()
    
    # Get HuggingFace token from env or args
    hf_token = args.token or os.getenv('HF_TOKEN')
    if not hf_token:
        print("Error: HuggingFace token required. Provide via --token argument or set HF_TOKEN in .env file")
        sys.exit(1)
    
    if args.device == None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    comp_type = "float16" if (device == "cuda" or getattr(device, "type", None) == "cuda") else "int8"
        
    config = WhisperXConfig(
        model_name=args.model, language=args.language, device=device, compute_type=comp_type,
    )
    
    # Collect audio files to process
    audio_files = []
    if args.audio:
        if not Path(args.audio).exists():
            print(f"Error: Audio file not found: {args.audio}")
            sys.exit(1)
        audio_files = [args.audio]
    
    elif args.input_dir:
        input_path = Path(args.input_dir)
        if not input_path.exists():
            print(f"Error: Input directory not found: {args.input_dir}")
            sys.exit(1)
            
        # Audio extensions to search for
        extensions = [".wav", ".mp3", ".m4a", ".flac", ".mp4", ".avi"]
        for ext in extensions:
            audio_files.extend(input_path.glob(f"*{ext}"))
            audio_files.extend(input_path.glob(f"*{ext.upper()}"))
        
        if not audio_files:
            print(f"No audio files found in {args.input_dir} with extensions {extensions}")
            sys.exit(1)
    
    print(f"Found {len(audio_files)} audio file(s) to process")
    
    # Create output directory
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)
    
    processor = WhisperXProcessor(config, hf_token)
    processor.load_model()
    segmenter = AudioSegmenter(config)
    
    for i, audio_file in enumerate(audio_files, 1):
        print(f"\n[{i}/{len(audio_files)}] Processing: {Path(audio_file).name}")
        
        with tqdm(total=3, desc="Progress", leave=False) as pbar:
            try:
                # Step 1: Process transcription (includes transcribe, align, diarize, segment processing)
                pbar.set_description("Transcribing & processing segments")
                transcript_df = processor.process_file(str(audio_file), args.speakers)
                audio_name = Path(audio_file).stem
                pbar.update(1)
                
                # Step 2: Create audio segments
                pbar.set_description("Creating audio clips")
                segments_dir = output_path / f"segmented_{audio_name}"
                segments_report_df = segmenter.segment_audio(str(audio_file), transcript_df, str(segments_dir))
                pbar.update(1)
                
                # Step 3: Save results
                pbar.set_description("Saving results")
                segments_report_path = output_path / f"segmented_{audio_name}.csv"
                segments_report_df.to_csv(segments_report_path, index=False)
                pbar.update(1)
                
                successful_segments = segments_report_df['success'].sum()
                print(f"Audio segments created: {successful_segments}/{len(segments_report_df)}")
                print(f"Results saved: {segments_report_path}")
                
            except Exception as e:
                print(f"Error processing {audio_file}: {str(e)}")
                continue
    
    print("\n Processing completed!")


if __name__ == "__main__":
    main()