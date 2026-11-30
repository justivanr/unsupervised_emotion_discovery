import os
import sys
import yaml
import shutil
import argparse
import traceback
from tqdm import tqdm
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).parent.parent.parent
load_dotenv(dotenv_path=ROOT_DIR / ".env")

from src.core.utils import (
    DEF_ANALYSIS_DIR, CLUST_CONFIG_DEFAULT, 
    get_device, check_audio_path, preload_cudnn, results_to_md
)
preload_cudnn() 

from src.llm.llm_analysis import llm_analysis
from src.clustering.clustering import clustering_analysis
from src.segmentation.segmentation import process_audio_file
from src.topic_modeling.topic_modeling import topic_modeling_analysis
from src.SpeechCueLLM.extract_audio_feature import process_segmented_csv
from src.SpeechCueLLM.postprocess_audio_feature import process_audio_features


def parse_args():
    parser = argparse.ArgumentParser(
        description="Speech emotion analysis pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
        Usage examples:
        # Basic analysis:
        uv run -m src.core.main --input-audio audio.wav --output-csv results.csv --model-path /path/to/wav2vec2/model

        # With custom parameters:
        uv run -m src.core.main --input-audio audio.mp3 --output-csv output.csv --num-classes 3 --speakers 2 --model-path /path/to/wav2vec2/model

        # With custom LLM methods:
        uv run -m src.core.main --input-audio audio.wav --output-csv results.csv --model-path /path/to/wav2vec2/model --llm-methods text_only text_audio

        # With topic modeling filtering:
        uv run -m src.core.main --input-audio audio.wav --output-csv results.csv --model-path /path/to/wav2vec2/model --enable-topic-filtering --topic-search-keywords kitchen

        # With all features:
        uv run -m src.core.main --input-audio audio.wav --output-csv results.csv --model-path /path/to/wav2vec2/model --llm-methods text_only text_audio --enable-topic-filtering --clustering-config custom_config.yaml --custom-clustering-config-name example_custom_algorithm
        """
    )
    
    # Required arguments
    required = parser.add_argument_group('required arguments')
    required.add_argument('--input-audio', required=True, help='Input audio file (wav, mp3, flac, m4a, mp4). If mp4, audio will be extracted automatically.')
    required.add_argument('--output-csv', required=True, help='Output CSV file name for final results (base path to which analysis approach suffixes will be added).')
    required.add_argument('--model-path', required=True, help='Path to Wav2Vec2 model for clustering')
    
    # Diarization arguments
    diarization = parser.add_argument_group('diarization arguments')
    diarization.add_argument('--language', default="it", help='Audio language code (default: it)')
    diarization.add_argument('--speakers', type=int, help='Number of speakers if known (optional)')
    diarization.add_argument('--model', default="large-v3-turbo", help='WhisperX model to use (default: large-v3-turbo)')
    
    # Audio Processing arguments
    audio_proc = parser.add_argument_group('audio processing arguments')
    audio_proc.add_argument('--num-classes', type=int, default=5, choices=[3, 4, 5, 6],
                             help='Number of classes for feature categorization (default: 5)')
    
    # Clustering arguments
    clustering = parser.add_argument_group('clustering arguments')
    clustering.add_argument('--clustering-config', default=CLUST_CONFIG_DEFAULT, help='Path to clustering YAML config file (optional)')
    clustering.add_argument('--custom-clustering-config-name',
                            help='Custom clustering config name to use from the --clustering-config file '
                                  '(optional, requires --clustering-config, mutually exclusive with --clustering-methods)')
    clustering.add_argument('--clustering-methods', nargs='+', choices=['kmeans', 'spectral', 'agglomerative'],
                             default=['kmeans'],
                             help='Clustering methods to use (default: kmeans, mutually exclusive with '
                                  '--custom-clustering-config-name)')
    
    # LLM Analysis arguments
    llm = parser.add_argument_group('LLM analysis arguments')
    llm.add_argument('--llm-config', help='Path to LLM config YAML file (optional)')
    llm.add_argument('--llm-methods', nargs='+', choices=['text_only', 'text_audio', 'pure_audio'],
                      default=['text_only'], help='LLM analysis methods to use (default: text_only)')
    
    # Topic modeling arguments
    topic = parser.add_argument_group('topic modeling arguments')
    topic.add_argument('--topic-config', help='Path to topic modeling config YAML file (optional)')
    topic.add_argument('--enable-topic-filtering', action='store_true',
                        help='Enable topic modeling to filter segments before clustering (optional)')
    topic.add_argument('--topic-search-keywords', nargs='+',
                        help='Keywords to search for similar topics (optional, requires --enable-topic-filtering)')
    
    # Misc arguments
    misc = parser.add_argument_group('misc arguments')
    misc.add_argument('--delete-temp-files', action='store_true', help='Delete temporary files after processing (optional)')
    misc.add_argument('--out-dir-analysis', default=DEF_ANALYSIS_DIR,
                       help='Directory to save intermediate analysis files (optional, default: same as output CSV directory)')
    
    args = parser.parse_args()
    _validate_args(parser, args)
    return args


def _validate_args(parser, args):
    for path_arg in ('input_audio', 'model_path', 'clustering_config', 'llm_config', 'topic_config'):
        path = getattr(args, path_arg)
        if path and not os.path.exists(path):
            parser.error(f"--{path_arg.replace('_', '-')} does not exist: '{path}'")
    
    # --- Clustering: custom config vs methods ---
    if args.custom_clustering_config_name and args.clustering_methods != ['kmeans']:
        parser.error("--custom-clustering-config-name and --clustering-methods are mutually exclusive; "
                     "pass only one of them.")
    
    # --- Topic modeling dependency ---
    if args.topic_search_keywords and not args.enable_topic_filtering:
        parser.error("--topic-search-keywords requires --enable-topic-filtering.")
    
    # --- Speakers sanity check ---
    if args.speakers is not None and args.speakers < 1:
        parser.error("--speakers must be a positive integer.")


def main():
    args = parse_args()
    print(f"[INFO] Starting speech emotion analysis of the following audio: {args.input_audio.split('/')[-1]}.\n"
          f"[INFO] Results will be stored in: {args.output_csv}.\n"
          f"[INFO] Will run the analysis will be based on the following approaches: {args.llm_methods}.\n"
          f"[INFO] Temporary files deleted at the end of the process? {args.delete_temp_files}.\n"
    )
    
    device = get_device()
    audio_path = check_audio_path(Path(args.input_audio))
    
    # Create temporary directory for intermediate files
    output_path = Path(args.output_csv)    
    temp_dir = output_path.parent / "temp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate intermediate file names
    audio_name = audio_path.stem
    features_csv = temp_dir / f"{audio_name}_features.csv"
    
    if not Path(args.model_path).exists():
        print(f"Error: Wav2Vec2 model path not found: {args.model_path}")
        raise FileNotFoundError(f"Model path not found: {args.model_path}")
    
    try:
        # Calculate total steps based on options
        # Base steps: segmentation, feature extraction, post-processing, clustering, LLM
        total_steps = 5  
        if args.enable_topic_filtering:
            total_steps += 1
        
        with tqdm(total=total_steps, desc="Pipeline Progress", unit="step") as pbar:
            
            # STEP 1: Audio Segmentation with WhisperX
            pbar.set_description("Audio segmentation...")
            print(f"================================\n[MODULE 1] Starting audio segmentation.\n================================")   
            segments_df = process_audio_file(
                audio_file=str(audio_path),
                output_dir=str(temp_dir),
                num_speakers=args.speakers,
                device=device,
                model_name=args.model,
                language=args.language
            )
            
            # Find the actual segmented CSV file created by process_audio_file
            actual_segmented_csv = temp_dir / f"segmented_{audio_name}.csv"
            if not actual_segmented_csv.exists():
                # Try alternative naming pattern
                actual_segmented_csv = temp_dir / f"{audio_name}_segmented.csv"
            
            if not actual_segmented_csv.exists():
                print(f"Error: Segmentation file not created")
                sys.exit(1)
            pbar.update(1)
            
            # STEP 2: Optional Topic Modeling Analysis (on segmented data)
            clustering_input_csv = str(actual_segmented_csv)  # Default input for next steps
            
            if args.enable_topic_filtering:
                print(f"================================\n[MODULE 1.2] Running topic modeling and filtering.\n================================")
                pbar.set_description("Topic modeling and filtering...")
                
                # Generate topic modeling output directory
                topic_output_dir = output_path.parent / f"{output_path.stem}_topic_modeling"
                
                # Prepare config if keywords are provided via CLI
                topic_config = None
                if args.topic_search_keywords:
                    # Create a temporary config with search keywords
                    topic_config_dict = {
                        'topic_search': {
                            'enable_search': True,
                            'search_keywords': args.topic_search_keywords,
                            'top_n': 5
                        }
                    }
                    # If user provided a config file, load and update it
                    if args.topic_config:
                        with open(args.topic_config, 'r') as f:
                            user_config = yaml.safe_load(f)
                            user_config.update(topic_config_dict)
                            topic_config_dict = user_config
                    
                    # Save temporary config
                    temp_config_path = temp_dir / "topic_config_temp.yaml"
                    with open(temp_config_path, 'w') as f:
                        yaml.dump(topic_config_dict, f)
                    topic_config = str(temp_config_path)
                else:
                    topic_config = args.topic_config
                
                # Run topic modeling and get filtered CSV
                filtered_csv_path = topic_modeling_analysis(
                    input_csv=clustering_input_csv,
                    output_dir=str(topic_output_dir),
                    config_path=topic_config,
                    return_filtered_csv=True  # This returns the filtered CSV path
                )
                
                if filtered_csv_path and Path(filtered_csv_path).exists():
                    clustering_input_csv = filtered_csv_path
                    print(f"Topic filtering applied. Using filtered data for next steps.")
                else:
                    print("Warning: Topic filtering failed, using original segmented data")
                
                pbar.update(1)
            
            # STEP 3: Audio Feature Extraction (on filtered or original data)
            print(f"================================\n[MODULE 2] Extracting audio features from segmented data.\n================================")
            pbar.set_description("Feature extraction...")
            features_df = process_segmented_csv(
                csv_file=clustering_input_csv,
                output_file=str(features_csv)
            )
            pbar.update(1)
            
            # STEP 4: Post-processing and Description Generation
            print(f"================================\n[MODULE 3] Post-processing audio features.\n================================")
            pbar.set_description("Post-processing...")
            processed_csv = temp_dir / f"{audio_name}_processed.csv"
            processed_df = process_audio_features(
                input_csv=str(features_csv),
                output_csv=str(processed_csv),
                num_classes=args.num_classes
            )
            pbar.update(1)
            print(f"[MODULE 3] Audio features post-processed.")

            # STEP 5: Clustering Analysis
            pbar.set_description("Clustering analysis...")
            print(f"================================\n[MODULE 4] Analyzing clusters with Wav2Vec2 model.\n================================")
            clustered_csv = temp_dir / f"{audio_name}_clustered.csv"
            final_df = clustering_analysis(
                input_csv=str(processed_csv),
                output_csv=str(clustered_csv),
                model_path=args.model_path,
                config_path=args.clustering_config,
                device=device,
                custom_config_name=args.custom_clustering_config_name,
                clustering_methods=args.clustering_methods
            )
            pbar.update(1)
            
            # STEP 6: LLM Analysis
            print(f"================================\n[MODULE 5] Generating emotional descriptions with LLMs.\n================================")
            pbar.set_description("LLM analysis...")
            output_res_files = llm_analysis(
                input_csv=str(clustered_csv),
                output_csv=str(args.output_csv),  # Final output
                analysis_methods=args.llm_methods,
                config_path=args.llm_config
            )
            pbar.update(1)
        
        print("\n" + "="*60)
        print(f"[COMPLETED] Emotional analysis for the input audio file has been completed!\n"
              f"Results saved to: {output_res_files}")
        print("="*60)
        print(f"[MARKDOWN] Reporting results to Markdown format in the analysis directory: {args.out_dir_analysis}")
        results_to_md(output_res_files, args.out_dir_analysis)
        
        if args.delete_temp_files:
            try:
                shutil.rmtree(temp_dir)
                print("[STATUS UPDATE] Temporary files removed.")
            except Exception as e:
                print(f"[WARNING] Could not clean up temporary files due to error: {e}")
        else:
            print(f"[STATUS UPDATE] Temporary files preserved in: {temp_dir}")
        
    except KeyboardInterrupt:
        print("\n[STATUS UPDATE] Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Error during execution: {type(e).__name__}: {str(e)}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()