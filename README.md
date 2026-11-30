<div align="center">

**Unsupervised Emotion Pattern Discovery in Long-Form Speech via Acoustic Clustering and Language Model Interpretation**

Francesco Manco · Ivan Rinaldi · Roberto Anglani · Eufemia Lella · Giovanna Castellano · Gennaro Vessio

[![MTAP](https://img.shields.io/badge/MTAP-4b68b7)](https://link.springer.com/journal/11042)
[![Paper](https://img.shields.io/badge/Paper-b31b1b.svg)](https://doi.org/10.1007/s11042-026-21994-0)
[![Model](https://img.shields.io/badge/🤗%20HF-FineTunedWav2Vec2-yellow)](https://huggingface.co/justivanr/wav2vec2-it-emovonalmente-emotion)

![](./assets/unsupervised_emotion_discovery_architecture.png)

The framework performs unsupervised emotion analysis of long, multi-speaker conversations by combining speaker diarization, Wav2Vec2-based acoustic feature extraction, and clustering to discover latent emotional patterns without labeled data. LLMs and MLLMs are then used to interpret the resulting clusters and generate human-readable, context-aware descriptions of emotions. The framework evaluates three approaches: audio-only, text-only, and hybrid, combining acoustic and linguistic information.

</div>

## Setup

### Install Dependencies

> [!TIP]
> 💡 We recommend using uv for a faster and easier setup. Install it from the [official documentation](https://docs.astral.sh/uv/).

Install the project dependencies using uv:

```bash
uv sync
source .venv/bin/activate
```

Alternatively, if you prefer pip, run the following commands from the directory containing `pyproject.toml`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install .
```

### LLM and MLLM

To run the pipeline end-to-end, Ollama is required, as LLMs are accessed via API calls through Ollama. Download Ollama from [here](https://ollama.com/download), then run the following command to download the required model:

```bash
ollama pull gemma3:12b-it-q4_K_M
```

The MLLM (Qwen/Qwen2.5-Omni-7B) is loaded using the Transformers library as per [their repository](https://huggingface.co/Qwen/Qwen2.5-Omni-7B). We recommend downloading the model before running the pipeline:

```bash
hf download Qwen/Qwen2.5-Omni-7B
```

> [!IMPORTANT]
> 📝 If you are not using the Hugging Face library version specified in uv.lock, you may need to run `huggingface-cli download Qwen/Qwen2.5-Omni-7B` instead.

## Wav2Vec2 Fine Tuning

### Datasets

If you would like to fine-tune the Wav2Vec2 model from scratch, follow these steps:

1. Set `HF_TOKEN` in the .env file, and both `KAGGLE_USERNAME` and `KAGGLE_KEY` in the `download_data_model.py` script to download both datasets from Kaggle, where they are hosted.
2. Download the jonatasgrosman/wav2vec2-large-xlsr-53-italian checkpoint from Hugging Face.
3. Run the provided `download_data_model.py` script to download the EMOVO and Emozionalmente datasets.

### Training

Once all the above steps have been completed successfully, start training using the `default` configuration and the `wav2vec2_trainer.py` script:

```bash
uv run -m src.training.wav2vec2_trainer --data-dir data/ --output-dir output/
```

> [!TIP]
> To use a different configuration, modify the `train_config.yaml` file accordingly.

### Fine-Tuned Wav2Vec2 Weights

> [!IMPORTANT]
> 📝 If you are not using the Hugging Face library version specified in uv.lock, you may need to run `huggingface-cli download justivanr/wav2vec2-it-emovonalmente-emotion` instead.

You can download the fine-tuned Wav2Vec2 model weights used in our study directly from [HuggingFace](https://huggingface.co/justivanr/wav2vec2-it-emovonalmente-emotion) or by using the CLI:

```bash
hf download justivanr/wav2vec2-it-emovonalmente-emotion --local_dir model
```

> [!NOTE]
> Depending on where you download the model weights, you may need to update the model paths in the configuration files under (`speech-emotion-clustering`).

## End-to-End Pipeline Usage

### Configurations

In the `configs` folder we provide 5 different yaml files, each of which is used for a different purpose:

- **train_config**: configurations for Wav2Vec2 fine-tuning, covering datasets, augmentation, model architecture, preprocessing, training, and evaluation.
- **llm_config**: configurations for LLM- and MLLM-based emotion analysis, including models, prompts, segment selection, and evaluation metrics.
- **pipeline_config**: configurations for orchestrating the full workflow, from audio/video segmentation and dataset creation to training, clustering, and emotion analysis.
- **clustering_config**: configurations for optimizing clustering algorithms on Wav2Vec2 embeddings, including UMAP, algorithm parameters, and evaluation settings.
- **topic_modeling_config**: configurations for conversation topic modeling, covering preprocessing, embeddings, clustering, topic extraction, and optional web search.

### Audio Analysis

Each pipeline step has its own Python script in the corresponding subfolder of `src` (e.g., analysis, clustering, and segmentation). However, we recommend using the `main.py` script in the `core` folder, which runs the five main steps—segmentation, feature extraction, post-processing, clustering, and LLM-based analysis—as well as the optional topic-focused analysis, which can be enabled through command-line arguments.

Below are some examples of how to use `main.py`:

```bash
# Basic analysis:
uv run -m src.core.main --input-audio audio.wav --output-csv results.csv --model-path /path/to/wav2vec2/model

# Specify LLM analysis methods
uv run -m src.core.main --input-audio audio.wav --output-csv results.csv --model-path /path/to/wav2vec2/model --llm-methods text_only text_audio

# Run topic modeling filtering
uv run -m src.core.main --input-audio audio.wav --output-csv results.csv --model-path /path/to/wav2vec2/model --enable-topic-filtering --topic-search-keywords family
```

# Citations

If you found this repository useful, please consider citing:

```bibtex
@article{manco2026unsupervised,
  title={Unsupervised emotion pattern discovery in long-form speech via acoustic clustering and language model interpretation},
  author={Manco, Francesco and Rinaldi, Ivan and Anglani, Roberto and Lella, Eufemia and Castellano, Giovanna and Vessio, Gennaro},
  journal={Multimedia Tools and Applications},
  volume={85},
  number={12},
  pages={869},
  year={2026},
  publisher={Springer}
}
```

If you are using our model weights, also consider citing the EMOVO and Emozionalmente datasets papers:

```bibtex
@inproceedings{costantini2014emovo,
  title={EMOVO corpus: an Italian emotional speech database},
  author={Costantini, Giovanni and Iaderola, Iacopo and Paoloni, Andrea and Todisco, Massimiliano and others},
  booktitle={Proceedings of the ninth international conference on language resources and evaluation (LREC'14)},
  pages={3501--3504},
  year={2014},
  organization={European Language Resources Association (ELRA)}
}
```

```bibtex
@article{catania2025emozionalmente,
  title={Emozionalmente: A crowdsourced corpus of simulated emotional speech in italian},
  author={Catania, Fabio and Wilke, Jordan W and Garzotto, Franca},
  journal={IEEE Transactions on Audio, Speech and Language Processing},
  volume={33},
  pages={1142--1155},
  year={2025},
  publisher={IEEE}
}
```
