import yaml
import torch
import librosa
import numpy as np
from tqdm import tqdm
from pathlib import Path
from torch.utils.data import Dataset, DataLoader


CLUSTERING_METHODS_SPECS = {
    'kmeans': {
        'prefix': 'kmeans',
        'params': ['n_clusters', 'init', 'random_state']
    },
    'spectral': {
        'prefix': 'spectral',
        'params': ['n_clusters', 'affinity', 'n_neighbors', 'assign_labels', 'random_state']
    },
    'agglomerative': {
        'prefix': 'agg',
        'params': ['n_clusters', 'linkage']
    }
}


def load_config(config_path=None):
    """Load configuration from YAML file"""
    if config_path is None:
        # Use relative path from script location
        script_dir = Path(__file__).parent.parent.parent
        config_path = script_dir / "configs" / "clustering_config.yaml"

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


class UnlabeledSpeechDataset(Dataset):
    """Dataset class for audio files used in clustering"""
    def __init__(self, dataframe, processor, audio_column='segment_file', max_length=32000):
        self.dataframe = dataframe
        self.processor = processor
        self.audio_column = audio_column
        self.max_length = max_length

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        audio_file = self.dataframe.iloc[idx][self.audio_column]
        
        speech, sr = librosa.load(audio_file, sr=16000)
        speech = librosa.util.normalize(speech)
        
        if len(speech) > self.max_length:
            speech = speech[:self.max_length]
        else:
            speech = np.pad(speech, (0, self.max_length - len(speech)), 'constant')

        inputs = self.processor(
            speech,
            sampling_rate=16000,
            return_tensors="pt",
            padding='max_length',
            max_length=self.max_length,
            truncation=True
        )
        
        return {
            "input_values": inputs.input_values[0],
            "attention_mask": inputs.attention_mask[0]
        }


def extract_embeddings(model, dataset):
    """Extract embeddings using Wav2Vec2 model """
    dataloader = DataLoader(dataset, batch_size=16)
    embeddings = []
    
    model.eval()
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting embeddings..."):
            inputs = batch["input_values"].to(model.device)
            outputs = model.wav2vec2(inputs)
            hidden_states = outputs.last_hidden_state
            pooled = hidden_states.mean(dim=1)  # Temporal pooling
            embeddings.append(pooled.cpu().numpy())
    
    return np.concatenate(embeddings)