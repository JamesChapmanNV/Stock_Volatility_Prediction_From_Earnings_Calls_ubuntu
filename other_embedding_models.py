from __future__ import annotations

import pandas as pd
import numpy as np
from tqdm import tqdm
import ast

from configs import cfg, OriginalDatasetConfig, MAECDatasetConfig

"""
This module requires using the environment:  volatility_env_pytorch
This module contains functions to run various embedding models on the earnings call data.

Text 
- [SentenceTransformer](https://www.sbert.net/) from hugging face is used with the following models.
    - [finance-embeddings-investopedia](https://huggingface.co/FinLang/finance-embeddings-investopedia)
    - [bge-base-financial-matryoshka](https://huggingface.co/philschmid/bge-base-financial-matryoshka)
- (Glove 300) [Glove Download](https://nlp.stanford.edu/projects/glove/)

Audio
- (Praat) [Parselmouth](https://parselmouth.readthedocs.io/en/stable/)
"""

def run_automodel_embedding(dataset: str, model_name: str) -> None:
    import torch
    from transformers import AutoTokenizer, AutoModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dataset == "original":
        datacfg = OriginalDatasetConfig()
    elif dataset == "maec":
        datacfg = MAECDatasetConfig()
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    print(f"Running {model_name}: {dataset} TEXT files...")
    # Load sentence transformer model
    if model_name == "BAAI":
        model = AutoModel.from_pretrained("BAAI/bge-base-en-v1.5").to(device)
        tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5")
        save_path = datacfg.BAAI_EMBEDDINGS_CSV
    else:
        raise ValueError(f"Unknown model_name: {model_name}")
    # helper
    def mean_pool(last_hidden, attn_mask):
        last_hidden = last_hidden.masked_fill(~attn_mask[..., None].bool(), 0.0)
        return last_hidden.sum(1) / attn_mask.sum(1)[..., None]
    # Process each meeting
    rows_meta = []
    rows_emb = []
    metadata_df = pd.read_csv(datacfg.METADATA_CSV)
    for row in tqdm(metadata_df.itertuples(index=False), total=len(metadata_df)):
        company_or_ticker = getattr(row, datacfg.UNIQUE_COL)
        date = row.Date
        text_file = row.text_file
        with open(text_file, 'r', encoding='utf-8', errors='replace') as file:
            lines = [line.strip() for line in file if line.strip()]
        # Batch
        model.eval()
        batch_size = 32
        embeddings_list = []
        for i in range(0, len(lines), batch_size):
            chunk = lines[i:i + batch_size]

            # Check for sequences over 512 tokens and print a warning
            for idx, text in enumerate(chunk):
                token_count = len(tokenizer.tokenize(text))
                if token_count > 512:
                    print(f"[WARNING] Sentence {i+idx+1} has {token_count} tokens (>512). It will be truncated.")

            inputs = tokenizer(
                chunk,
                padding=True,
                truncation=True,      # still truncates automatically
                max_length=512,
                return_tensors="pt"
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}  # move inputs to device

            with torch.no_grad():
                out = model(**inputs)
            emb = mean_pool(out.last_hidden_state, inputs["attention_mask"])  # (B, 768)
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            embeddings_list.append(emb.detach().cpu())

            embeddings = torch.cat(embeddings_list, dim=0).numpy()
        # Append metadata and embeddings separately
        for sentence_num, embedding in enumerate(embeddings, start=1):
            rows_meta.append((company_or_ticker, date, sentence_num))
            rows_emb.append(embedding)
    # Save results
    emb_cols = [f"text_emb_{i}" for i in range(cfg.EMBEDDING_DIMENSIONS)]
    meta_df = pd.DataFrame(rows_meta, columns=[datacfg.UNIQUE_COL, "Date", "Sentence_num"])
    emb_df = pd.DataFrame(rows_emb, columns=emb_cols)
    text_emb_df = pd.concat([meta_df, emb_df], axis=1)
    text_emb_df.to_csv(save_path, index=False)


def run_sentence_transformer_embedding_model(dataset: str, model_name: str) -> None:
    import torch
    from sentence_transformers import SentenceTransformer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dataset == "original":
        datacfg = OriginalDatasetConfig()
    elif dataset == "maec":
        datacfg = MAECDatasetConfig()
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    print(f"Running {model_name}: {dataset} TEXT files...")
    # Load sentence transformer model
    if model_name == "bge_base":
        model = SentenceTransformer("philschmid/bge-base-financial-matryoshka", device=device)
        save_path = datacfg.BGE_BASE_EMBEDDINGS_CSV
    elif model_name == "investopedia":
        model = SentenceTransformer("FinLang/finance-embeddings-investopedia", device=device)
        save_path = datacfg.INVESTOPEDIA_EMBEDDINGS_CSV
    else:
        raise ValueError(f"Unknown model_name: {model_name}")
    # Process each meeting
    rows_meta = []
    rows_emb = []
    metadata_df = pd.read_csv(datacfg.METADATA_CSV)
    for row in tqdm(metadata_df.itertuples(index=False), total=len(metadata_df)):
        company_or_ticker = getattr(row, datacfg.UNIQUE_COL)
        date = row.Date
        text_file = row.text_file
        with open(text_file, 'r', encoding='utf-8', errors='replace') as file:
            lines = [line.strip() for line in file if line.strip()]
        # Batch
        embeddings = model.encode(lines, batch_size=32, show_progress_bar=False)
        # Append metadata and embeddings separately
        for sentence_num, embedding in enumerate(embeddings, start=1):
            rows_meta.append((company_or_ticker, date, sentence_num))
            rows_emb.append(embedding)
    # Save results
    emb_cols = [f"text_emb_{i}" for i in range(cfg.EMBEDDING_DIMENSIONS)]
    meta_df = pd.DataFrame(rows_meta, columns=[datacfg.UNIQUE_COL, "Date", "Sentence_num"])
    emb_df = pd.DataFrame(rows_emb, columns=emb_cols)
    text_emb_df = pd.concat([meta_df, emb_df], axis=1)
    text_emb_df.to_csv(save_path, index=False)


def run_glove_embedding_model(dataset: str) -> None:
    import re
    if dataset == "original":
        datacfg = OriginalDatasetConfig()
    elif dataset == "maec":
        datacfg = MAECDatasetConfig()
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    print(f"Running GLOVE: {dataset} TEXT files...")
    glove_model = {} # Load GloVe model
    with open(cfg.GLOVE_FILE_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.split()
            word = parts[0]
            vector = np.array(parts[1:], dtype='float32')
            glove_model[word] = vector
    print(f"Loaded {len(glove_model)} words from GloVe.")

    contractions = {
        "i'll": "i will", "can't": "cannot", "won't": "will not",
        "i'm": "i am", "he's": "he is", "she's": "she is",
        "they're": "they are", "it's": "it is", "let's": "let us",
        "don't": "do not", "didn't": "did not", "doesn't": "does not",
        "you're": "you are", "we're": "we are", "they've": "they have",
        "there's": "there is", "who's": "who is", "what's": "what is",
        "i'd": "i would", "he'd": "he would", "she'd": "she would",
        "they'd": "they would", "we'd": "we would", "you'd": "you would",
        "i've": "i have", "we've": "we have", "you've": "you have",
        "shouldn't": "should not", "wouldn't": "would not", "couldn't": "could not",
        "isn't": "is not", "aren't": "are not", "wasn't": "was not",
        "weren't": "were not", "hasn't": "has not", "haven't": "have not",
        "hadn't": "had not", "mustn't": "must not", "mightn't": "might not",
        "needn't": "need not", "shan't": "shall not", "would've": "would have",
        "should've": "should have", "could've": "could have", "might've": "might have",
        "must've": "must have", "let's": "let us", "he'll": "he will",
        "she'll": "she will", "they'll": "they will", "we'll": "we will",
        "you'll": "you will", "that'll": "that will", "there'll": "there will",
        "it'll": "it will", "who'll": "who will", "how's": "how is",
        "why's": "why is", "where's": "where is", "when's": "when is",
        "ain't": "is not", "couldn't've": "could not have", "shouldn't've": "should not have",
        "wouldn't've": "would not have", "oughtn't": "ought not", "she'd've": "she would have",
        "he'd've": "he would have", "they'd've": "they would have", "we'd've": "we would have",
        "you'd've": "you would have", "i'd've": "i would have", "it'd've": "it would have",
        "y'all": "you all", "how'd": "how did", "what'd": "what did",
        "who'd": "who did", "where'd": "where did", "when'd": "when did",
        "why'd": "why did", "how'll": "how will", "what'll": "what will",
        "who'll": "who will", "where'll": "where will", "when'll": "when will",
        "why'll": "why will"
    }

    # Returns 300 dimensional vector (averaged word vectors)
    def get_glove(sentence):
        sentence = sentence.lower()
        for contraction, full_form in contractions.items():
            sentence = sentence.replace(contraction, full_form)
        sentence = re.sub(r'[^a-z0-9\s]', ' ', sentence)
        words = sentence.split()
        word_embeddings = []
        for word in words:
            if word in glove_model:
                word_embeddings.append(glove_model[word])
        if not word_embeddings:
            return np.zeros(300)  # Return zero vector if no words match
        return np.mean(word_embeddings, axis=0)

    # Process each meeting
    rows = []
    metadata_df = pd.read_csv(datacfg.METADATA_CSV)
    for row in tqdm(metadata_df.itertuples(index=False), total=len(metadata_df)):
        company_or_ticker = getattr(row, datacfg.UNIQUE_COL)
        date = row.Date
        text_file = row.text_file
        with open(text_file, 'r', encoding='utf-8', errors='replace') as file:
            for sentence_num, line in enumerate(file, start=1):
                sentence_embedding = get_glove(line.strip())
                rows.append([company_or_ticker, date, sentence_num, *sentence_embedding.flatten()])
    # Save 
    emb_cols = [f"text_emb_{i}" for i in range(300)]
    text_emb_df = pd.DataFrame(rows, columns=[datacfg.UNIQUE_COL, "Date", "Sentence_num"] + emb_cols)
    text_emb_df.to_csv(datacfg.GLOVE_TEXT_EMBEDDINGS_CSV, index=False)


def get_praat(path):
    import parselmouth
    import re
    sound = parselmouth.Sound(path)
    pitch = sound.to_pitch()
    pulses = parselmouth.praat.call([sound, pitch], "To PointProcess (cc)")
    voice_report_str = parselmouth.praat.call([sound, pitch, pulses], "Voice report", 0.0, 0.0, 75, 600, 1.3, 1.6, 0.03, 0.45)

    audio_length = sound.get_total_duration()
    try:
        intensity = sound.to_intensity()
        # if intensity.values.size > 0:
        mean_intensity = intensity.values.mean()
        min_intensity = intensity.values.min()
        max_intensity = intensity.values.max()
        # else:
        #     mean_intensity = np.nan
        #     min_intensity = np.nan
        #     max_intensity = np.nan
    except: 
        mean_intensity = np.nan
        min_intensity = np.nan
        max_intensity = np.nan
        audio_length = np.nan

    mean_pitch = re.search(r'Mean pitch: ([\d.]+|--undefined--)', voice_report_str).group(1)
    stdev_pitch = re.search(r'Standard deviation: ([\d.]+|--undefined--)', voice_report_str).group(1)
    min_pitch = re.search(r'Minimum pitch: ([\d.]+|--undefined--)', voice_report_str).group(1)
    max_pitch = re.search(r'Maximum pitch: ([\d.]+|--undefined--)', voice_report_str).group(1)
    num_pulses = re.search(r'Number of pulses: (\d+|--undefined--)', voice_report_str).group(1)
    num_periods = re.search(r'Number of periods: (\d+|--undefined--)', voice_report_str).group(1)
    mean_period = re.search(r'Mean period: ([\d.E+-]+|--undefined--)', voice_report_str).group(1)
    stdev_period = re.search(r'Standard deviation of period: ([\d.E+-]+|--undefined--)', voice_report_str).group(1)
    fraction_unvoiced = re.search(r'Fraction of locally unvoiced frames: ([\d.]+|--undefined--)%?', voice_report_str).group(1)
    num_voice_breaks = re.search(r'Number of voice breaks: (\d+|--undefined--)', voice_report_str).group(1)
    degree_of_voice_breaks = re.search(r'Degree of voice breaks: ([\d.]+|--undefined--)', voice_report_str).group(1)
    jitter_local = re.search(r'Jitter \(local\): ([\d.]+|--undefined--)%?', voice_report_str).group(1)
    jitter_local_abs = re.search(r'Jitter \(local, absolute\): ([\d.E+-]+|--undefined--)', voice_report_str).group(1)
    jitter_rap = re.search(r'Jitter \(rap\): ([\d.]+|--undefined--)%?', voice_report_str).group(1)
    jitter_ppq5 = re.search(r'Jitter \(ppq5\): ([\d.]+|--undefined--)%?', voice_report_str).group(1)
    jitter_ddp = re.search(r'Jitter \(ddp\): ([\d.]+|--undefined--)%?', voice_report_str).group(1)
    shimmer_local = re.search(r'Shimmer \(local\): ([\d.]+|--undefined--)%?', voice_report_str).group(1)
    shimmer_local_dB = re.search(r'Shimmer \(local, dB\): ([\d.]+|--undefined--) dB', voice_report_str).group(1)
    shimmer_apq3 = re.search(r'Shimmer \(apq3\): ([\d.]+|--undefined--)%?', voice_report_str).group(1)
    shimmer_apq5 = re.search(r'Shimmer \(apq5\): ([\d.]+|--undefined--)%?', voice_report_str).group(1)
    shimmer_apq11 = re.search(r'Shimmer \(apq11\): ([\d.]+|--undefined--)', voice_report_str).group(1)
    shimmer_dda = re.search(r'Shimmer \(dda\): ([\d.]+|--undefined--)%?', voice_report_str).group(1)
    autocorrelation = re.search(r'Mean autocorrelation: ([\d.]+|--undefined--)', voice_report_str).group(1)
    nhr = re.search(r'Mean noise-to-harmonics ratio: ([\d.]+|--undefined--)', voice_report_str).group(1)
    try:
        hnr = re.search(r'Mean harmonics-to-noise ratio: ([\d.]+|--undefined--) dB', voice_report_str).group(1)
    except: 
        hnr = np.nan

    # 27 audio features
    features = [
                mean_pitch,
                stdev_pitch,
                min_pitch,
                max_pitch,
                num_pulses,
                num_periods,
                mean_period,
                mean_intensity,
                min_intensity,
                max_intensity,
                stdev_period,
                fraction_unvoiced,
                num_voice_breaks,
                degree_of_voice_breaks,
                jitter_local,
                jitter_local_abs,
                jitter_rap,
                jitter_ppq5,
                jitter_ddp,
                shimmer_local,
                shimmer_local_dB,
                shimmer_apq3,
                shimmer_apq5,
                shimmer_dda,
                autocorrelation,
                nhr,
                hnr,
    ]
    return features


def run_praat_embedding_model(dataset: str) -> None:
    if dataset == "original":
        datacfg = OriginalDatasetConfig()
    elif dataset == "maec":
        datacfg = MAECDatasetConfig()
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    print(f"Running PRAAT: {dataset} dataset AUDIO files...")
    emb_cols = [ # 27 columns for each audio feature
        'Mean pitch', 'Standard deviation', 'Minimum pitch', 'Maximum pitch',
        'Number of pulses', 'Number of periods', 'Mean period', 'Mean intensity',
        'Minimum intensity', 'Maximum intensity', 'Standard deviation of period',
        'Fraction of unvoiced', 'Number of voice breaks', 'Degree of voice breaks',
        'Jitter local', 'Jitter local absolute', 'Jitter rap', 'Jitter ppq5',
        'Jitter ddp', 'Shimmer local', 'Shimmer local dB', 'Shimmer apq3',
        'Shimmer apq5', 'Shimmer dda', 'Mean autocorrelation',
        'Mean NHR', 'Mean HNR'
    ]   
    # Each row in metadata_df has a list of audio paths (MP3 files) for each sentence
    metadata_df = pd.read_csv(datacfg.METADATA_CSV)
    metadata_df["audio_path_list"] = metadata_df["audio_path_list"].apply(lambda s: ast.literal_eval(s) if isinstance(s, str) else s)
    all_embedding_rows = []
    for meeting_idx, row in enumerate(tqdm(metadata_df.itertuples(index=False), total=len(metadata_df))):
        company_or_ticker = getattr(row, datacfg.UNIQUE_COL)
        date              = row.Date
        paths             = row.audio_path_list # each row has list of paths
        for sentence_num, path in enumerate(paths, start=1): # each sentence
            features = get_praat(path)
            all_embedding_rows.append([company_or_ticker, date, sentence_num] + features)
    audio_emb_df = pd.DataFrame(all_embedding_rows, columns=[datacfg.UNIQUE_COL, "Date", "Sentence_num"] + emb_cols)
    audio_emb_df.replace(['--undefined--', '--undefined-', '--undefined-- ',  '--'], np.nan, inplace=True)
    for col in emb_cols: # Impute the missing values with median of the column
        audio_emb_df[col] = pd.to_numeric(audio_emb_df[col]) #, errors='coerce')
        audio_emb_df[col] = audio_emb_df[col].fillna(audio_emb_df[col].median())
    audio_emb_df[emb_cols] = audio_emb_df[emb_cols].astype(np.float64)
    #audio_emb_df["Date"] = pd.to_numeric(audio_emb_df["Date"], errors='coerce').astype('Int64')
    # Save results
    audio_emb_df.to_csv(datacfg.PRAAT_EMBEDDINGS_CSV, index=False)


