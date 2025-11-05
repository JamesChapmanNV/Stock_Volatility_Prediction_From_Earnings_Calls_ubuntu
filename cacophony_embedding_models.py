from __future__ import annotations

import gc
import ast
import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path
tqdm.pandas()  

from configs import cfg, OriginalDatasetConfig, MAECDatasetConfig

"""
Uses code from Cacophony repository https://github.com/gzhu06/Cacophony
 - Code was adapted and is found in directory named 'Fork_Cacophony'

Runs 2 pre-trained models
 - AudioMAE for audio embeddings
 - Cacophony for audio and text embeddings
"""

###############################################################################
# AudioMAE 
#################################################################################

def run_audiomae_model(dataset: str) -> None:
    """ """
    from Fork_Cacophony.heareval.embeddings.audio_embedding.audiomae_embeddings import Embedding

    # dataset specific (original or maec)
    if dataset == "original":
        print("Running AudioMAE: original dataset MP3 files...")
        datacfg = OriginalDatasetConfig()
    elif dataset == "maec":
        print("Running AudioMAE: MAEC dataset MP3 files...")
        datacfg = MAECDatasetConfig()
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    # Initialize model
    embedding_model = Embedding(cfg.AUDIO_MAE_CKPT) 
    save_path       = datacfg.AUDIOMAE_EMBEDDINGS_CSV
    prefix          = save_path.with_suffix("") # File name without extension

    # 768 columns- one for each embedding value
    emb_cols = [f"audio_emb_{i}" for i in range(cfg.EMBEDDING_DIMENSIONS)]

    # Each row in metadata_df has a list of audio paths (MP3 files) for each sentence
    metadata_df  = pd.read_csv(datacfg.METADATA_CSV)
    num_meetings = metadata_df.shape[0]
    metadata_df["audio_path_list"] = metadata_df["audio_path_list"].apply(lambda s: ast.literal_eval(s) if isinstance(s, str) else s)
    for meeting_idx, row in enumerate(tqdm(metadata_df.itertuples(index=False), total=num_meetings)):
        ###############################################################
        # My kernel kept crashing !!!!!!!
        # Each meeting embeddings are saved to a separate CSV file
        #  -> skip successfully saved meetings (be aware of partially saved CSV files, redo 1–2 meetings)
        if meeting_idx < 488:  # 3061: Hard-Coded
            continue
        ###############################################################
        company_or_ticker = getattr(row, datacfg.UNIQUE_COL)
        date              = row.Date
        paths             = row.audio_path_list # each row has list of paths
        meeting_rows      = []
        for sentence_num, path in enumerate(paths, start=1): # each sentence
            emb = embedding_model.get_embedding_as_numpy([path]).astype(np.float32).flatten()  # shape (768,)
            meeting_rows.append([company_or_ticker, date, sentence_num, *emb])
        # flush for memory
        # Save each meeting embeddings to a separate CSV file
        meeting_df = pd.DataFrame(meeting_rows, columns=[datacfg.UNIQUE_COL, "Date", "Sentence_num", *emb_cols],)
        meeting_df.to_csv(f"{prefix}_{company_or_ticker}_{date}.csv", index=False)
        gc.collect()

    # Save all embeddings to a single CSV
    audiomae_dfs = []
    for row in tqdm(metadata_df.itertuples(index=False), total=num_meetings): # Each meeting
        company_or_ticker   = getattr(row, datacfg.UNIQUE_COL)
        date                = row.Date
        meeting_df          = pd.read_csv(f"{prefix}_{company_or_ticker}_{date}.csv")
        audiomae_dfs.append(meeting_df)
    # SAVE
    audiomae_embeddings = pd.concat(audiomae_dfs, ignore_index=True)
    audiomae_embeddings.to_csv(save_path, index=False)
    return # audiomae_embeddings



###############################################################################
# Cacophony
#################################################################################

def run_cacophony_model(dataset: str) -> None:
    """ """
    from Fork_Cacophony.dataset_processors import MAECSoundProcessor, OriginalSoundProcessor
    from Fork_Cacophony.src.caco.dataset import DatasetConfig
    from Fork_Cacophony.eval_caco import get_text_audio_cacophony_embeddings
    from configs import cfg

    # dataset specific (original or maec)
    if dataset == "original":
        datacfg       = OriginalDatasetConfig()
        dataprocessor = OriginalSoundProcessor()
    elif dataset == "maec":
        datacfg       = MAECDatasetConfig()
        dataprocessor = MAECSoundProcessor()
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    print(f"Processing Cacophony embeddings: {dataset} dataset...")
    metadata_df   = pd.read_csv(datacfg.METADATA_CSV)
    unique_col    = datacfg.UNIQUE_COL
    num_meetings  = metadata_df.shape[0]
    # config needed for Cacophony
    CommondataConfig = DatasetConfig(
                        batch_size=1,
                        patches_seq_len=496, # [496, 500, 1500]?
                        time_patch_size=16,
                        freq_patch_size=16,
                        max_text_len=100,
                        synthetic_prob=0.8
                    )
    """
    filepaths (list of lists -- Path of each sentence's audio file) 
        -> Shape: (num_meetings, num_sentences)
    descriptions (list of lists -- Text of each sentence)
        -> Shape: (num_meetings, num_sentences)
    """
    filepaths, descriptions, _ = dataprocessor.get_filepaths_and_descriptions(current_split='')
    for meeting_idx in tqdm(range(len(filepaths))):
        ###############################################################
        # My kernel kept crashing !!!!!!!
        # Each meeting embeddings are saved to a separate CSV file
        #  -> skip successfully saved meetings (be aware of partially saved CSV files, redo 1–2 meetings)
        if meeting_idx < 0:  # 682: Hard-Coded
            continue
        ###############################################################
        meeting_audio_filepaths = filepaths[meeting_idx]
        meeting_text_sentences  = descriptions[meeting_idx]
        company_or_ticker       = metadata_df.loc[meeting_idx, unique_col] 
        date                    = metadata_df.loc[meeting_idx, "Date"]
        text_embeddings, audio_embeddings = get_text_audio_cacophony_embeddings(dataprocessor, 
                                                                                CommondataConfig, 
                                                                                meeting_audio_filepaths, 
                                                                                meeting_text_sentences)
        # Save each meeting embeddings to a separate CSV file
        save_meeting_cacophony_embeddings(dataset, text_embeddings, audio_embeddings, company_or_ticker, date)

    # Save all embeddings to a single CSV
    # Text
    text_prefix  = datacfg.CACO_TEXT_EMBEDDINGS_CSV.with_suffix("") # File name without extension
    text_dfs = []
    # Audio
    audio_prefix = datacfg.CACO_AUDIO_EMBEDDINGS_CSV.with_suffix("") # File name without extension
    audio_dfs = []
    caco_meta = []
    for row in tqdm(metadata_df.itertuples(index=False), total=num_meetings): # Each meeting
        company_or_ticker = getattr(row, unique_col)
        date              = row.Date
        # Text & Audio
        meeting_text_df = pd.read_csv(f"{text_prefix}_{company_or_ticker}_{date}.csv")
        meeting_audio_df = pd.read_csv(f"{audio_prefix}_{company_or_ticker}_{date}.csv")
        text_dfs.append(meeting_text_df)
        audio_dfs.append(meeting_audio_df)

        caco_meta.append((company_or_ticker, date))
    # SAVE
    # Text
    text_cols    = [f"text_emb_{i}"  for i in range(cfg.EMBEDDING_DIMENSIONS)]
    all_text_embeddings = pd.concat(text_dfs, ignore_index=True)
    all_text_embeddings.to_csv(datacfg.CACO_TEXT_EMBEDDINGS_CSV, index=False)
    # Audio
    audio_cols   = [f"audio_emb_{i}" for i in range(cfg.EMBEDDING_DIMENSIONS)]
    all_audio_embeddings = pd.concat(audio_dfs, ignore_index=True)
    all_audio_embeddings.to_csv(datacfg.CACO_AUDIO_EMBEDDINGS_CSV, index=False)
    return #all_text_embeddings, all_audio_embeddings


def save_meeting_cacophony_embeddings(
          dataset,
          text_embeddings,  # lists of lists
          audio_embeddings, # lists of lists
          company_or_ticker, 
          date
    ) -> None:
    """
    SAVE AUDIO AND TEXT EMBEDDINGS TO CSV
    """
    eps = 1e-8
    # dataset specific (original or maec)
    if dataset == "original":
        datacfg = OriginalDatasetConfig()
    elif dataset == "maec":
        datacfg = MAECDatasetConfig()
    # Collect embeddings
    rows_audio = []
    rows_text  = []
    audio_zero_count = 0
    text_zero_count = 0
    for Sentence_num, (t_vec, a_vec) in enumerate(zip(text_embeddings, audio_embeddings), start=1):
        t_vec = np.asarray(t_vec).squeeze().astype(np.float32)
        a_vec = np.asarray(a_vec).squeeze().astype(np.float32)
        rows_text.append([company_or_ticker, date, Sentence_num, *t_vec])
        rows_audio.append([company_or_ticker, date, Sentence_num, *a_vec])
        # Check if any sentences are all-zero
        if np.all(np.abs(a_vec) <= eps): audio_zero_count += 1
        if np.all(np.abs(t_vec) <= eps): text_zero_count += 1
    if audio_zero_count > 0 or text_zero_count > 0:
        print(f"[{company_or_ticker} | {date}] all-zero sentences -> "f"AUDIO: {audio_zero_count} | TEXT: {text_zero_count}")
    # Save TEXT embeddings
    text_cols   = [f"text_emb_{i}"  for i in range(cfg.EMBEDDING_DIMENSIONS)]
    text_prefix = datacfg.CACO_TEXT_EMBEDDINGS_CSV.with_suffix("") # File name without extension
    text_emb_df = pd.DataFrame(rows_text, columns=[datacfg.UNIQUE_COL, "Date", "Sentence_num", *text_cols])
    text_emb_df.to_csv(f"{text_prefix}_{company_or_ticker}_{date}.csv", index=False)
    # Save AUDIO embeddings
    audio_cols   = [f"audio_emb_{i}" for i in range(cfg.EMBEDDING_DIMENSIONS)]
    audio_prefix = datacfg.CACO_AUDIO_EMBEDDINGS_CSV.with_suffix("") # File name without extension
    audio_emb_df = pd.DataFrame(rows_audio, columns=[datacfg.UNIQUE_COL, "Date", "Sentence_num", *audio_cols])
    audio_emb_df.to_csv(f"{audio_prefix}_{company_or_ticker}_{date}.csv", index=False)
    return #text_emb_df, audio_emb_df



