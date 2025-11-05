from __future__ import annotations

from typing import List, Tuple
from time import perf_counter
from pathlib import Path
from datetime import datetime
from mutagen.mp3 import MP3
from collections import Counter
# import jax
# import tensorflow as tf
import ast, gc, math, pyarrow
import pandas as pd
import numpy as np
from tqdm import tqdm
tqdm.pandas()  

from configs import cfg, OriginalDatasetConfig, MAECDatasetConfig
from training_utils import load_split

"""
Handles Original and MAEC datasets.
"""

# helper functions
def to_list(val):
    if isinstance(val, list):
        return val
    if pd.isna(val):
        return []
    return ast.literal_eval(val)

def roll_up(series):
    agg = Counter()
    _ = series.apply(agg.update)
    return agg

###############################################################################
# ORIGINAL DATASET
#################################################################################

def load_original_data_index() -> pd.DataFrame:
    # Loop through the directory, each folder represents an earnings conference call
    # the folders are named as "CompanyName_Date".
    datacfg = OriginalDatasetConfig()
    rows = []
    for p in Path(datacfg.DATASET_DIR).iterdir():
        if p.is_dir():
            company_name, date_str = p.name.rsplit('_', 1)
            date_str = date_str.split('.')[0]
            date = datetime.strptime(date_str, "%Y%m%d").strftime("%Y-%m-%d")
            row = {
                "Company": company_name,
                "Date": date,
            }
            rows.append(row)
    df = pd.DataFrame(rows)
    # Special file with hand-picked ticker symbols
    ticker_df = pd.read_csv(cfg.TICKER_CSV)
    return df.merge(ticker_df, on="Company", how="left")

###############################################################################
# MAEC DATASET
#################################################################################

def load_maec_data_index() -> pd.DataFrame:
    # Loop through the directory, each folder represents an earnings conference call 
    # the folders are named as "Date_Ticker".
    datacfg = MAECDatasetConfig()
    rows = []
    for p in Path(datacfg.DATASET_DIR).iterdir():
        if p.is_dir():
            date_str, ticker = p.name.rsplit('_', 1)
            date_str = date_str.split('.')[0]
            date = datetime.strptime(date_str, "%Y%m%d").strftime("%Y-%m-%d")
            row = {
                    "Ticker": ticker,
                    "Date": date,
            }
            rows.append(row)
    return pd.DataFrame(rows)

###############################################################################
# METADATA
#################################################################################

def gather_metadata_each_row(
    row: pd.Series,
    root: str | Path,
    dataset: str,
):
    # Inspect one meeting folder at a tim
    date_iso = row["Date"]
    date = date_iso.replace("-", "")
    # Original/MAEC provide different data structure
    if dataset.lower() == 'original':
        datacfg     = OriginalDatasetConfig()
        meeting_dir = Path(root) / f"{row['Company']}_{date}"
        audio_dir   = meeting_dir / "CEO"
        audio_paths = sorted(audio_dir.glob("*.mp3"))
    elif dataset.lower() == 'maec':
        datacfg     = MAECDatasetConfig()
        meeting_dir = Path(root) / f"{date}_{row['Ticker']}"
        audio_paths = sorted(meeting_dir.glob("*.mp3"))
    else:
        raise ValueError("dataset must be 'original' or 'maec'")
    # TEXT
    text_file = meeting_dir / datacfg.TEXT_FILE_NAME
    text_count = 0
    if text_file.exists():
        with text_file.open(encoding="utf-8", errors="replace") as fh:
            text_count = sum(1 for _ in fh)
    # AUDIO
    audio_count        = len(audio_paths)
    longest_seconds    = 0.0
    longest_audio_path = None
    sr_counter: dict[int, int] = {}
    # Open each audio file, gather metadata
    for ap in audio_paths:
        info = MP3(ap).info
        if info.length > longest_seconds:
            longest_seconds = info.length
            longest_audio_path = str(ap)
        sr = info.sample_rate
        sr_counter[sr] = sr_counter.get(sr, 0) + 1

    return (
        text_file,
        text_count,
        audio_count,
        longest_seconds,
        longest_audio_path,
        [str(p) for p in audio_paths],
        sr_counter,
    )


def build_dataset_metadata(
    dataset: str,
) -> pd.DataFrame:
    if dataset.lower() == 'original':
        datacfg = OriginalDatasetConfig()
        data_index_df = load_original_data_index()
    elif dataset.lower() == 'maec':
        datacfg = MAECDatasetConfig()
        data_index_df = load_maec_data_index()
    else:
        raise ValueError("Unknown dataset")
    # Iterate each row
    iterator = data_index_df.iterrows()
    iterator = tqdm(iterator, total=len(data_index_df), desc=f"Scanning {dataset} dataset")
    cols = list(
        zip(
            *[
                gather_metadata_each_row(r, datacfg.DATASET_DIR, dataset=dataset)
                for _, r in iterator
            ]
        )
    )
    data_index_df[
        [
            "text_file",
            "text_count",
            "audio_count",
            "longest_audio_length",
            "longest_audio_file",
            "audio_path_list",
            "sample_rate_counts",
        ]
    ] = pd.DataFrame(cols).T.values

    data_index_df["audio_path_list"] = data_index_df["audio_path_list"].apply(to_list)
    sample_rates_totals  = roll_up(data_index_df["sample_rate_counts"])
    print(f"{dataset} dataset sample rate counts (sample rate: count) : \n", dict(sample_rates_totals))
    # Save
    data_index_df.to_csv(datacfg.METADATA_CSV, index=False)
    return data_index_df


###############################################################################
# TARGETS DATA
#################################################################################

def get_targets_df(n_days_filename: str,
              single_day_filename: str,
              *,
              dataset: str # "original" | "maec15" | "maec16"
    ) -> pd.DataFrame:
    # Targets CSV
    n_days_data     = pd.read_csv(cfg.get_targets_csv_path(n_days_filename))
    single_day_data = pd.read_csv(cfg.get_targets_csv_path(single_day_filename))
    # MAEC 2016 has no 'name' column
    if dataset == "maec16": 
        for _df in (n_days_data, single_day_data):
            _df.drop(columns=_df.filter(regex=r"^Unnamed").columns, inplace=True)
            _df.replace([float("inf"), float("-inf")], 0, inplace=True)

    if dataset == "original": # split y/m/d cols
        n_days_data["Date"]     = pd.to_datetime(n_days_data[["year", "month", "day"]])
        single_day_data["Date"] = pd.to_datetime(single_day_data[["year", "month", "day"]])
    else: # maec uses 'time' col
        n_days_data["Date"]     = pd.to_datetime(n_days_data["time"], format="%Y-%m-%d")
        single_day_data["Date"] = pd.to_datetime(single_day_data["time"], format="%Y-%m-%d")

    n_days_data.drop_duplicates(subset=["Date", "ticker"], inplace=True)
    single_day_data.drop_duplicates(subset=["Date", "ticker"], inplace=True)
    # original only - Single meeting removed
    if dataset == "original":
        mask = (n_days_data["Date"] == pd.Timestamp("2017-10-31")) & (n_days_data["name"] == "American Tower Corp A")
        n_days_data = n_days_data.loc[~mask]
    # select, merge, rename
    if dataset == "original":
        key_cols = ["Date", "ticker", "name"]
    else:
        key_cols = ["Date", "ticker"]
    n_days_cols  = ["future_3", "future_7", "future_15", "future_30"]
    single_days_cols = ["future_Single_3", "future_Single_7", "future_Single_15", "future_Single_30"]
    n_trim = n_days_data[n_days_cols + key_cols]
    s_trim = single_day_data[single_days_cols + key_cols]
    merged = n_trim.merge(s_trim, on=key_cols, how="left")
    rename_map = {
        "ticker": "Ticker",
        "future_3": "3_day", 
        "future_7": "7_day",
        "future_15": "15_day", 
        "future_30": "30_day",
        "future_Single_3": "3_day_single",
        "future_Single_7": "7_day_single",
        "future_Single_15": "15_day_single",
        "future_Single_30": "30_day_single",
    }
    if dataset == "original":
        rename_map["name"] = "Company"
    merged.rename(columns=rename_map, inplace=True)
    return merged


def load_targets(dataset):
    # Filenames needed to load targets
    if dataset.lower() == "original":
        # Original dataset targets
        train_n_days_filename = 'train_split_Avg_Series_WITH_LOG'
        train_single_day_filename = 'train_split_SeriesSingleDayVol3'
        val_n_days_filename = 'val_split_Avg_Series_WITH_LOG'
        val_single_day_filename = 'val_split_SeriesSingleDayVol3'
        test_n_days_filename = 'test_split_Avg_Series_WITH_LOG'
        test_single_day_filename = 'test_split_SeriesSingleDayVol3'
    elif dataset.lower() == "maec15":
        # MAEC dataset targets for 2015
        train_n_days_filename = 'maec/15/maec15_train_avg_val'
        train_single_day_filename = 'maec/15/maec15_train_single_val'
        val_n_days_filename = 'maec/15/maec15_dev_avg_val'
        val_single_day_filename = 'maec/15/maec15_dev_single_val'
        test_n_days_filename = 'maec/15/maec15_test_avg_val'
        test_single_day_filename = 'maec/15/maec15_test_single_val'
    elif dataset.lower() == "maec16":
        # MAEC dataset targets for 2016
        train_n_days_filename = 'maec/16/maec16_train_avg_val'
        train_single_day_filename = 'maec/16/maec16_train_single_val'
        val_n_days_filename = 'maec/16/maec16_dev_avg_val'
        val_single_day_filename = 'maec/16/maec16_dev_single_val'
        test_n_days_filename = 'maec/16/maec16_test_avg_val'
        test_single_day_filename = 'maec/16/maec16_test_single_val'
    # Load targets
    train_targets = get_targets_df(train_n_days_filename, train_single_day_filename, dataset=dataset)
    val_targets = get_targets_df(val_n_days_filename, val_single_day_filename, dataset=dataset)
    test_targets = get_targets_df(test_n_days_filename, test_single_day_filename, dataset=dataset)
    # Convert Date to YYYYMMDD int (for consistency and sorting)
    train_targets['Date'] = train_targets['Date'].astype(str).str.replace('-', '').astype('Int64')
    val_targets['Date'] = val_targets['Date'].astype(str).str.replace('-', '').astype('Int64')
    test_targets['Date'] = test_targets['Date'].astype(str).str.replace('-', '').astype('Int64')
    return train_targets, val_targets, test_targets


###############################################################################
# FUNCTIONS TO COMBINE 3 DATASETS:
#    -> AUDIO, TEXT, AND TARGETS
#    -> (and save)
#################################################################################


def add_zero_padding(
    features: pd.DataFrame,
    max_sent_len: int,
    group_by_keys: List[str],
) -> pd.DataFrame:
    #######################################################
    # number of 'sentences' needed and starting number
    #######################################################
    embed_cols = [c for c in features.columns if c not in group_by_keys + ["Sentence_num"]]
    zeros_dtype = features[embed_cols[0]].dtype
    meeting_max_sent_nums = (
        features.groupby(group_by_keys, sort=False)["Sentence_num"]
        .max()
        .astype(np.int32)
    )
    needs = (max_sent_len - meeting_max_sent_nums).clip(lower=0).astype(np.int32)
    mask  = needs[needs > 0]
    starts = meeting_max_sent_nums[mask.index].to_numpy() + 1
    #######################################################
    # Zeros for the embedding columns
    #######################################################
    reps     = mask.to_numpy()
    row_ct   = int(reps.sum())
    zeros    = np.zeros((row_ct, len(embed_cols)), dtype=zeros_dtype)
    zeros_df = pd.DataFrame(zeros, columns=embed_cols, copy=False)
    #######################################################
    # The other columns (sentence numbers are incremented)
    #######################################################
    add_cols = {
        key: np.repeat(mask.index.get_level_values(i).to_numpy(), reps)
        for i, key in enumerate(group_by_keys)
    }
    add_cols["Sentence_num"] = np.concatenate(
        [np.arange(s, max_sent_len + 1, dtype=np.int32) for s in starts]
    )
    zeros_df_keys   = pd.DataFrame(add_cols, copy=False)
    # Concatenate
    pad_df = pd.concat([zeros_df_keys, zeros_df], axis=1, copy=False)
    padded = pd.concat([features, pad_df], axis=0, ignore_index=True, copy=False)
    return padded


def combine_audio_text_and_targets(
    *,
    audio_CSV_path: Path,
    text_CSV_path: Path,
    num_features: int,
    save_directory: str,
    dataset: str,  # "original" | "maec15" | "maec16"
    embed_dtype: str = "float32", # "float32" | "float16"
) -> None:
    """
    Combine audio and text features 
    Combine with targets
     -> This will separate TRAIN, VAL, TEST datasets !
    Sort 
     -> features and targets will be in IDENTICAL ORDER
    Split Features & Targets
    Save
     -> inside `save_directory`:
     -> 27 total NumPy .npy files:
        3 features files (3D) saved as {train|val|test}_features.npy
        24 target (1D) : {train|val|test}_{targets|secondary_targets}_{3|7|15|30}.npy
    """
    print('Combining text, audio, targets:', save_directory)
    if dataset.lower() not in {"original", "maec15", "maec16"}:
        raise ValueError("dataset must be 'original', 'maec15', or 'maec16'")
    is_original = dataset.lower() == "original"
    if is_original:
        max_sent_len  = 523
        merge_on_keys = ['Company', 'Date', 'Sentence_num']
        group_by_keys = ['Company', 'Date']
        sort_by_keys  = ['Date', 'Company', 'Sentence_num'] # order matters
        cols_to_drop  =  ['Company', 'Ticker','Date','Sentence_num','3_day','3_day_single','7_day', '7_day_single', '15_day','15_day_single','30_day','30_day_single']
        cols_for_targets = ['3_day','3_day_single','7_day', '7_day_single', '15_day','15_day_single','30_day','30_day_single']
    else:  # maec
        max_sent_len  = 500
        merge_on_keys = ['Ticker', 'Date', 'Sentence_num']
        group_by_keys = ['Ticker', 'Date']
        sort_by_keys  = ['Date', 'Ticker', 'Sentence_num']  # order matters
        # does not include 'Company' in MAEC
        cols_to_drop  =  ['Ticker','Date','Sentence_num','3_day','3_day_single','7_day', '7_day_single','15_day','15_day_single','30_day','30_day_single']
        # adds 'Date', 'Ticker'
        cols_for_targets = ['Date', 'Ticker', '3_day','3_day_single','7_day', '7_day_single','15_day','15_day_single','30_day','30_day_single']
    # FEATURES - Sort & concatenate audio and text
    audio_features             = pd.read_csv(audio_CSV_path)
    audio_features['Date']     = audio_features['Date'].astype(str).str.replace('-', '').astype('Int64')
    audio_embed_cols           = [c for c in audio_features.columns if c not in merge_on_keys]
    audio_features[audio_embed_cols] = audio_features[audio_embed_cols].astype(embed_dtype, copy=False)
    audio_features.sort_values(sort_by_keys, kind="mergesort", inplace=True, ignore_index=True)
    text_features              = pd.read_csv(text_CSV_path)
    text_features['Date']      = text_features['Date'].astype(str).str.replace('-', '').astype('Int64')
    text_embed_cols  = [c for c in text_features.columns if c not in merge_on_keys]
    text_features[text_embed_cols]  = text_features[text_embed_cols].astype(embed_dtype, copy=False)
    text_features.sort_values(sort_by_keys,  kind="mergesort", inplace=True, ignore_index=True)
    if not audio_features[merge_on_keys].equals(text_features[merge_on_keys]):
        raise ValueError("Audio/Text key mismatch CSVs are not 1-to-1 aligned")
    features = pd.concat(
        [audio_features, text_features.drop(columns=merge_on_keys)],
        axis=1,
        copy=False,
    )
    # DEBUG
    check_for_zeros(audio_features,text_features, group_by_keys, audio_embed_cols, text_embed_cols)
    del audio_features, text_features
    gc.collect()  # free memory after concat    
    ##############################################################################
    # ADD Zero-padding -> every meeting has `max_sent_len` rows
    ##############################################################################
    features = add_zero_padding(features, max_sent_len, group_by_keys)
    features.fillna(0, inplace=True)
    ##############################################################################
    # Merge targets with features
    ##############################################################################
    # TARGETS
    train_targets, val_targets, test_targets = load_targets(dataset)
    train_dataset = pd.merge(train_targets, features, how="left", on=group_by_keys)
    val_dataset   = pd.merge(val_targets, features, how="left", on=group_by_keys)
    test_dataset  = pd.merge(test_targets, features, how="left", on=group_by_keys)
    # Sort
    for df in [train_dataset, val_dataset, test_dataset]:
        df.fillna(0, inplace=True)
        df.sort_values(sort_by_keys,  kind="mergesort", inplace=True, ignore_index=True)
        df['Date'] = pd.to_datetime(df['Date'].astype(str), format='%Y%m%d')
    ##############################################################################
    # Extract features (sorted)
    #  -> will be identical order as the targets
    ##############################################################################
    train_features = train_dataset.drop(cols_to_drop, axis=1).to_numpy()
    val_features   = val_dataset.drop(cols_to_drop, axis=1).to_numpy()
    test_features  = test_dataset.drop(cols_to_drop, axis=1).to_numpy()
    ##############################################################################
    # Extract Targets (sorted)
    #  -> will be identical order
    #  -> will be duplicated 'max_sent_len' times (drop duplicates)
    ##############################################################################
    train_targets = train_dataset[cols_for_targets].copy()
    val_targets   = val_dataset[cols_for_targets].copy()
    test_targets  = test_dataset[cols_for_targets].copy()

    train_targets.drop_duplicates(inplace=True)
    val_targets.drop_duplicates(inplace=True)
    test_targets.drop_duplicates(inplace=True)
    if not is_original:
        train_targets = train_targets.drop(['Ticker','Date'], axis=1)
        val_targets   = val_targets.drop(['Ticker','Date'], axis=1)
        test_targets  = test_targets.drop(['Ticker','Date'], axis=1)
    ##############################################################################
    # Save output
    ##############################################################################
    save_directory = cfg.DATA_DIR / save_directory
    save_directory.mkdir(parents=True, exist_ok=True)

    def save_split(data_split: str,        # train          | val          | test
                   features: np.ndarray,   # train_features | val_features | test_features
                   targets: pd.DataFrame   # train_targets  | val_targets  | test_targets
                   ) -> None:
        # Save the features and targets for 1 of 3 split (train, val, test).
        assert len(features) % max_sent_len == 0 and features.shape[1] == num_features, (
            f"Cannot reshape: len(features)={len(features)}; "
            f"expected multiple of max_sent_len={max_sent_len} "
            f"and num_features={num_features}, got {features.shape[1]} feature columns."
        )
        # Features -> reshape (# meetings, max_sent_len, num_features)
        np.save(
            save_directory / f"{data_split}_features.npy",
            features.reshape(int(len(features)) // max_sent_len, max_sent_len, num_features)
        )
        # Targets 
        # for each n_days in ["3", "7", "15", "30"]
        #  -> save PRIMARY & SECONDARY targets as npy files
        for n_days in ["3", "7", "15", "30"]:
            # PRIMARY
            np.save(save_directory / f"{data_split}_targets_{n_days}.npy"
                    , targets[f"{n_days}_day"].to_numpy())
            # SECONDARY
            np.save(save_directory / f"{data_split}_secondary_targets_{n_days}.npy"
                    , targets[f"{n_days}_day_single"].to_numpy())
    # each data split 
    save_split("train", train_features, train_targets)
    save_split("val",   val_features,   val_targets)
    save_split("test",  test_features,  test_targets)
    return 


def combine_all_audio_text_and_targets():
    """
    For each:  (original, maec15, maec16 datasets)
        1. AudioMAE embeddings + BGE Base embeddings
        2. AudioMAE embeddings + Investopedia embeddings
        3. Cacophony audio embeddings + Cacophony text embeddings
        4. Praat embeddings + Glove embeddings
    """
    for dataset in ['original', 'maec15', 'maec16']:
        if dataset == 'original':
            datacfg = OriginalDatasetConfig()
        else:
            datacfg = MAECDatasetConfig()
        combine_audio_text_and_targets(
            audio_CSV_path = datacfg.AUDIOMAE_EMBEDDINGS_CSV,
            text_CSV_path  = datacfg.BGE_BASE_EMBEDDINGS_CSV,
            num_features   = 1536, # (768+768)
            save_directory = f'{dataset}_AudioMAE_bge_base',
            dataset        = dataset
        )
        combine_audio_text_and_targets(
            audio_CSV_path = datacfg.AUDIOMAE_EMBEDDINGS_CSV,
            text_CSV_path  = datacfg.INVESTOPEDIA_EMBEDDINGS_CSV,
            num_features   = 1536, # (768+768)
            save_directory = f'{dataset}_AudioMAE_investopedia',
            dataset        = dataset
        )
        combine_audio_text_and_targets(
            audio_CSV_path = datacfg.AUDIOMAE_EMBEDDINGS_CSV,
            text_CSV_path  = datacfg.BAAI_EMBEDDINGS_CSV,
            num_features   = 1536, # (768+768)
            save_directory = f'{dataset}_AudioMAE_BAAI',
            dataset        = dataset
        )
        combine_audio_text_and_targets(
            audio_CSV_path = datacfg.CACO_AUDIO_EMBEDDINGS_CSV,
            text_CSV_path  = datacfg.CACO_TEXT_EMBEDDINGS_CSV,
            num_features   = 1536, # (768+768)
            save_directory = f'{dataset}_Cacophony',
            dataset        = dataset
        )
        # combine_audio_text_and_targets(
        #     audio_CSV_path = datacfg.PRAAT_EMBEDDINGS_CSV,
        #     text_CSV_path  = datacfg.GLOVE_TEXT_EMBEDDINGS_CSV,
        #     num_features   = 327, # 300 glove + 27 praat
        #     save_directory = f'{dataset}_Praat_glove',
        #     dataset        = dataset
        # )
    return 


###############################################################################
# ERROR CHECKING 
#################################################################################

def check_for_zeros(audio_features: pd.DataFrame, 
                    text_features: pd.DataFrame, 
                    group_by_keys: List[str],
                    audio_embed_cols: List[str],
                    text_embed_cols: List[str]
    ) -> None:
    eps = 1e-8  # "zero"
    # Sentence-level "all zero" masks
    audio_is_zero_row = (audio_features[audio_embed_cols].abs() <= eps).all(axis=1)
    text_is_zero_row  = (text_features[text_embed_cols].abs()  <= eps).all(axis=1)
    # Totals
    total_audio_zero = int(audio_is_zero_row.sum())
    total_text_zero  = int(text_is_zero_row.sum())
    if total_audio_zero > 0 or total_text_zero > 0:
        print(f"All-zero sentences -> audio: {total_audio_zero} | text: {total_text_zero}")
        # Per-meeting counts
        audio_meeting = (
            audio_features.loc[:, group_by_keys].assign(audio_all_zero=audio_is_zero_row.values)
            .groupby(group_by_keys, sort=False)['audio_all_zero'].sum()
            .reset_index(name='audio_zero_count')
        )
        text_meeting = (
            text_features.loc[:, group_by_keys].assign(text_all_zero=text_is_zero_row.values)
            .groupby(group_by_keys, sort=False)['text_all_zero'].sum()
            .reset_index(name='text_zero_count')
        )
        per_meeting = audio_meeting.merge(text_meeting, on=group_by_keys, how='outer').fillna(0)
        per_meeting[['audio_zero_count','text_zero_count']] = per_meeting[['audio_zero_count','text_zero_count']].astype(int)
        # Meetings with at least one all-zero sentence in audio or text
        mask_problem = (per_meeting['audio_zero_count'] > 0) | (per_meeting['text_zero_count'] > 0)
        problem_meetings = per_meeting[mask_problem].copy()
        for row in problem_meetings.itertuples(index=False):
            key_str = " | ".join(f"{k}={getattr(row, k)}" for k in group_by_keys)
            print(f"{key_str} -> audio_zero={row.audio_zero_count}, text_zero={row.text_zero_count}")
    return 


def get_all_sorted_num_meeting_sentences():

    def sorted_num_meeting_sentences(
        *,
        save_directory: str,
        dataset: str,  # "original" | "maec15" | "maec16"
    ) -> None:
        if dataset.lower() not in {"original", "maec15", "maec16"}:
            raise ValueError("dataset must be 'original', 'maec15', or 'maec16'")
        is_original = dataset.lower() == "original"
        if is_original:
            datacfg = OriginalDatasetConfig()
            sort_by_keys  = ['Date', 'Company'] # order matters
        else:  # maec
            datacfg = MAECDatasetConfig()
            sort_by_keys  = ['Date', 'Ticker']  # order matters
        # text_count
        metadata_df  = pd.read_csv(datacfg.METADATA_CSV)
        metadata_df.sort_values(sort_by_keys,  kind="mergesort", inplace=True, ignore_index=True)
        metadata_df['Date']     = metadata_df['Date'].astype(str).str.replace('-', '').astype('Int64')


        train_targets, val_targets, test_targets = load_targets(dataset)
        train_dataset = pd.merge(train_targets, metadata_df, how="left", on=sort_by_keys)
        val_dataset   = pd.merge(val_targets, metadata_df, how="left", on=sort_by_keys)
        test_dataset  = pd.merge(test_targets, metadata_df, how="left", on=sort_by_keys)
        # Sort
        for df in [train_dataset, val_dataset, test_dataset]:
            df.fillna(0, inplace=True)
            df.sort_values(sort_by_keys,  kind="mergesort", inplace=True, ignore_index=True)
            df['Date'] = pd.to_datetime(df['Date'].astype(str), format='%Y%m%d')
            df = df[sort_by_keys + ['text_count']].copy()
            df.drop_duplicates(inplace=True)

        ##############################################################################
        # Save output
        ##############################################################################
        save_directory = cfg.DATA_DIR / save_directory
        save_directory.mkdir(parents=True, exist_ok=True)
        train_dataset.to_csv(save_directory / 'train_text_count.csv', index=False)
        val_dataset.to_csv(save_directory / 'val_text_count.csv', index=False)
        test_dataset.to_csv(save_directory / 'test_text_count.csv', index=False)
        print(save_directory / 'train_text_count.csv')
        print(save_directory / 'val_text_count.csv')
        print(save_directory / 'test_text_count.csv')
        return


    for dataset in ['original', 'maec15', 'maec16']:
        sorted_num_meeting_sentences(
            save_directory = f'{dataset}_AudioMAE_bge_base',
            dataset        = dataset
        )
        sorted_num_meeting_sentences(
            save_directory = f'{dataset}_AudioMAE_investopedia',
            dataset        = dataset
        )
        sorted_num_meeting_sentences(
            save_directory = f'{dataset}_AudioMAE_BAAI',
            dataset        = dataset
        )
        sorted_num_meeting_sentences(
            save_directory = f'{dataset}_Cacophony',
            dataset        = dataset
        )
    return 


def test_data(
    data_directory: str | Path,
    n_days: str = "3", #doesn't matter
):
    print (f'Testing {data_directory}. Ensure final training data matches the number of sentences for each meeting.')
    root = Path("data") / data_directory
    ###############################################################
    # load splits 
    ###############################################################
    train_features, train_targets, train_sec = load_split(root, "train", n_days)
    val_features,   val_targets,   val_sec   = load_split(root, "val",   n_days)
    test_features,  test_targets,  test_sec  = load_split(root, "test",  n_days)

    def apply_test(x, phase, eps=1e-8):
        x = x.astype(np.float32, copy=True)
        # Count zero-padded sentences per meeting
        zero_sentence_mask = (np.abs(x).sum(axis=-1) == 0)  # shape: (meetings, sentences)
        zero_counts = zero_sentence_mask.sum(axis=1)        # (meetings,)
        max_sent_len = x.shape[1]
        actual_counts = max_sent_len - zero_counts  # number of real sentences per meeting

        # Load recorded text counts
        text_count_path = root / f"{phase}_text_count.csv"
        text_count_df = pd.read_csv(text_count_path)
        text_count_df = text_count_df[['text_count']].copy()

        # Extract counts (assuming the file has only 1 column with counts)
        if text_count_df.shape[1] > 1:
            raise ValueError(f"{text_count_path} has multiple columns; please specify which one contains counts")
        recorded_counts = text_count_df.iloc[:, 0].to_numpy()

        # Compare
        mismatches = np.where(actual_counts != recorded_counts)[0]
        num_mismatches = len(mismatches)
        if num_mismatches > 0:
            print(f"[{phase.upper()}] Found {num_mismatches} mismatches out of {len(actual_counts)} meetings.")
            # Optionally print details for debugging
            for idx in mismatches[:10]:  # limit output to first 10
                print(
                    f"  Meeting {idx}: actual={actual_counts[idx]}, recorded={recorded_counts[idx]}"
                )
        else:
            print(f"[{phase.upper()}] All sentence counts match.")

        return x

    train_features = apply_test(train_features, 'train')
    val_features   = apply_test(val_features, 'val')
    test_features  = apply_test(test_features, 'test')
    return 

###############################################################################
# MAIN - Command Line & Jupyter Compatible
#################################################################################

def run_task(task: str, dataset: str = None, model_name: str = None):
    """
    Can be called from command line or Jupyter.
    
    Args:
        task: 
              1. 'build_dataset_metadata'
              2. 'run_audiomae_model'
              3. 'run_cacophony_model'
              4. 'run_sentence_transformer_embedding_model'
              5. 'run_automodel_embedding'
              6. 'run_glove_embedding_model'
              7. 'run_praat_embedding_model'
              8. 'combine_all_audio_text_and_targets'
        dataset: 
            (some tasks require this)
              1. 'original' 
              2. 'maec'
        model_name: 
            (some tasks require this)
              1. 'bge_base' 
              2. 'investopedia'
              3. 'BAAI'
    """

    if task == 'build_dataset_metadata':
        """ 
        Loop through each directory, collecting metadata
        -> text_file, text_count, audio_count, 
            longest_audio_length, longest_audio_file, 
            audio_path_list, sample_rate_counts
        """
        if dataset is None:
            raise ValueError("dataset parameter required for build_dataset_metadata")
        from data_prep import build_dataset_metadata
        build_dataset_metadata(dataset)
    
    elif task == 'run_audiomae_model':
        if dataset is None:
            raise ValueError("dataset parameter required for run_audiomae_model")
        from cacophony_embedding_models import run_audiomae_model
        run_audiomae_model(dataset)

    elif task == 'run_cacophony_model':
        if dataset is None:
            raise ValueError("dataset parameter required for run_cacophony_model")
        from cacophony_embedding_models import run_cacophony_model
        run_cacophony_model(dataset)
    
    elif task == 'run_sentence_transformer_embedding_model':
        if dataset is None:
            raise ValueError("dataset parameter required for run_sentence_transformer_embedding_model")
        if model_name is None:
            raise ValueError("model_name parameter required for run_sentence_transformer_embedding_model")
        from other_embedding_models import run_sentence_transformer_embedding_model
        run_sentence_transformer_embedding_model(dataset, model_name)

    elif task == 'run_automodel_embedding':
        if dataset is None:
            raise ValueError("dataset parameter required for run_automodel_embedding")
        if model_name is None:
            raise ValueError("model_name parameter required for run_automodel_embedding")
        from other_embedding_models import run_automodel_embedding
        run_automodel_embedding(dataset, model_name)

    elif task == 'run_glove_embedding_model':
        if dataset is None:
            raise ValueError("dataset parameter required for run_glove_embedding_model")
        from other_embedding_models import run_glove_embedding_model
        run_glove_embedding_model(dataset)


    elif task == 'run_praat_embedding_model':
        if dataset is None:
            raise ValueError("dataset parameter required for run_praat_embedding_model")
        from other_embedding_models import run_praat_embedding_model
        run_praat_embedding_model(dataset)
    
    elif task == 'combine_all_audio_text_and_targets':
        """
            Combine audio, text, and targets
            -> Original dataset
                1. AudioMAE embeddings + BGE Base embeddings
                2. AudioMAE embeddings + Investopedia embeddings
                3. AudioMAE embeddings + BAAI embeddings
                4. Cacophony audio embeddings + Cacophony text embeddings
                5. Praat embeddings + Glove embeddings
            -> MAEC dataset 2015
                1. AudioMAE embeddings + BGE Base embeddings
                2. AudioMAE embeddings + Investopedia embeddings
                3. AudioMAE embeddings + BAAI embeddings
                4. Cacophony audio embeddings + Cacophony text embeddings
                5. Praat embeddings + Glove embeddings
            -> MAEC dataset 2016
                1. AudioMAE embeddings + BGE Base embeddings
                2. AudioMAE embeddings + Investopedia embeddings
                3. AudioMAE embeddings + BAAI embeddings
                4. Cacophony audio embeddings + Cacophony text embeddings
                5. Praat embeddings + Glove embeddings
            -> For each of the 15 combinations above:
                -> Save as NumPy .npy files
                -> 27 total NumPy .npy files:
                    3 features files (3D) saved as {train|val|test}_features.npy
                    24 target (1D) : {train|val|test}_{targets|secondary_targets}_{3|7|15|30}.npy
            READY FOR TRAINING
        """
        combine_all_audio_text_and_targets()


    else:
        raise ValueError(f"Unknown task: {task}. Available tasks: build_dataset_metadata, run_audiomae_model, run_cacophony_model, combine_all_audio_text_and_targets")


def is_jupyter():
    """Check if we're running in a Jupyter environment."""
    try:
        # Check if we're in IPython/Jupyter
        get_ipython()
        return True
    except NameError:
        return False


def main():
    """Main function that handles both command line and Jupyter environments."""
    if is_jupyter():
        return
    
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', required=True, choices=['build_dataset_metadata', 
                                                          'run_audiomae_model', 
                                                          'run_cacophony_model', 
                                                          'combine_all_audio_text_and_targets'], )
    parser.add_argument('--dataset', choices=['original', 'maec'])
    parser.add_argument('--model_name', choices=['bge_base', 'investopedia'])
    args = parser.parse_args()
    
    try:
        run_task(args.task, args.dataset, args.model_name)
        print("Task completed successfully!")
    except Exception as e:
        print(f"Error: {e}")
        exit(1)

if __name__ == "__main__":
    main()
