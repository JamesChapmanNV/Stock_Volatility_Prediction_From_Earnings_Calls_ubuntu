from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

########################################################################
# Original Dataset
#
# Paper ->  Qin, Y., & Yang, Y. (2019, July). What you say and how you say it matters: 
#           Predicting stock volatility using verbal and vocal cues. In Proceedings of the 
#           57th Annual Meeting of the Association for Computational Linguistics (pp. 390-401). 
#           Association for Computational Linguistics. https://doi.org/10.18653/v1/P19-1038
# Data available at:
#   https://github.com/GeminiLn/EarningsCall_Dataset
#   https://drive.google.com/drive/folders/1BKCANORbcmUJKkOkBOghw6uNHPqS_az1?usp=sharing
########################################################################
# Change this path to the location where you downloaded the original dataset
ORIGINAL_DATASET_DIR = Path("/mnt/d/original_dataset")


########################################################################
# MAEC Dataset 
#
# Paper ->  Li, J., Yang, L., Smyth, B., & Dong, R. (2020, October). MAEC: A multimodal 
#           aligned earnings conference call dataset for financial risk prediction. In 
#            Proceedings of the 29th ACM International Conference on Information & 
#            Knowledge Management (pp. 3063-3070). Association for Computing Machinery. 
#            https://doi.org/10.1145/3340531.3412879 
# Data available at:
#   https://github.com/Earnings-Call-Dataset/MAEC-A-Multimodal-Aligned-Earnings-Conference-Call-Dataset-for-Financial-Risk-Prediction
#   there is a link for the audio data in the MAEC GitHub, but it does not work
#   I emailed the authors, and they send another link.
#   There is like a half-million files, but only 19 GB
#   https://drive.google.com/file/d/1m1GRCHgKn9Vz9IFMC_SpCog6uP3-gFgY/view?usp=drive_link
#
# replaced this file with Probst_1_1.mp3  
# ->/mnt/d/original_dataset/Ventas Inc_20171027/CEO/Robert Probst_1_8.mp3
########################################################################
# Change this path to the location where you downloaded the original dataset
MAEC_DATASET_DIR = Path('/mnt/d/MAEC')


# Repository Structure
_THIS_FILE      : Path = Path(__file__).resolve()
REPO_ROOT       : Path = _THIS_FILE.parent
# REPO_ROOT: Path = Path("C:/Users/James/OneDrive/Documents/GitHub/Repository").resolve()
# REPO_ROOT: Path = Path("//wsl.localhost/Ubuntu/home/james-ubuntu/Stock_Volatility_Prediction_From_Earnings_Calls_ubuntu").resolve()
MODELS_DIR      : Path = REPO_ROOT / "models"
DATA_DIR        : Path = REPO_ROOT / "data"
DATA_PREP_DIR   : Path = DATA_DIR  / "data_prep"
TARGETS_DIR     : Path = DATA_DIR  / "targets"
EMBEDDINGS_DIR  : Path = DATA_DIR  / "embeddings"


@dataclass(slots=True)
class _Config:
    """Centralised configuration for the Earnings Call project."""
    # Constants
    EMBEDDING_DIMENSIONS : int = 768
    SAMPLE_RATE          : int = 16000
    CHUNK_SIZE           : int = 10000
    DATA_DIR             : Path = DATA_DIR
    ORIGINAL_DATASET_DIR : Path = ORIGINAL_DATASET_DIR
    MAEC_DATASET_DIR     : Path = MAEC_DATASET_DIR
    ORIGINAL_METADATA_CSV: Path = DATA_DIR / "original_metadata.csv"
    MAEC_METADATA_CSV    : Path = DATA_DIR / "maec_metadata.csv"
    ########################################################################
    # Cacophony (Pre-trained Models)
    # Paper ->  Zhu, G., Darefsky, J., & Duan, Z. (2024, September 30). 
    #           Cacophony: An improved contrastive audio‑text model 
    #           (arXiv preprint arXiv:2402.06986). arXiv. https://doi.org/10.48550/arXiv.2402.06986
    # Data available at:
    #   https://github.com/gzhu06/Cacophony/tree/main
    #   https://drive.google.com/drive/folders/1lZHJuClyn4FK_Fhn92ylQqyAd40uJv0Y?usp=sharing
    ########################################################################
    CACOPHONY_CKPT: Path = MODELS_DIR / "Cacophony-002.ckpt"
    AUDIO_MAE_CKPT: Path = MODELS_DIR / "AudioMAE.ckpt"
    ########################################################################
    # Targets
    # Paper ->  Niu, H., Xiong, Y., Wang, X., Yu, W., Zhang, Y., & Yang, W. (2023, December). 
    #           KeFVP: Knowledge‑enhanced financial volatility prediction. In Findings of the 
    #           Association for Computational Linguistics: EMNLP 2023 (pp. 11,499-11,513). 
    #           Association for Computational Linguistics. https://doi.org/10.18653/v1/2023.findings-emnlp.770
    # Data available at:
    #   https://github.com/hankniu01/KeFVP/
    #   -> in the repo, the targets are in the `price_data` folder
    ########################################################################
    def get_targets_csv_path(self, filename: str) -> Path:
        """Return the full path to a targets CSV"""
        return TARGETS_DIR / f"{filename}.csv"
    # GLOVE model https://nlp.stanford.edu/projects/glove/
    GLOVE_FILE_PATH:      Path = MODELS_DIR / "glove.6B.300d.txt" 
    # Special file with hand picked tickers data
    TICKER_CSV:            Path = DATA_DIR / "company_ticker.csv"

@dataclass(slots=True)
class OriginalDatasetConfig:
    """Configuration for the original dataset."""
    MAX_SENT_LEN: int = 523
    UNIQUE_COL : str = "Company"
    DATASET_DIR = ORIGINAL_DATASET_DIR
    TEXT_FILE_NAME = "TextSequence.txt"
    # Data/metadata ##############################################
    METADATA_CSV: Path = DATA_DIR / "original_metadata.csv"
    # Cacophony Embedding CSVs ###################################################################
    AUDIOMAE_EMBEDDINGS_CSV:          Path = EMBEDDINGS_DIR / "audiomae_embeddings.csv"
    CACO_TEXT_EMBEDDINGS_CSV:         Path = EMBEDDINGS_DIR / "Cacophony_text_embeddings.csv"
    CACO_AUDIO_EMBEDDINGS_CSV:        Path = EMBEDDINGS_DIR / "Cacophony_audio_embeddings.csv"
    CACO_LOGITS_EMBEDDINGS_CSV:       Path = EMBEDDINGS_DIR / "Cacophony_logits_embeddings.csv"
    # Other Embedding CSVs ###################################################################
    INVESTOPEDIA_EMBEDDINGS_CSV:      Path = EMBEDDINGS_DIR / "investopedia_embeddings.csv"
    BGE_BASE_EMBEDDINGS_CSV:          Path = EMBEDDINGS_DIR / "bge_base_embeddings.csv"
    BAAI_EMBEDDINGS_CSV:              Path = EMBEDDINGS_DIR / "baai_embeddings.csv"
    GLOVE_TEXT_EMBEDDINGS_CSV:        Path = EMBEDDINGS_DIR / "glove_text_embeddings.csv"
    PRAAT_EMBEDDINGS_CSV:             Path = EMBEDDINGS_DIR / "praat_embeddings.csv"

    
@dataclass(slots=True)
class MAECDatasetConfig:
    """Configuration for the MAEC dataset."""
    MAX_SENT_LEN: int = 500
    UNIQUE_COL : str = "Ticker"
    DATASET_DIR = MAEC_DATASET_DIR
    TEXT_FILE_NAME = "text.txt"
    # Data/metadata ##############################################
    METADATA_CSV: Path = DATA_DIR / "maec_metadata.csv"
    # Cacophony Embedding CSVs ###################################################################
    AUDIOMAE_EMBEDDINGS_CSV:          Path = EMBEDDINGS_DIR / "MAEC_audiomae_embeddings.csv"
    CACO_TEXT_EMBEDDINGS_CSV:         Path = EMBEDDINGS_DIR / "MAEC_Cacophony_text_embeddings.csv"
    CACO_AUDIO_EMBEDDINGS_CSV:        Path = EMBEDDINGS_DIR / "MAEC_Cacophony_audio_embeddings.csv"
    CACO_LOGITS_EMBEDDINGS_CSV:       Path = EMBEDDINGS_DIR / "MAEC_Cacophony_logits_embeddings.csv"
    # Other Embedding CSVs ###################################################################
    INVESTOPEDIA_EMBEDDINGS_CSV:      Path = EMBEDDINGS_DIR / "MAEC_investopedia_embeddings.csv"
    BGE_BASE_EMBEDDINGS_CSV:          Path = EMBEDDINGS_DIR / "MAEC_bge_base_embeddings.csv"
    BAAI_EMBEDDINGS_CSV:              Path = EMBEDDINGS_DIR / "MAEC_baaI_embeddings.csv"
    GLOVE_TEXT_EMBEDDINGS_CSV:        Path = EMBEDDINGS_DIR / "MAEC_glove_text_embeddings.csv"
    PRAAT_EMBEDDINGS_CSV:             Path = EMBEDDINGS_DIR / "MAEC_praat_embeddings.csv"

# import everywhere ###################################################################
cfg = _Config()










