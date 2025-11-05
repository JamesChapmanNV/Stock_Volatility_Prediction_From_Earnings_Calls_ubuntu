import jax.numpy as jnp
from flax.training import checkpoints
from .text_models.roberta_text_model import RobertaConfig, RobertaModel, RobertaDecoder
from .audio_models.mae import AudioEncoder, AudioTransformerConfig
from transformers import RobertaTokenizerFast
import jax
from .caco import CACO, CACOConfig, LossConfig
############################################################################
# EDITED
############################################################################
from flax.core import freeze, unfreeze
from flax.traverse_util import flatten_dict, unflatten_dict
############################################################################


def count_params(params) -> int:
    return jax.tree_util.tree_reduce(lambda x, y: x + y.size, params, initializer=0)

def load_caco(ckpt_path, use_decoder=True):
    
    # load caco state dict
    caco_state_dict = checkpoints.restore_checkpoint(ckpt_path, target=None)
    caco_params = caco_state_dict['0']['params']

    print(count_params(caco_params['audio_module'])/1e6, 
          count_params(caco_params['decoder_module'])/1e6, 
          count_params(caco_params['text_module'])/1e6)

    # text model configs
    text_module = RobertaModel(RobertaConfig())
    decoder_module = RobertaDecoder(RobertaConfig(num_hidden_layers=4))
    tokenizer = RobertaTokenizerFast.from_pretrained('roberta-base')

    # audio model configs
    encoder_config = AudioTransformerConfig(
        hidden_size=768,
        num_layers=12,
        num_heads=8,
        intermediate_size=3072,
        patch_size=(16 * 16), # (width * height)
        max_time_ind=10000,
        num_freq_patches=8,
        dropout_rate=0.0,
        drop_path_rate=0.0,
        dtype=jnp.float32,
    )
    audio_module = AudioEncoder(encoder_config)

    # CACO config
    caco_config = CACOConfig(
        dtype=jnp.float32,
        logit_scale_init_value=2.,        
        num_attention_pool_heads=8, 
        use_decoder=use_decoder,
        projection_size=768,
    )

    # loss module config
    loss_config = LossConfig(
        decoder_weight=1.0,
        decoder_label_smoothing=0.0,
    )

    # caco model config
    caco_model = CACO(
        caco_config=caco_config,
        loss_config=loss_config,
        audio_module=audio_module,
        text_module=text_module,
        decoder_module=decoder_module,
    )

    caco_model_dict = {'tokenizer':tokenizer, 
                       'caco_model':caco_model, 
                       'caco_params':caco_params}

    return caco_model_dict

def load_audiomae(ckpt_path):
    
    # load audiomae state dict
    audiomae_state_dict = checkpoints.restore_checkpoint(ckpt_path, target=None)
    audiomae_params = audiomae_state_dict['0']['params']['AudioEncoder_0']
    
    encoder_config = AudioTransformerConfig(
        hidden_size=768,
        num_layers=12,
        num_heads=8,
        intermediate_size=3072,
        patch_size=(16 * 16), # (width * height)
        max_time_ind=1000,
        num_freq_patches=8,
        dropout_rate=0.0,
        drop_path_rate=0.0,
        dtype=jnp.float32,
    )
    
    audiomae_model = AudioEncoder(encoder_config)
    
    audiomae_model_dict = {'audiomae_model':audiomae_model, 
                           'audiomae_params':audiomae_params}
    
    return audiomae_model_dict


############################################################################
# EDITED
############################################################################
def init_with_regression_head(caco_model, caco_params, rngs, example_batch, reg_out_dim: int):
    """
    - Initializes model variables (params) to get shapes for the new head.
    - Loads pretrained params for audio/text (and projection if set).
    - Drops old decoder params.
    - Keeps logit_scale.
    """
    # 1) Init fresh variables for the extended model (so new head is created)
    variables = caco_model.init(
        rngs=rngs,
        **example_batch,            # must include audio/text inputs + also pass dummy targets if use_regression=True
        deterministic=False
    )
    new_params = unfreeze(variables["params"])

    # 2) Copy over pretrained subtrees where names match
    # Your checkpoint layout showed: caco_params['audio_module'], ['text_module'], ['decoder_module'], etc.
    # We keep audio_module + text_module (+ maybe text_proj) and logit_scale
    def copy_if_exists(dst_tree, src_tree, key):
        if key in src_tree:
            dst_tree[key] = src_tree[key]

    # caco_params is the raw dict of the trained CACO
    copy_if_exists(new_params, caco_params, "audio_module")
    copy_if_exists(new_params, caco_params, "text_module")

    # projection layer (text_proj) only exists if projection_size is set and existed before
    if "text_proj" in caco_params:
        new_params["text_proj"] = caco_params["text_proj"]

    # logit_scale
    if "logit_scale" in caco_params:
        new_params["logit_scale"] = caco_params["logit_scale"]

    # IMPORTANT: do NOT copy old 'decoder_module'
    if "decoder_module" in new_params:
        # Leave as freshly initialized (or delete if not using at all)
        pass

    # regression head was just created; keep its fresh initialization
    # return final
    return freeze({"params": new_params})
