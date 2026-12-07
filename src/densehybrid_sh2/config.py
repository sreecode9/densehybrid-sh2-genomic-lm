"""Model configuration for DenseHybridSH2.

One `ModelConfig` dataclass plus ready-made configs: a small `dev` config that
runs on CPU, and nine scaling configs spanning 4B/8B/12B parameters across
4/8/12 compound blocks."""

from dataclasses import dataclass

@dataclass
class ModelConfig:
    hidden_size:int= 4096
    vocab_size:int= 512
    num_attention_heads:int= 32
    mlp_inner_size:int= 11008
    short_filter_length:int= 3
    short_filter_bias:bool= True

    hcs_filter_length:int= 7 #depthwise Conv1d, kernel=7
    hcs_filter_groups:int= 4096 #one filter per channel it is depthwise
    hcm_filter_length:int= 128 #depthwise Conv1d, kernel=128
    hcm_filter_groups:int= 512 #512 shared filters where each covers 8 channels
    hcl_filter_groups:int= 4096
    state_size:int= 8

    rope_base:float= 1_000_000.0
    max_seq_len:int= 8192

    learning_rate:float= 3e-4
    weight_decay:float= 0.1
    batch_size:int= 2
    grad_accum_steps:int= 8
    num_steps:int= 10_000
    warmup_steps:int= 1_000
    grad_clip:float= 1.0

    num_compound_blocks:int= 8
    fixed_conv_type:str= None
    log_every:int= 50
    eval_every:int= 500
    save_every:int= 1000
    checkpoint_dir:str= "./checkpoints"
    experiment_name:str= "DenseH-Cyc-8-7B"

def config_4b_4blocks() -> ModelConfig:
    return ModelConfig(
        hidden_size=7936, num_attention_heads=62, mlp_inner_size=21120,
        hcs_filter_groups=7936, hcl_filter_groups=7936,
        num_compound_blocks=4, experiment_name="DenseH-4B-4blocks",
    )

def config_4b_8blocks() -> ModelConfig:
    return ModelConfig(
        hidden_size=5632, num_attention_heads=44, mlp_inner_size=14976,
        hcs_filter_groups=5632, hcl_filter_groups=5632,
        num_compound_blocks=8, experiment_name="DenseH-4B-8blocks",
    )

def config_4b_12blocks() -> ModelConfig:
    return ModelConfig(
        hidden_size=4608, num_attention_heads=36, mlp_inner_size=12288,
        hcs_filter_groups=4608, hcl_filter_groups=4608,
        num_compound_blocks=12, experiment_name="DenseH-4B-12blocks",
    )

def config_8b_4blocks() -> ModelConfig:
    return ModelConfig(
        hidden_size=11136, num_attention_heads=87, mlp_inner_size=29696,
        hcs_filter_groups=11136, hcl_filter_groups=11136,
        num_compound_blocks=4, experiment_name="DenseH-8B-4blocks",
    )

def config_8b_8blocks() -> ModelConfig:
    return ModelConfig(
        hidden_size=7936, num_attention_heads=62, mlp_inner_size=21120,
        hcs_filter_groups=7936, hcl_filter_groups=7936,
        num_compound_blocks=8, experiment_name="DenseH-8B-8blocks",
    )

def config_8b_12blocks() -> ModelConfig:
    return ModelConfig(
        hidden_size=6400, num_attention_heads=50, mlp_inner_size=17024,
        hcs_filter_groups=6400, hcl_filter_groups=6400,
        num_compound_blocks=12, experiment_name="DenseH-8B-12blocks",
    )

def config_12b_4blocks() -> ModelConfig:
    return ModelConfig(
        hidden_size=13696, num_attention_heads=107, mlp_inner_size=36480,
        hcs_filter_groups=13696, hcl_filter_groups=13696,
        num_compound_blocks=4, experiment_name="DenseH-12B-4blocks",
    )

def config_12b_8blocks() -> ModelConfig:
    return ModelConfig(
        hidden_size=9728, num_attention_heads=76, mlp_inner_size=25856,
        hcs_filter_groups=9728, hcl_filter_groups=9728,
        num_compound_blocks=8, experiment_name="DenseH-12B-8blocks",
    )

def config_12b_12blocks() -> ModelConfig:
    return ModelConfig(
        hidden_size=7936, num_attention_heads=62, mlp_inner_size=21120,
        hcs_filter_groups=7936, hcl_filter_groups=7936,
        num_compound_blocks=12, experiment_name="DenseH-12B-12blocks",
    )

def config_dev() -> ModelConfig:
    return ModelConfig(
        hidden_size=512, num_attention_heads=4, mlp_inner_size=1376,
        hcs_filter_groups=512, hcl_filter_groups=512, hcm_filter_groups=64,
        num_compound_blocks=4, batch_size=2, num_steps=500,
        max_seq_len=512, experiment_name="DenseH-Dev",
    )

ALL_CONFIGS = {
    "dev":         config_dev,
    "4b-4blocks":  config_4b_4blocks,
    "4b-8blocks":  config_4b_8blocks,
    "4b-12blocks": config_4b_12blocks,
    "8b-4blocks":  config_8b_4blocks,
    "8b-8blocks":  config_8b_8blocks,
    "8b-12blocks": config_8b_12blocks,
    "12b-4blocks": config_12b_4blocks,
    "12b-8blocks": config_12b_8blocks,
    "12b-12blocks":config_12b_12blocks,
}
