# shellcheck shell=bash disable=SC2034
# Qwen3.5-4B model settings, sourced through MODEL_FILE by examples/rl/run_stage1.sh and examples/eval/*.sh.
# Uses vLLM's stock Qwen3.5 model for rollout and FlashAttention 2 + portable Qwen3.5 training kernels for FSDP2.
MODEL_REPO=Qwen/Qwen3.5-4B
MODEL_REVISION=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
MODEL_MODULES=turborua.models.qwen3_5.tool_parser
GPUS_PER_NODE=${GPUS_PER_NODE:-4}
TP=${TP:-1}
# Evaluation default: 32 sessions per replica (examples/rl/run_stage1.sh overrides to 16)
SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-32}
# Evaluation per-turn token cap (examples/eval; 0: none): successful turns stay under 35,000, longer ones are runaway
EVAL_TURN_TOKENS=${EVAL_TURN_TOKENS:-64000}
# Share of a rollout GPU's memory vLLM takes (examples/rl/run_stage1.sh overrides to 0.90)
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.85}
# Draft tokens of the model's own MTP layer per decoding step (0: none, the default): vLLM's rejection sampling keeps
# the policy's distribution; the layer is not trained, carried over from the base model on export
MTP_TOKENS=${MTP_TOKENS:-0}

model_image_tokens() { echo $(((($1 + 16) / 32) * (($2 + 16) / 32))); }

MODEL_ARGS=(
  +qwen3_5=config
  actor_rollout_ref.model.path="$MODEL"
  actor_rollout_ref.model.trust_remote_code=True
  +data.apply_chat_template_kwargs.enable_thinking=true
)
MODEL_ROLLOUT_ARGS=(
  actor_rollout_ref.rollout.tensor_model_parallel_size="$TP"
  '+actor_rollout_ref.rollout.custom.lmcache={enable: false}'
  actor_rollout_ref.rollout.standalone_gpu_memory_utilization="$GPU_MEMORY_UTILIZATION"
)
if [ "$MTP_TOKENS" != 0 ]; then
  # the replicas load MODEL's weights: the actor's, which the trainer sends over, do not hold the MTP layer
  MODEL_ROLLOUT_ARGS+=(
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config={method:mtp,num_speculative_tokens:$MTP_TOKENS}"
    actor_rollout_ref.rollout.load_format=auto
  )
fi
# FlashAttention 2 and the portable Qwen3.5 training kernels; a whole long trajectory per micro-batch, with checkpoint
# inputs and AdamW states on the host during the forward/backward pass
MODEL_TRAINING_ARGS=(
  +actor_rollout_ref.model.override_config.attn_implementation=flash_attention_2
  actor_rollout_ref.model.gradient_checkpointing_retain_attention=false
  actor_rollout_ref.model.use_liger=false
  actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=1
  actor_rollout_ref.actor.fsdp_config.fsdp_size="${TRAINER_GPUS_PER_NODE:-2}"
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$MAX_MODEL_LEN"
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$MAX_MODEL_LEN"
  actor_rollout_ref.actor.fsdp_config.param_offload=false
  actor_rollout_ref.model.enable_activation_offload=true
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=true
  actor_rollout_ref.actor.fsdp_config.optimizer_offload_step=true
  '+transfer_queue.backend.SimpleStorage.required_node_resource=trainer'
  transfer_queue.backend.SimpleStorage.num_data_storage_units=4
)
# General-capability evaluation servers (examples/eval/eval_general.sh): reasoning parser and Mamba cache alignment
MODEL_SERVER_ARGS=(
  --reasoning-parser qwen3
  --mamba-cache-mode align
)
