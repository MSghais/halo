# Halo post-training datasets and evaluation

Choose a trainer by the feedback available for each question. A worked answer supports SFT. Two ranked answers support DPO or SMPO. Several scored answers support offline GRPO. A reliable way to grade new answers makes online reinforcement learning (RL) possible.

The examples below use the same arithmetic problem to show how the rows differ. In a real experiment, assign each problem to one split before generating variants. Keep all its variants together.

## What ships for Ministral 3 8B

The [Ministral 3 guide](../../agent-docs/models/ministral3.md) covers the `ft-mistral` checkpoint `mistralai/Ministral-3-8B-Instruct-2512-BF16`. These are the starting points in this checkout.

| Method | Recipe | Data to supply |
|---|---|---|
| SFT | [Halo full fine-tune](../../examples/sft/ministral3/ministral3-8b-ultrachat-full.yaml) | `HuggingFaceH4/ultrachat_200k@train_sft`, using `messages` |
| SFT with LoRA | Workshop [general](../tracks/mistral/configs/sft_general_ministral3_8b_instruct.yaml) and [math](../tracks/mistral/configs/sft_math_ministral3_8b_instruct.yaml) | The math config reads `open-r1/OpenR1-Math-220k` |
| Preference tuning | [DPO](../../examples/preference/ministral3/dpo-ministral3-8b-tulu3-prefmix.yaml) or [SMPO](../../examples/preference/ministral3/smpo-ministral3-8b-tulu3-prefmix.yaml) | `allenai/llama-3.1-tulu-3-8b-preference-mixture` |
| Offline GRPO | [GSM8K recipe](../../examples/grpo/offline/ministral3/offline-grpo-ministral3-8b-gsm8k.yaml) | Replace the placeholder path with grouped, scored JSONL. Raw GSM8K lacks those groups. |

Halo also supports full-weight synchronization for online and environmental GRPO on this model. These paths require a separate generation server and a suitable config. Ministral 3 refuses `rollout_adapter_sync`. See [rollout servers](../../agent-docs/infrastructure/rollout-servers.md) before allocating GPUs.

## Training rows by method

Each JSONL line is one complete example. Use a list of messages for a conversation, with a role and content on each turn. The meaning of `prompt` changes across trainers.

### SFT teaches a demonstrated response

Store the conversation through the desired assistant reply. Set `conversation_field: messages` for this row. Halo's default SFT column is `prompt`.

```jsonl
{"messages":[{"role":"user","content":"What is 6 × 7?"},{"role":"assistant","content":"6 × 7 = 42."}]}
```

Halo renders the chat template, tokenizes the conversation and learns to predict the target tokens. With `train_on_completions_only: true`, check the assistant marker against the model template. Ministral 3 uses `[/INST]`. For reproducible renders, supply a fixed system message because its default includes the date. Vision SFT uses multimodal message parts and corresponding images. See [SFT and image rows](../../agent-docs/data/dataset-formats.md#sft-vlm).

### DPO, SMPO and reward modeling use pairs

Put shared history in `prompt` and only the alternative replies in `chosen` and `rejected`. Halo can also extract shared history when both alternatives contain it.

```jsonl
{"prompt":[{"role":"user","content":"What is 6 × 7?"}],"chosen":[{"role":"assistant","content":"42"}],"rejected":[{"role":"assistant","content":"48"}]}
```

DPO updates the answering model using a reference policy. SMPO updates it without a reference. Reward modeling trains a separate scorer to rank the chosen answer higher. Use pairs where the preference reflects the skill being tested. If every good answer is longer, length can become a shortcut.

### KTO uses an individual judgment

Each completion gets a Boolean desirability label. This fits feedback where a user rated a single response.

```jsonl
{"prompt":[{"role":"user","content":"What is 6 × 7?"}],"completion":[{"role":"assistant","content":"48"}],"label":false}
```

### Offline GRPO learns from groups scored in advance

Generate several candidates per training prompt, score each one and store the whole group on one line. Each completion is itself a message list. The reward at index i belongs to completion i.

```jsonl
{"prompt":[{"role":"user","content":"What is 6 × 7?"}],"completions":[[{"role":"assistant","content":"42"}],[{"role":"assistant","content":"48"}],[{"role":"assistant","content":"36"}]],"rewards":[1.0,0.0,0.0]}
```

Check equal list lengths and finite scores. Count groups with different rewards. A singleton has zero relative advantage and tied scores provide no preference signal. Splitting a group across lines changes the training objective. Training needs no live generation server.

For candidates that still need scores, keep the reference in an extra `answer` field. [Halo's offline scoring tool](../../human-docs/training-methods/offline-grpo.md) can apply a reward config inside the Halo image.

```bash
halo run score-offline-grpo rewards.yaml --input candidates.jsonl --output scored.jsonl --answer_field answer
```

### Online GRPO generates and grades during training

For RL with verifiable rewards (RLVR), store the question and ground truth separately. Configure `prompt_field` and `answer_field` if the names differ. Halo accepts a string or message list for the prompt.

```jsonl
{"prompt":"What is 6 × 7? Put the final value in \\boxed{}.","answer":"42"}
```

The current policy generates several replies. A grader scores them and GRPO uses within-group differences to update the policy. The [default accuracy term](../../human-docs/training-methods/online-grpo.md) checks the last boxed answer. Test the grader on correct, incorrect and malformed outputs first. A citation task needs a different grader. Halo drops prompts over `max_prompt_length`.

### Environmental GRPO learns through interactions

For a multi-turn tool task, provide the initial prompt and any fields required by the environment. Include `answer` when the environment checks a reference. This illustrative row assumes an environment that can look up an order and verify the result.

```jsonl
{"prompt":[{"role":"user","content":"Look up order A17 and report its status."}],"answer":"shipped"}
```

The environment supplies tool observations and scores the trajectory. The row alone cannot implement the lookup. Define the starting state, available tools, success condition and turn limit. See [async GRPO with environments](../../human-docs/training-methods/async-grpo-environments.md).

### Other Halo methods

| Method | Input | Learning target |
|---|---|---|
| Teacher distillation | SFT conversations plus a configured teacher model | Match the teacher's predictions |
| Self-distillation | SFT conversations plus a privileged answer field | Learn from a teacher view that can see the hint |
| Online SDPG | Online GRPO prompt and answer | Use the privileged answer while learning from fresh generations |
| Classification | Conversation or configured text column with `label` as a string or list of strings | Predict one or more classes |
| Embedding | Ordered text pairs, triplets or scored pairs | Learn similarity or retrieval rankings. Column order matters. |
| Continued pretraining | Raw text tokenized offline with `prepare-dataset --mode text` | Predict the next token across documents |

The [method selector](../../human-docs/choosing-a-method.md) lists launch names. Check [dataset formats](../../agent-docs/data/dataset-formats.md) and [embedding layouts](../../agent-docs/training-methods/embedding.md) before converting a source.

## From raw sources to a Halo run

1. Pick sources in the [active catalog](../datasets/catalog.yaml). Entries in `candidates/` are inventory. Exclude every `train_policy: never` source from training, including candidate generation and distillation.
2. Split by the source of the information, such as document, problem family or conversation. Remove exact and near duplicates across splits before creating demonstrations, preference pairs or rollouts.
3. Convert rows into the target schema. The [workshop data tools](../datasets/README.md) include converters for instruction and math sources. Inspect roles, empty answers, column types, token lengths and examples after rendering. Keep the final evaluation references out of prompts.
4. Point the YAML at local JSONL or Parquet, a Hub dataset such as `org/name:config@train`, or S3. For large SFT corpora, [offline preparation](../../agent-docs/data/dataset-preparation.md) can tokenize, pack and shard once. Raw rows are simpler during development.
5. Check a small run before scaling. From `posttrain/`, these commands check the math data and preview the launcher. They do not train a model.

```bash
uv run --group local python datasets/validate.py --domain math --method sft -n 200
python scripts/launch_halo.py --method sft --config sft_math_ministral3_8b_instruct.yaml --max-steps 10 --dry-run
```

For a training-only JSONL file, the following fragment reserves 5% for validation.

```yaml
dataset: posttrain/datasets/out/my_task/train.jsonl
conversation_field: messages
test_size: 0.05
```

**Protect curated splits.** Halo uses `test`, then `validation` if no test exists. Setting `test_size` on an already split raw dataset recombines and repartitions the rows. Omit it to preserve the split. Without a holdout or explicit split size, the first 100 training examples can serve as a placeholder. They cannot establish generalization. Keep the final benchmark outside this loader.

When mixing sources, `dataset_ratio` is the fraction kept from each source. A ratio of 0.5 keeps half that source. The resulting share of the combined corpus depends on source sizes. Check that required columns survive schema normalization across every split.

## Evaluation datasets

Use three distinct sets. Training updates weights. Validation guides development and checkpoint selection. A frozen test set measures the final model against the base.

| Training method | Validation during training | Independent evaluation |
|---|---|---|
| SFT or distillation | Held-out conversations and token loss | Generate from unseen questions. Score correctness, formatting or citations. |
| DPO, SMPO or KTO | Held-out pairs or labeled replies | Compare generated replies on fresh prompts with a fixed rubric and blinded order. |
| Reward modeling | Held-out preferred and rejected replies | Measure how often the scorer ranks the preferred reply higher. |
| Offline GRPO | Held-out scored groups | Generate fresh answers and grade them independently of stored candidates. |
| Online GRPO | New prompts with grader references | Report single-sample accuracy or success at a fixed sample count. |
| Environmental GRPO | Unseen initial states and tasks | Run full episodes with identical tool access, budgets and success checks. |

### Example of a standalone generation test

An evaluator can use this simple schema if its reader maps the fields accordingly. Only `question` reaches the model. The scorer keeps `target` and compares it with the parsed generation.

```jsonl
{"id":"heldout-001","question":"A box has 9 rows of 8 tiles. How many tiles are there?","target":"72"}
```

Halo has no universal standalone benchmark schema. The evaluator defines the mapping. Three examples in this checkout show the difference.

- [Math smoke check](../tracks/mistral/evals/math-smoke.yaml) uses the GSM8K task with a 50-example limit. Use it to check the pipeline only.
- [French banking](../hub/tasks/fr_regulated/banking_fr.yaml) uses held-out documents. Its [reader](../hub/tasks/fr_regulated/utils.py) sends the first message and uses the last message as the target. Preserve metadata such as `doc_id`, `label_type`, `citation_ids` and `support_span` for scoring. Sending the full conversation would reveal the answer.
- [Environment evaluation](../../agent-docs/training-methods/async-grpo/evaluation.md) runs episodes against a served model. Report the sample count alongside success. Success at k counts a prompt solved if any of k valid attempts succeeds.

For the competition, provide one evaluation command that can score either checkpoint. Freeze dataset versions, task prompts, decoding settings, seeds, sample counts and scoring code. Report base and trained scores on the same held-out items plus a general regression check. Keep the final test items out of reward design and checkpoint selection.
