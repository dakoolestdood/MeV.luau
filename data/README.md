# MeV training data

MeV V1 is **English-first**. The byte tokenizer can represent any UTF-8 text, but the initial
training and evaluation corpus should focus on clear, varied English.

Only add text you created or have permission to use. Do not include private chats, personal
records, credentials, or copyrighted text without a suitable license.

## Base language-model corpus

Place UTF-8 plain text at `data/source.txt`, then run:

```bash
python model/prepare_data.py --input data/source.txt --output data/train.txt
```

## Instruction examples

Use UTF-8 JSONL at `data/instructions.jsonl`. Each line contains one conversation:

```json
{"messages":[{"role":"user","content":"Explain what a variable is."},{"role":"assistant","content":"A variable is a named place to store a value..."}]}
```

Only `user` and `assistant` roles are supported. Instruction tuning masks user tokens from
the loss and learns from assistant response tokens. Review every example for correctness,
diversity, and licensing. Include programming, science, mathematics, writing, everyday
questions, explanations, and multi-turn dialogue. Avoid making every answer use the same
template or length.

## Evaluation

Keep a separate held-out English text file that is never included in training. After
pretraining, run:

```bash
python model/evaluate.py --checkpoint checkpoints/mev-base.pt --data data/validation.txt
```

Do not use the same examples for training and evaluation. Loss/perplexity are useful signals,
but human review is still needed to assess usefulness and factual accuracy.

A tiny starter corpus can verify the pipeline but cannot create a capable general assistant.
Training from scratch requires a large, varied corpus and suitable compute, preferably a GPU.
