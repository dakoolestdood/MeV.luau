# MeV training data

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

Only `user` and `assistant` roles are supported. The instruction-tuning stage masks user
tokens from the loss and learns from assistant response tokens. Review every example for
accuracy, variety, and licensing. Keep a separate held-out evaluation set.

A small starter corpus is useful for smoke tests, not for creating a capable general assistant.
Training from scratch requires a much larger corpus and suitable compute.
