# Training data

Place your UTF-8 plain-text corpus here as `source.txt`, or a JSONL conversation corpus as `source.jsonl`. These local data files are ignored by Git.

Prepare it with:

```bash
cd model
python prepare_data.py --input ../data/source.txt --output ../data/train.txt
```

For JSONL, each line should be an object containing a `messages` array, with each message using `role` (`user` or `assistant`) and `content` (text).

Use only text you created, public-domain material, or material whose license explicitly permits your intended training use. Keep private, personal, copyrighted-without-permission, and secret information out of the dataset. A small or repetitive corpus will produce repetitive, low-quality output; the first checkpoint is only a learning experiment.
