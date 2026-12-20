# Local context counters

The managed Python process has no tokenizer service, model weights or package
manager. It reads only compressed merge data. The two tables use the MIT
terms in [LICENSE.o200k](LICENSE.o200k) and [LICENSE.flash](LICENSE.flash).

* `o200k_base.tiktoken` is the [OpenAI reference](https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken).
  This checkout used the rank data from `js-tiktoken@1.0.21` after the direct
  download was unavailable. Reconstruction matched the SHA-256 in
  [tiktoken](https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py).
* `deepseek-v4.json` is the [DeepSeek-V4-Flash tokenizer](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/resolve/main/tokenizer.json).
  The JSON is parsed as data. No repository code is executed.

Run `python3 meter/pack.py SOURCE_DIR DESTINATION_DIR` with existing directories.
The packer requires the exact source digests listed in `pack.py`, checks
contiguous ranks and writes zlib byte records. Each record begins with a byte
length, plus the left operand length for Flash. The runtime checks SHA-256
on the decompressed tables and their number of records. The compressed bytes
can vary with zlib version.

These are local estimates for untrusted text, including literal special-token
spellings. The client cannot establish a hosted model's private serialization,
actual accounting or cache state from these files. Provider receipts remain
separate from estimates and operator authorizations.

## Reproduce the local calibration

Only the offline comparison uses optional packages. Install `tiktoken==0.14.0`
and `tokenizers==1.0.0` in a disposable environment. With the two original
files in SOURCE_DIR, from contrib/pisces-h01 run

```sh
python3 -B meter/calibrate.py SOURCE_DIR > /tmp/pisces-calibration.json
diff -u meter/calibration.json /tmp/pisces-calibration.json
python3 -B -m unittest discover -s tests -p test_meter.py
```

The stored [result](calibration.json) includes digests, the generator seed,
encoder versions and the interpreter's Unicode database version. The 47
synthetic strings include Chinese prose, source, nested JSON, mixed scripts,
emoji, multibyte combining sequences and very long runs. All 47 o200k counts
and 46 Flash counts matched. On one alternating 20,000-character run the
bounded-heap Flash counter returned 10,002 where the reference returned
10,001. Large indivisible pieces use scalar-aligned blocks with a 15 KiB
target. Whitespace and repeated fragments need no unbounded merge heap.

Agreement on this corpus cannot bound errors for other texts or hosted chat
templates. The runtime measures decoded messages, tool schemas and protocol
history, reserves 2% of estimated input plus framing and the configured
output allowance, then checks the authorized target and any lower verified
limit. Wire bytes are a separate resource. Never substitute this calibration
for a provider usage receipt, model-window probe or hit counter.
