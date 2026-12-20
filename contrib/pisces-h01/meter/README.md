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
