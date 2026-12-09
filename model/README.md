# Model Bundle Directory

Copy these three files from your Colab-exported `model_bundle_v32.zip` into this directory:

1. `lm_pack.json.gz`
2. `bpe_tokenizer.json`
3. `reranker_bpe_int8.onnx`

### GitHub Pages Note

Commit these files directly to Git (~12.7 MB total). Do **not** use Git LFS, because GitHub Pages serves Git LFS pointer text files instead of the underlying binary files, which prevents the browser Web Worker from loading the model.
