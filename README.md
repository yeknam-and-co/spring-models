# spring-models

Model files that Spring (yekboard) downloads, kept here so the download is public.

## texteller-onnx release

TexTeller by OleehyO (https://github.com/OleehyO/TexTeller), the Hugging Face
model OleehyO/TexTeller at commit 7b96df06b9d81cdb129c3bef68b7250bc3e2b0ea,
licensed Apache-2.0 (see LICENSE). Its ONNX encoder and merged decoder were
quantized to 8 bits (onnxruntime quantize_dynamic, QInt8, MatMul and Gemm only)
by yekboard's `.github/workflows/math-reader-texteller.yml`. Nothing else was
changed.

SHA-256:

    d5918a599aa3cb3e1e9e89ad194c77d07c58fdae4e5255b797fd7174b2fc9740  encoder_model.onnx
    0de0291c4f3aded690c9d19cc3969a4718a87a66741f018065a540f04a0705c6  decoder_model_merged.onnx
    3fd70ac72edab8213b7dd13271b3c69b6c2252ab3e04f8045939dad0847309be  tokenizer.json

## texteller/ (Git LFS)

TexTeller 3.0 (by OleehyO, Apache-2.0, see LICENSE) as ONNX at int8 and q4, built by `.github/workflows/texteller-builds.yml` (scripts/texteller_build.py)
from the official ONNX export in the Hugging Face model OleehyO/TexTeller at
commit 7b96df06b9d81cdb129c3bef68b7250bc3e2b0ea. int8 is onnxruntime quantize_dynamic;
q4 is MatMulNBits with blocks of 32. No weights were retrained. Sizes and
SHA-256 sums are in `texteller/models.json`. Spring's browsers download them
from media.githubusercontent.com, which allows any site. The fp32 build isn't
copied: Spring downloads the official file from Hugging Face.
