> 아래는 기존 문서 처리 개발 환경에서 보존한 외부 구성요소 고지입니다. Docker 이미지·CI·SBOM 관련 설명은 원래 환경에 대한 기록이며, 이 폴더에서 해당 빌드나 배포를 제공한다는 의미는 아닙니다.

# Third-Party Notices

The Apache-2.0 license in [`LICENSE`](LICENSE) applies only to the original
source code, Docker and Dev Container configuration, adapters, tests, and
documentation in this repository. It does not replace the licenses of the
software, system packages, or model weights installed or downloaded by this
environment.

## Principal components

| Component | Version or reference | License | Inclusion |
|---|---|---|---|
| [Unstructured](https://github.com/Unstructured-IO/unstructured) | `0.25.0` / `c38745b32f5302a38f61245214d77fafff59368f` | [Apache-2.0](https://github.com/Unstructured-IO/unstructured/blob/0.25.0/LICENSE.md) | All profiles |
| [uv](https://github.com/astral-sh/uv) | `0.12.1` | [Apache-2.0 OR MIT](https://github.com/astral-sh/uv#license) | All profiles |
| [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) | Ubuntu 24.04 package | [Apache-2.0](https://github.com/tesseract-ocr/tesseract/blob/main/LICENSE) | `basic`, `advanced` |
| [EasyOCR](https://github.com/JaidedAI/EasyOCR) | `1.7.2` | [Apache-2.0](https://github.com/JaidedAI/EasyOCR/blob/master/LICENSE) | `advanced` |
| [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) and [PaddlePaddle](https://github.com/PaddlePaddle/Paddle) | Pinned by the upstream lock | Apache-2.0 | `advanced`, supported platforms only |
| [DocLayout-YOLO](https://github.com/opendatalab/DocLayout-YOLO) inference package | `0.0.4` | [AGPL-3.0](https://github.com/opendatalab/DocLayout-YOLO/blob/main/LICENSE) | `advanced` with explicit AGPL opt-in only |
| [DocStructBench checkpoint](https://huggingface.co/juliozhao/DocLayout-YOLO-DocStructBench/tree/8c3299a30b8ff29a1503c4431b035b93220f7b11) | Revision `8c3299a` | Model-card metadata says Apache-2.0; no separate LICENSE file was present when reviewed | Runtime download after AGPL opt-in |
| Ubuntu, Poppler, LibreOffice, FFmpeg, and other system packages | Ubuntu 24.04 packages | Various | Profile dependent |
| Python transitive dependencies and other model weights | Pinned by the upstream lock or downloaded at runtime | Various | Profile and model dependent |

Installed Ubuntu packages retain their copyright and license information under
`/usr/share/doc/<package>/copyright`. Python distributions normally retain
their metadata and bundled license files under `/opt/venv/lib/python3.12/site-packages`.

## Models downloaded at runtime

Hugging Face, EasyOCR, and PaddleOCR weights are downloaded only when the
selected model is first used. Their model cards and upstream distribution
terms control their use. A container-image SBOM cannot inventory weights that
are downloaded after the image was built, so review each selected model card
before redistributing a populated model-cache volume.

The DocLayout-YOLO checkpoint metadata does not remove or replace the
AGPL-3.0 obligations of the inference package. The opt-in switch is a technical
safeguard, not legal advice or automatic license compliance.

## SBOM and redistribution

CI generates an SPDX JSON SBOM artifact for each tested Linux amd64 CPU image.
The image also contains this notice and the repository license under
`/usr/share/doc/unstructured-dev/`. Any future registry publishing workflow
must publish an SBOM attestation or equivalent release asset for every image
variant and preserve all third-party license files and notices.

SBOM license fields may contain `NOASSERTION` when upstream package metadata
is incomplete. Review the shipped image and runtime-downloaded model weights
before external redistribution or network-service deployment.
