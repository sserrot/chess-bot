# Third-Party Notices

This repository is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** (see [LICENSE](LICENSE)). It incorporates or depends on the following open-source projects:

| Project | Version / Commit | License | Usage in this repo | Upstream |
| --- | --- | --- | --- | --- |
| **Maia-3 (`CSSLab/maia3`)** | `1e13597c42d4858b7cfd7cfdae01e297263364b2` | **AGPL-3.0** | Base `Maia3-5M` Chessformer architecture, board tokenization, move vocabulary, and fine-tuning base weights | https://github.com/CSSLab/maia3 |
| **python-chess (`chess`)** | `1.11.2` (`python-chess==1.999`) | **GPL-3.0+** | PGN parsing, legal move generation, SAN/UCI conversion, and board replay in `pipeline/` and `analytics/` | https://github.com/niklasf/python-chess |
| **ONNX Runtime (`onnxruntime`)** | `1.32.0` | **MIT** | Python ONNX validation and optional dynamic INT8 quantization | https://github.com/microsoft/onnxruntime |
| **ONNX Runtime Web (`onnxruntime-web`)** | `1.31.1` | **MIT** | Client-side single-threaded WASM inference in `frontend/` | https://github.com/microsoft/onnxruntime |
| **Apache ECharts** | Vendored (`analytics/templates/vendor/echarts.min.js`) | **Apache-2.0** | Offline interactive charts in `analytics/03_render_html.py` (see `analytics/templates/vendor/echarts.LICENSE.txt`) | https://echarts.apache.org/ |
| **react-chessboard** | `5.12.4` | **MIT** | Interactive chessboard component in `frontend/` | https://github.com/Clariity/react-chessboard |
| **chess.js** | `1.4.0` | **BSD-2-Clause** | Client-side chess rules, move legality, and PGN export in `frontend/` | https://github.com/jhlywa/chess.js |
| **React / React DOM** | `19.3.1` | **MIT** | Frontend UI runtime | https://github.com/facebook/react |
| **PyTorch** | `2.11.0` | **BSD-3-Clause** | Training, evaluation, rollout simulation, and ONNX export | https://github.com/pytorch/pytorch |
| **ONNX** | `1.23.2` | **Apache-2.0** | ONNX graph checking and serialization | https://github.com/onnx/onnx |
| **NumPy / pandas / PyArrow** | `2.5.5` / `3.1.2` / `26.0.1` | **BSD-3-Clause** / **Apache-2.0** | Feature arrays, Parquet game/move tables, and bootstrap intervals | https://numpy.org/ |
| **Jinja2** | `3.1.6` | **BSD-3-Clause** | HTML analytics report templating | https://github.com/pallets/jinja |
| **Vite / Vitest / Playwright** | `6.x` / `5.1.2` / `1.65.1` | **MIT** / **Apache-2.0** | Frontend bundling, unit/parity testing, and browser E2E verification | https://vite.dev/ |

## Key Copyleft & Attribution Notes

- **AGPL-3.0 (`CSSLab/maia3`):** If you host a modified or unmodified version of this application for users over a network, AGPL-3.0 requires offering corresponding source code to users. Configure `VITE_SOURCE_URL` in `frontend/` to expose the footer `Source` link.
- **Apache-2.0 (`Apache ECharts`):** The Apache-2.0 license notice is preserved in the header of `analytics/templates/vendor/echarts.min.js` and accompanied by `analytics/templates/vendor/echarts.LICENSE.txt`.
- **Data source:** Game archives are exported via the public Chess.com Published-Data API by each user for their own account; no Chess.com logos, trademarks, or player archives are distributed in this repository.
