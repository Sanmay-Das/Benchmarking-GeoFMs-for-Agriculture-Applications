"""
Adapter template. Copy to adapters/<yourmodel>.py and fill in every TODO
from your model's own documentation (paper, model card, repo).

Then run:
    ./benchmark-gfm check --model <yourmodel>
"""

from adapters.base import Adapter


class MyModel(Adapter):
    name = "mymodel"                     # TODO: short id
    source = "TODO"                      # TODO: HF repo, URL or registry name

    bands = ["TODO"]                     # TODO: e.g. ["B02", "B03", "B04", ...]
    mean = [0.0]                         # TODO: pretraining mean per band
    std = [1.0]                          # TODO: pretraining std per band
    chip_size = 224                      # TODO: model input size
    temporal = "per_date"                # TODO: "native" or "per_date"
    band_strategy = "zero_fill"          # TODO: see BAND_STRATEGIES in base.py

    out_channels = [768, 768, 768, 768]  # TODO: channels per feature level

    def build(self):
        # TODO: construct the encoder and load pretrained weights.
        raise NotImplementedError

    def forward(self, encoder, x):
        # x: [B, T, C, H, W], already normalized.
        # TODO: return a list of [B, C_i, h_i, w_i] feature maps.
        raise NotImplementedError


ADAPTER = MyModel
