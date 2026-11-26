"""
The contract between the benchmark and a model.

A researcher writes one adapter per model. The adapter describes the model
according to its own published specs; the benchmark does everything else
(data, chip cutting, decoder, training, scoring).

What the benchmark gives the adapter
------------------------------------
forward() receives a float32 tensor of shape [B, T, C, H, W]:
    B  batch size
    T  number of dates (segmentation: 3; change detection: 1 per call)
    C  len(self.bands), in the order the adapter declared
    H  W  self.chip_size

The values are already normalized with the adapter's own mean and std.
Bands the model wants but the data does not have are filled according to
self.band_strategy. Bands the data has but the model does not want are
dropped.

What the adapter gives back
---------------------------
A list of feature maps, one per level, each [B, C_i, h_i, w_i], with
C_i == self.out_channels[i]. The shared decoder (UperNet) consumes them.
Four levels is typical for a ViT (outputs of evenly spaced blocks).

Bands
-----
Always declare bands with their Sentinel-2 IDs (see S2_BANDS below), never
with a model's own names such as BLUE or NIR_NARROW. "NIR" alone is
ambiguous (B08 or B8A); the IDs are not. If the model's code wants its own
names, translate inside build().

Bands available in the benchmark data (Sentinel-2 L2A, 10 m):
    B02, B03, B04, B8A, B11, B12

Normalization
-------------
By default (norm_source = "train_region") the benchmark computes one mean and
std per band from the state's TRAINING region and uses them for every region,
as IBM (Prithvi, TerraMind) and PANGAEA do. Validation and test imagery are
never used. mean and std can then be left as None.

Set norm_source = "pretraining" to use the model's published pretraining
statistics instead; mean and std are then required. The results record which
was used.

Band mismatch
-------------
Preferred order: "subset" if the model's own code supports it, else
"mean_fill" (default; a missing band is 0 after normalization, as PANGAEA's
BandPadding), else "reinit". "zero_fill" feeds raw 0, a large negative value
after normalization, and needs pretraining statistics.

Recipe
------
recipe holds the model's own training settings (decoder, optimizer, lr,
epochs, ...). recipe_cd, if given, overrides individual keys of recipe for
change detection, e.g. {"lr": 1e-4}. Anything left out falls back to
DEFAULT_RECIPE. A run in
"own" mode uses the adapter's recipe; a run in "standard" mode ignores it so
every model trains identically. The results record the full recipe used and
the mode.

Requirements
------------
requires lists the extra packages this model needs (e.g. the library that
distributes it). The benchmark itself does not depend on them.
"""

# Sentinel-2 bands: ID -> (common names, central wavelength in nm).
S2_BANDS = {
    "B01": (["COASTAL_AEROSOL"], 443),
    "B02": (["BLUE"], 490),
    "B03": (["GREEN"], 560),
    "B04": (["RED"], 665),
    "B05": (["RED_EDGE_1"], 705),
    "B06": (["RED_EDGE_2"], 740),
    "B07": (["RED_EDGE_3"], 783),
    "B08": (["NIR", "NIR_BROAD"], 842),
    "B8A": (["NIR_NARROW", "RED_EDGE_4"], 865),
    "B09": (["WATER_VAPOR"], 945),
    "B10": (["CIRRUS"], 1375),
    "B11": (["SWIR_1"], 1610),
    "B12": (["SWIR_2"], 2190),
}

DATA_BANDS = ["B02", "B03", "B04", "B8A", "B11", "B12"]

DECODERS = ["unet", "upernet", "fpn", "linear"]

DEFAULT_RECIPE = {
    "decoder": "upernet",
    "decoder_channels": None,      # decoder's own default
    "optimizer": "adamw",          # "adamw" or "adam"
    "lr": 1e-4,
    "weight_decay": 0.05,
    "scheduler": "cosine",         # "cosine" or "plateau"
    "epochs": 50,
    "batch_size": 8,
    "precision": "16-mixed",
    "freeze_encoder": False,
}

RECIPE_MODES = ["own", "standard"]

NORM_SOURCES = {
    "train_region": "computed by the benchmark from the training region only (default)",
    "pretraining":  "model's published pretraining statistics",
}

BAND_STRATEGIES = {
    "subset":     "use only the bands both sides have; patch embedding sliced",
    "mean_fill":  "missing bands are 0 after normalization (default)",
    "zero_fill":  "missing bands are raw 0 before normalization",
    "reinit":     "patch embedding re-initialized for the data's bands",
}

TEMPORAL_MODES = {
    "native":   "model takes all T dates at once",
    "per_date": "benchmark calls the encoder once per date and "
                "concatenates the features along channels",
}


class Adapter:
    # -- identity -----------------------------------------------------------
    name = None            # short id used on the command line, e.g. "terramind"
    source = None          # where the weights come from (URL, HF repo, registry)

    # -- inputs, from the model's own specs ---------------------------------
    bands = None           # band names the model expects, in its order
    mean = None            # per band, same order and units as the model expects
    std = None
    norm_source = "train_region"  # one of NORM_SOURCES
    chip_size = None       # input height/width in pixels
    temporal = "per_date"  # one of TEMPORAL_MODES
    band_strategy = "mean_fill"  # one of BAND_STRATEGIES, used only on mismatch

    # -- outputs ------------------------------------------------------------
    out_channels = None    # channels of each returned feature level
    feature_layers = None  # optional: which encoder layers forward() returns

    # -- training recipe (optional, overrides DEFAULT_RECIPE) ---------------
    recipe = {}
    recipe_cd = None       # optional: keys that differ for change detection

    # -- environment --------------------------------------------------------
    requires = []          # extra pip packages, e.g. ["terratorch>=1.2.5"]

    def build(self):
        """Create the encoder and load the pretrained weights.

        Return a torch.nn.Module. Called once.
        """
        raise NotImplementedError

    def forward(self, encoder, x):
        """Run the encoder. x is [B, T, C, H, W]; return a list of
        [B, C_i, h_i, w_i] feature maps (see module docstring)."""
        raise NotImplementedError

    def resolved_recipe(self, mode="own", task="seg"):
        """The settings a run actually uses."""
        if mode not in RECIPE_MODES:
            raise ValueError("mode must be one of {}".format(RECIPE_MODES))
        r = dict(DEFAULT_RECIPE)
        if mode == "own":
            r.update(self.recipe)
            if task == "cd" and self.recipe_cd:
                r.update(self.recipe_cd)
        return r

    # -- checked by `benchmark-gfm check` -----------------------------------
    def validate(self):
        required = ["name", "source", "bands", "chip_size", "out_channels"]
        if self.norm_source == "pretraining":
            required += ["mean", "std"]
        missing = [k for k in required
                   if getattr(self, k) is None]
        if missing:
            raise ValueError("adapter {} is missing: {}".format(
                self.name, ", ".join(missing)))
        unknown = [b for b in self.bands if b not in S2_BANDS]
        if unknown:
            raise ValueError("unknown band IDs {}; use Sentinel-2 IDs such as "
                             "B02 or B8A (see S2_BANDS)".format(unknown))
        if self.norm_source not in NORM_SOURCES:
            raise ValueError("norm_source must be one of {}".format(list(NORM_SOURCES)))
        if self.norm_source == "pretraining" and not (
                len(self.bands) == len(self.mean) == len(self.std)):
            raise ValueError("bands, mean and std must have the same length")
        for rec in (self.recipe, self.recipe_cd or {}):
            bad = [k for k in rec if k not in DEFAULT_RECIPE]
            if bad:
                raise ValueError("unknown recipe keys {}; allowed: {}".format(
                    bad, list(DEFAULT_RECIPE)))
            if rec.get("decoder", "upernet") not in DECODERS:
                raise ValueError("decoder must be one of {}".format(DECODERS))
        if self.temporal not in TEMPORAL_MODES:
            raise ValueError("temporal must be one of {}".format(list(TEMPORAL_MODES)))
        if self.band_strategy not in BAND_STRATEGIES:
            raise ValueError("band_strategy must be one of {}".format(list(BAND_STRATEGIES)))
        if self.band_strategy == "zero_fill" and self.norm_source != "pretraining":
            raise ValueError("zero_fill needs norm_source = 'pretraining'")
