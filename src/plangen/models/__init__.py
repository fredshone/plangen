"""Plan models.

Each model is a subpackage with a pure-torch `network` module (including its
`Sampler`) and a Lightning `module` (a `PlanModel`: loss and training).
Samplers are registered here by model name so that bundles and checkpoints can
be loaded without the training stack. `template` is a stub to copy.
"""

from plangen.models.ar_rnn.network import ARRNNNet
from plangen.models.ar_transformer.network import ARTransformerNet
from plangen.models.cvae.network import PriorDecoder
from plangen.models.masked_diffusion.network import MaskedDiffusionNet
from plangen.models.sampler import Sampler
from plangen.models.template.network import TemplateNet

SAMPLERS: dict[str, type[Sampler]] = {
    "template": TemplateNet,
    "ar_transformer": ARTransformerNet,
    "ar_rnn": ARRNNNet,
    "cvae": PriorDecoder,
    "masked_diffusion": MaskedDiffusionNet,
}
