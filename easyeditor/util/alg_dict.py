from ..models.rome import ROMEHyperParams, apply_rome_to_model
from ..models.memit import MEMITHyperParams, apply_memit_to_model
from ..models.ft import FTHyperParams, apply_ft_to_model
from ..models.pmet import PMETHyperParams, apply_pmet_to_model
from ..models.pmet_merge import PMET_MergeHyperParams, apply_pmet_merge_to_model
from ..models.melo import MELOHyperParams, apply_melo_to_model
from ..models.memit_merge import MEMIT_MergeHyperParams, apply_memit_merge_to_model
from ..models.alphaedit import AlphaEditHyperParams, apply_AlphaEdit_to_model
ALG_DICT = {
    'ROME': apply_rome_to_model,
    'MEMIT': apply_memit_to_model,
    "FT": apply_ft_to_model,
    'PMET': apply_pmet_to_model,
    'MEMIT-Merge': apply_memit_merge_to_model,
    'PMET-Merge': apply_pmet_merge_to_model,
    "AlphaEdit": apply_AlphaEdit_to_model,
}

# ALG_MULTIMODAL_DICT = {
# }

# PER_ALG_DICT = {
#     "IKE": apply_ike_to_per_model,
#     "MEND": MendPerRewriteExecutor().apply_to_model,
# }

# DS_DICT = {
#     "cf": CounterFactDataset,
#     "zsre": ZsreDataset,
# }

# MULTIMODAL_DS_DICT = {
#     "caption": CaptionDataset,
#     "vqa": VQADataset,
# }

# PER_DS_DICT = {
#     "personalityEdit": PersonalityDataset
# }
# Safety_DS_DICT ={
#     "safeEdit": SafetyDataset
# }