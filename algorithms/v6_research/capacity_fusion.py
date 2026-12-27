import torch
from v6_learnable_fusion import V6LearnableFusion

class CapacityFusion(V6LearnableFusion):
    def __init__(self,tone_bound=.04):
        super().__init__()
        self.tone_bound=float(tone_bound)

    def forward(self,low,v4,return_maps=False):
        _,maps=super().forward(low,v4,return_maps=True)
        tone=maps['tone']*(self.tone_bound/.04)
        residual=maps['gate']*maps['reliability']*maps['detail_proposal']+tone
        correction=torch.minimum(torch.maximum(residual,-v4.amin(1,keepdim=True)),1-v4.amax(1,keepdim=True))
        result=v4+correction
        if return_maps:
            maps.update(tone=tone,correction=correction)
            return result,maps
        return result
