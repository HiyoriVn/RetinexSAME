import torch
import torch.nn as nn
import torch.nn.functional as F

class V6LearnableFusion(nn.Module):
    """Input is aligned RGB float32 Low and frozen V4, NCHW in [0,1]."""
    def __init__(self):
        super().__init__()
        self.register_buffer('luma_weights',torch.tensor([.2126,.7152,.0722]).view(1,3,1,1),persistent=False)
        self.trunk=nn.Sequential(nn.Conv2d(12,32,3,padding=1),nn.SiLU(),
                                 nn.Conv2d(32,32,3,padding=1),nn.SiLU(),
                                 nn.Conv2d(32,32,3,padding=1),nn.SiLU(),
                                 nn.Conv2d(32,16,3,padding=1),nn.SiLU())
        self.head=nn.Conv2d(16,2,1)
        nn.init.normal_(self.head.weight,mean=0.,std=1e-4)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([-4.,0.]))

    @staticmethod
    def local_mean(x):
        return F.avg_pool2d(F.pad(x,(2,2,2,2),mode='reflect'),5,stride=1)

    def features(self,low,v4):
        if low.shape!=v4.shape or low.ndim!=4 or low.shape[1]!=3 or min(low.shape[-2:])<=2:
            raise ValueError('Expected aligned NCHW RGB with spatial dimensions >2')
        low_y=(low*self.luma_weights).sum(1,keepdim=True)
        v4_y=(v4*self.luma_weights).sum(1,keepdim=True)
        low_base=self.local_mean(low_y); v4_base=self.local_mean(v4_y)
        low_hf=low_y-low_base; v4_hf=v4_y-v4_base
        darkness=((low_base-.025)/.12).clamp(0,1)
        noise=self.local_mean(low_hf.abs())
        reliability=darkness*(1-noise/.035).clamp(0,1)
        normalized=low_hf/low_base.clamp_min(.065)
        present=(normalized.sign()*v4_hf).clamp_min(0)
        aligned=(v4_hf.abs()<.005)|(normalized*v4_hf>=0)
        missing=(normalized.abs()*v4_base.clamp_min(.065)-present-.002).clamp_min(0)
        proposal=.018*torch.tanh(normalized.sign()*missing/.018)*aligned
        features=torch.cat([low,v4,low_y,v4_y,v4_base,v4_hf,proposal,reliability],1)
        return features,v4_y,proposal,reliability

    def forward(self,low,v4,return_maps=False):
        features,y,proposal,reliability=self.features(low,v4)
        logits=self.head(self.trunk(features))
        gate=torch.sigmoid(logits[:,:1])
        tone=.04*torch.tanh(logits[:,1:2])*(4*y*(1-y))
        residual=gate*reliability*proposal+tone
        lower=-v4.amin(dim=1,keepdim=True)
        upper=1-v4.amax(dim=1,keepdim=True)
        correction=torch.minimum(torch.maximum(residual,lower),upper)
        result=v4+correction
        if return_maps:
            return result,dict(features=features,gate=gate,detail_proposal=proposal,tone=tone,reliability=reliability,correction=correction)
        return result

