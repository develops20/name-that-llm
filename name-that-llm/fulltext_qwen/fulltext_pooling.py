"""Keep eight pooled readouts, without retaining every layer's token states."""
from contextlib import nullcontext
import torch
from torch import nn

class MeanPoolHooks:
    def __init__(self,model,depths,norms,attention_mask):
        assert isinstance(model.norm,nn.Identity)
        assert len(depths)==len(norms)
        self.model,self.depths,self.norms=model,list(depths),norms
        self.mask=attention_mask.unsqueeze(-1).float();self.den=self.mask.sum(1)
        assert (self.den>0).all()
        self.values,self.handles={},[]
    def hook_for(self,depth,norm):
        def hook(module,inputs,output):
            assert isinstance(output,torch.Tensor) and output.ndim==3
            assert output.shape[:2]==self.mask.shape[:2] and depth not in self.values
            context=torch.autocast('cuda',enabled=False) if output.is_cuda else nullcontext()
            with context:self.values[depth]=norm((output.float()*self.mask).sum(1)/self.den)
        return hook
    def __enter__(self):
        for depth,norm in zip(self.depths,self.norms):
            assert 1<=depth<=len(self.model.layers)
            self.handles.append(self.model.layers[depth-1].register_forward_hook(self.hook_for(depth,norm)))
        return self
    def __exit__(self,*args):
        for handle in self.handles:handle.remove()
        self.handles.clear()
    def features(self):
        assert set(self.values)==set(self.depths)
        return torch.cat([self.values[depth] for depth in self.depths],dim=-1)
