"""Adaptive fixed equal-probability fusion; four independent C=1 linear heads."""
from __future__ import annotations
import numpy as np
from .estimators import Head,EstimatorAdapter,MethodBlocked
from .extended_features import WIDTHS


class FourEncoderFusion(Head):
    def set_params(self,**parameters):
        if 'C' in parameters:
            raise ValueError('D38 fixes all four heads at C=1; a scalar C override is unsupported')
        return super().set_params(**parameters)

    def _blocks(self,X):
        X=np.asarray(X,dtype=np.float32)
        if X.ndim!=2 or X.shape[1]!=sum(WIDTHS) or not np.isfinite(X).all():
            raise MethodBlocked('blocked_dependency: D38 requires finite XLS-R/WavLM/Whisper/Qwen blocks of widths2048/1536/1536/2048')
        return np.split(X,np.cumsum(WIDTHS)[:-1],axis=1)

    def fit(self,X,y):
        y=self._y(y);blocks=self._blocks(X)
        if len(blocks[0])!=len(y):raise ValueError('D38 training features/labels are misaligned')
        self.models_=[EstimatorAdapter(self.n_classes,self.seed,'logistic',C=1).fit(block,y) for block in blocks]
        self.n_features_in_=sum(WIDTHS)
        self.fusion_policy_='Four independent train-only scalers/C1 balanced logistic heads; fixed equal probability mean'
        return self

    def predict_proba(self,X):
        if not hasattr(self,'models_'):raise ValueError('D38 must be fitted before prediction')
        blocks=self._blocks(X);probabilities=[]
        for model,block in zip(self.models_,blocks):
            p=np.asarray(model.predict_proba(block),dtype=float)
            columns=np.asarray(model.model_.classes_,dtype=int)
            if set(columns)!=set(self.classes_):raise ValueError('D38 head class columns differ from training labels')
            aligned=np.zeros((len(block),self.n_classes));aligned[:,columns]=p;probabilities.append(aligned)
        return np.mean(probabilities,axis=0)
