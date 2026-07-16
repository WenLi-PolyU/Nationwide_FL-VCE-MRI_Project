#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from HiNet_SynthModel_OutOnly import LatentSynthModel
#from HiNet_SynthModel import LatentSynthModel
from config import opt
import fire

    
def train(**kwargs):
    
    opt.parse(kwargs)
    
    SynModel = LatentSynthModel(opt=opt)
    SynModel.train() 
    

def test(**kwargs):
    
    opt.parse(kwargs)
    SynModel = LatentSynthModel(opt=opt)
    #SynModel.test(epochs) 
    SynModel.test(100)
   
if __name__ == '__main__':
    #fire.Fire()
    train()
    test()
