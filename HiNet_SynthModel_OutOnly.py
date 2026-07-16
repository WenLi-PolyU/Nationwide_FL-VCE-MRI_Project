#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import torch
import torch.nn as nn
import numpy as np

import time
import datetime

from torch.utils.data import DataLoader

#from models import *
#from fusion_models import *  # revise in 09/03/2019
from dataset import MultiModalityData_load
from funcs.utils import *
import torch.nn as nn
import scipy.io as scio
from torch.autograd import Variable
import torch.autograd as autograd
#import IVD_Net as IVD_Net
import model.syn_model_OutOnly as models
import model.u2net as u2net
import copy
import glob
from torchsummary import summary

cuda = True if torch.cuda.is_available() else False
torch.backends.cudnn.benchmark = True
FloatTensor   = torch.cuda.FloatTensor if cuda else torch.FloatTensor
LongTensor    = torch.cuda.LongTensor if cuda else torch.LongTensor


class LatentSynthModel():
    
    ########################################################################### 
    
    def __init__(self,opt):
        
        self.opt         = opt  
        self.generator   = models.Multi_modal_generator(1,1,64)
        #self.generator   = u2net.U2NET(1,1)
        self.discrimator = models.Discriminator()
        
        if opt.use_gpu: 
            self.generator    = self.generator.cuda()
            self.discrimator  = self.discrimator.cuda()
                      
        if torch.cuda.device_count() > 1:
            self.generator    = nn.DataParallel(self.generator,device_ids=self.opt.gpu_id)
            self.discrimator  = nn.DataParallel(self.discrimator,device_ids=self.opt.gpu_id)

    ########################################################################### 
    def train(self):   
        
        if not os.path.isdir(self.opt.save_path+'/'+'task_'+str(self.opt.task_id)+'/'):
            mkdir_p(self.opt.save_path+'/'+'task_'+str(self.opt.task_id)+'/')
        
        logger = Logger(os.path.join(self.opt.save_path+'/'+'task_'+str(self.opt.task_id)+'/'+'run_log.txt'), title='')
        logger.set_names(['Run epoch','D Loss', 'G Loss'])
        #
        self.generator.apply(weights_init_normal)
        self.discrimator.apply(weights_init_normal)
        print('weights_init_normal')
                
        # Optimizers
        optimizer_D     = torch.optim.Adam(self.discrimator.parameters(), lr=self.opt.lr,betas=(self.opt.b1, self.opt.b2))
        optimizer_G     = torch.optim.Adam(self.generator.parameters(),lr=self.opt.lr,betas=(self.opt.b1, self.opt.b2))

        # Learning rate update schedulers
        lr_scheduler_G  = torch.optim.lr_scheduler.LambdaLR(optimizer_G, lr_lambda=LambdaLR(self.opt.epochs, 0, self.opt.decay_epoch).step)
        lr_scheduler_D  = torch.optim.lr_scheduler.LambdaLR(optimizer_D, lr_lambda=LambdaLR(self.opt.epochs, 0, self.opt.decay_epoch).step)
            
        # Lossesgenerator
        criterion_GAN   = nn.MSELoss()
        criterion_identity = nn.L1Loss()
        if self.opt.use_gpu:
            criterion_GAN = nn.MSELoss().cuda()
            criterion_identity = nn.L1Loss().cuda()

        # Load data        
        train_data   = MultiModalityData_load(self.opt,train=True)
        train_loader = DataLoader(train_data,batch_size=self.opt.batch_size,shuffle=True)

        batches_done = 0
        prev_time    = time.time()
        # ---------------------------- *training * ---------------------------------
        for epoch in range(self.opt.epochs):      
            for ii, inputs in enumerate(train_loader):
                # define diferent synthesis tasks
                [x1,x2,x3] = model_task(inputs,self.opt.task_id) # train different synthesis task
                fake = torch.zeros([1, 1, 14, 14], requires_grad=False)
                valid = torch.ones([1, 1, 14, 14], requires_grad=False)
                if self.opt.use_gpu:
                    fake = fake.cuda()
                    valid = valid.cuda()
                              
                ###############################################################                     
                if self.opt.use_gpu:
                    x1   = x1.cuda()
                    x2   = x2.cuda()
                    x3   = x3.cuda()
                    
                x_fu = torch.cat([x1,x2],dim=1)

                # ----------------------
                #  Train generator
                # ----------------------
                optimizer_G.zero_grad()

                x_fake = self.generator(x_fu)
                
                # Identity loss
                loss_re = criterion_identity(x_fake, x3)
                # gan loss 
                loss_GAN = criterion_GAN(self.discrimator(x_fake), valid) 
                            
                # total loss
                loss_G = loss_GAN + 100*loss_re
                loss_G.backward(retain_graph=True)

#-------------------------------------------------------------------------------------
                optimizer_D.zero_grad()
                # Real loss
                loss_real = criterion_GAN(self.discrimator(x3), valid)
                loss_fake = criterion_GAN(self.discrimator(x_fake), fake)
                # Total loss
                loss_D = (loss_real + loss_fake) / 2
                loss_D.backward(retain_graph=True)

                optimizer_D.step()
                optimizer_G.step()
#-------------------------------------------------------------------------------------
                
                # time
                batches_left = self.opt.epochs * len(train_loader) - batches_done
                time_left = datetime.timedelta(seconds=batches_left * (time.time() - prev_time) / self.opt.n_critic)
                prev_time = time.time()
                    
                    #print('Epoch:', epoch, '| D_loss: %.6f' % loss_D.item(),'| G_loss: %.6f' % loss_G.item())
                if ii%50 == 0:
                
                    print('\r[Epoch %d/%d]:' % (epoch, self.opt.epochs),'[Batch %d/%d]:' % (ii, len(train_loader)), '| D_loss: %.6f' % loss_D.item(), '| G_loss: %.6f' % loss_G.item(),'ETA: %s' %time_left)
            
                batches_done += 1
   
            # Update learning rates
            lr_scheduler_G.step()
            lr_scheduler_D.step()

            logger.append([epoch, loss_D.item(), loss_G.item()])
            
            # Save model checkpoints
            if epoch > 0 and (epoch) % self.opt.checkpoint_interval == 0:
                
                torch.save(self.generator.state_dict(),  self.opt.save_path+'/'+'task_'+str(self.opt.task_id)+'/generator_%d.pkl' % (epoch))
                torch.save(self.discrimator.state_dict(),self.opt.save_path+'/'+'task_'+str(self.opt.task_id)+'/discrimator_%d.pkl' % (epoch))

    ###########################################################################
    def test(self,ind_epoch): 
        ### Load weights...
        self.generator.load_state_dict(torch.load(self.opt.save_path+'task_'+str(self.opt.task_id)+'/'+ 'generator_'+str(ind_epoch)+'.pkl',map_location=torch.device('cpu')),strict=False)
        ### Load data...        
        te_data   = MultiModalityData_load(self.opt,train=False,test=True)
        te_loader = DataLoader(te_data,batch_size=self.opt.batch_size,shuffle=False)
        
        for ii, inputs in enumerate(te_loader): 
            T1d_cur_path = str(inputs[3])
            T2d_cur_path = str(inputs[4])
            T1c_cur_path = str(inputs[5])
            # print(T1d_cur_path)
            # print(T2d_cur_path)
            # print(T1c_cur_path)

            [x_in1, x_in2, x_out] = model_task(inputs,self.opt.task_id)
            x_fusion   = torch.cat([x_in1,x_in2],dim=1)      
            if self.opt.use_gpu:
                x_fusion     = x_fusion.cuda()
            pred_out = self.generator(x_fusion)  

            input_1_images, input_2_images, pred_images,real_images = prediction_syn_results(x_in1,x_in2,pred_out,x_out)
            
            path_l_npy = self.opt.save_path+'npy/'+T1d_cur_path.split('\\')[-5]
            # print(path_l_npy)
            # print(T1d_cur_path.split('\\'))
            #--- T1d ---#
            os.makedirs(path_l_npy + '/input_1',exist_ok=True)
            name = T1d_cur_path.split('\\')[-1].rsplit('.',1)[0]
            np.save(path_l_npy + '/input_1/'+ name +'.npy',input_1_images)
            #--- T2d ---#
            os.makedirs(path_l_npy + '/input_2',exist_ok=True)
            name = T2d_cur_path.split('\\')[-1].rsplit('.',1)[0]
            np.save(path_l_npy + '/input_2/'+ name +'.npy',input_2_images)
            #--- real ---#
            os.makedirs(path_l_npy + '/real',exist_ok=True)
            name = T1c_cur_path.split('\\')[-1].rsplit('.',1)[0]
            np.save(path_l_npy + '/real/'+ name +'.npy',real_images)
            #--- pred ---#
            os.makedirs(path_l_npy + '/pred',exist_ok=True)
            name = T1c_cur_path.split('\\')[-1].rsplit('.',1)[0]
            np.save(path_l_npy + '/pred/'+ name +'.npy',pred_images)

        ### Evaluations patient-based min-max normalization###
        pred_eva_set_temp = []
        pred_eva_set = []
        patient = os.listdir(self.opt.save_path+'npy/')
        #---each patient---#
        for i in patient:
            pred = glob.glob(self.opt.save_path+'npy/'+str(i)+'/pred/*')
            real = glob.glob(self.opt.save_path+'npy/'+str(i)+'/real/*')
            real_max, real_min = 0, 0
            # ---each slice---#
            for m in range(len(pred)):
                assert pred[m].split('\\')[-1] == real[m].split('\\')[-1], 'slice mis_match, please check carefully!'
                real_images = np.load(real[m])
                real_max, real_min = real_images.max() if real_images.max() > real_max else real_max, real_images.min() if real_images.min() < real_min else real_min
            #---each slice---#
            for j in range(len(pred)):
                pred_images = np.load(pred[j])
                real_images = np.load(real[j])
                ###
                pred_images = (pred_images - real_min) / (real_max - real_min)
                real_images = (real_images - real_min) / (real_max - real_min)
                data_range = 1
                errors = ErrorMetrics(pred_images.astype(np.float32),real_images.astype(np.float32),data_range)
                pred_eva_set_temp.append([errors['MAE'],errors['MSE'],errors['SSIM'],errors['PSNR']])
            # print(pred_eva_set_temp.shape)
            mean = [np.array(pred_eva_set_temp)[:,0].mean(),np.array(pred_eva_set_temp)[:,1].mean(),np.array(pred_eva_set_temp)[:,2].mean(),np.array(pred_eva_set_temp)[:,3].mean()]
            pred_eva_set_temp = []
            pred_eva_set.append(mean)
        # save errors #
        os.makedirs(self.opt.save_path+'errors/',exist_ok=True)
        np.save(self.opt.save_path+'errors/'+ 'errors_' + str(ind_epoch) + '.npy',pred_eva_set)
        # print evaluation results #
        mean_values = [ind_epoch,np.array(pred_eva_set)[:,0].mean(),np.array(pred_eva_set)[:,1].mean(),np.array(pred_eva_set)[:,2].mean(),np.array(pred_eva_set)[:,3].mean()]
        std_values = [ind_epoch,np.array(pred_eva_set)[:,0].std(),np.array(pred_eva_set)[:,1].std(),np.array(pred_eva_set)[:,2].std(),np.array(pred_eva_set)[:,3].std()]
        print(mean_values,std_values)
            
        ### Generating PNG images ###
        patient = os.listdir(self.opt.save_path+'npy/')
        #---each patient---#
        for i in patient:
            path_l_png = self.opt.save_path+'png/'+str(i)
            input_1 = glob.glob(self.opt.save_path+'npy/'+str(i)+'/input_1/*')
            input_2 = glob.glob(self.opt.save_path+'npy/'+str(i)+'/input_2/*')
            pred = glob.glob(self.opt.save_path+'npy/'+str(i)+'/pred/*')
            real = glob.glob(self.opt.save_path+'npy/'+str(i)+'/real/*')
            # initialize min-max for each modality #
            input1_max,input1_min,input2_max,input2_min,real_max,real_min,pred_max,pred_min = 0,0,0,0,0,0,0,0
            #---each slice---#
            # compute min-max of the patient #
            for j in range(len(pred)):
                assert pred[j].split('\\')[-1] == real[j].split('\\')[-1], 'slice mismatch, please check carefully!'
                # load npy slice and adjust min-max value #
                input_1_images = np.load(input_1[j])
                input_2_images = np.load(input_2[j])
                pred_images = np.load(pred[j])
                real_images = np.load(real[j])
                input1_max,input1_min = input_1_images.max() if input_1_images.max()>input1_max else input1_max,input_1_images.min() if input_1_images.min()<input1_min else input1_min
                input2_max,input2_min = input_2_images.max() if input_2_images.max()>input2_max else input2_max,input_2_images.min() if input_2_images.min()<input2_min else input2_min
                real_max,real_min = real_images.max() if real_images.max()>real_max else real_max,real_images.min() if real_images.min()<real_min else real_min
                pred_max,pred_min = pred_images.max() if pred_images.max()>pred_max else pred_max,pred_images.min() if pred_images.min()<pred_min else pred_min
            # normalize each patient and generate images #
            for k in range(len(pred)):
                # load npy slice and adjust min-max value #
                input_1_images = np.load(input_1[k])
                input_2_images = np.load(input_2[k])
                pred_images = np.load(pred[k])
                real_images = np.load(real[k])
                name_input_1 = input_1[k].split('\\')[-1].rsplit('.',1)[0]
                name_input_2 = input_2[k].split('\\')[-1].rsplit('.',1)[0]
                name_pred = pred[k].split('\\')[-1].rsplit('.',1)[0]
                name_real = real[k].split('\\')[-1].rsplit('.',1)[0]
                os.makedirs(path_l_png+'/input_1',exist_ok=True)
                Image.fromarray(np.squeeze((input_1_images-input1_min)/(input1_max-input1_min))*255).convert('L').save(path_l_png +'/input_1/'+name_input_1+'.png')
                os.makedirs(path_l_png+'/input_2',exist_ok=True)
                Image.fromarray(np.squeeze((input_2_images-input2_min)/(input2_max-input2_min))*255).convert('L').save(path_l_png +'/input_2/'+name_input_2+'.png')
                os.makedirs(path_l_png+'/pred',exist_ok=True)
                Image.fromarray(np.squeeze((pred_images-pred_min)/(pred_max-pred_min))*255).convert('L').save(path_l_png +'/pred/'+name_pred+'.png')
                os.makedirs(path_l_png+'/real',exist_ok=True)
                Image.fromarray(np.squeeze((real_images-real_min)/(real_max-real_min))*255).convert('L').save(path_l_png +'/real/'+name_real+'.png')