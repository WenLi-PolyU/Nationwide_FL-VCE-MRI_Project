#coding:utf8
import warnings
class DefaultConfig(object):
    # paths #
    ### NEED TO BE CONFIRMED ###
    data_path       = 'data/'      # CHANGE #
    save_path       = 'results/'      # CHANGE #
    
    test_T1c_path   = data_path + 'test/external_test/*/*/*/T1c_reg/*.npy'      # CHANGE #
    test_T1d_path   = data_path + 'test/external_test/*/*/*/T1/*.npy'      # CHANGE #
    test_T2d_path   = data_path + 'test/external_test/*/*/*/T2_reg/*.npy'      # CHANGE #
    
    train_T1c_path   = data_path + 'train/QEH_238/*/*/T1c_reg/*.npy'      # CHANGE #
    train_T1d_path   = data_path + 'train/QEH_238/*/*/T1/*.npy'      # CHANGE #
    train_T2d_path   = data_path + 'train/QEH_238/*/*/T2_reg/*.npy'      # CHANGE #

    # other parameters #
    use_gpu         = True # user GPU or not
    lr              = 0.001 # initial learning rate
    lr_decay        = 0.95 # when val_loss increase, lr = lr*lr_decay
    weight_decay    = 1e-4 #
    batch_size      = 1 # batch size
    epochs          = 101
    decay_epoch     = 100
    dropout         = 0.5
    fold            = 0
    lambda1         = 5
    lambda2         = 10
    gpu_id          = [0]
    checkpoint          = 'checkpointNEW'
    checkpoint_interval = 2
    b1 = 0.5
    b2 = 0.999
    n_critic = 5
    task_id  = 1

def parse(self,kwargs):
        '''
        根据字典kwargs 更新 config参数
        '''
        for k,v in kwargs.items():
            if not hasattr(self,k):
                warnings.warn("Warning: opt has not attribut %s" %k)
            setattr(self,k,v)

        print('user config:')
        for k,v in self.__class__.__dict__.items():
            if not k.startswith('__'):
                print(k,getattr(self,k))

DefaultConfig.parse = parse
opt =DefaultConfig()
