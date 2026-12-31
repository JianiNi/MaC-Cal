'''
Script for training models.
'''

from torch import optim
import torch
import torch.utils.data
import argparse
import torch.backends.cudnn as cudnn
import os
# Import dataloaders
import Data.cifar10 as cifar10
import Data.cifar100 as cifar100

# Import network models
from Net.resnet import resnet50_mask

# Import train and validation utilities
from train_utils import test_single_epoch, train_mask_epoch

# Import validation metrics
from Metrics.metrics import test_classification_net_train
import numpy as np

import time
from pathlib import Path

dataset_num_classes = {
    'cifar10': 10,
    'cifar100': 100,
}

dataset_loader = {
    'cifar10': cifar10,
    'cifar100': cifar100,
}


models = {
    'resnet50': resnet50_mask,
}



def parseArgs():
    train_batch_size = 512
    test_batch_size = 512
    learning_rate = 0.01
    momentum = 0.9
    optimiser = "sgd"
    loss = "CE"

    weight_decay = 5e-4
    model_name = None
    epoch = 30
    first_milestone = 120 #Milestone for change in lr
    second_milestone = 130 #Milestone for change in lr

    parser = argparse.ArgumentParser(
        description="Training for calibration.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data-aug", action="store_true", dest="data_aug")
    parser.set_defaults(data_aug=True)

    parser.add_argument("-g", action="store_true", dest="gpu",
                        help="Use GPU")
    parser.set_defaults(gpu=True)
    parser.add_argument("-b", type=int, default=train_batch_size,
                        dest="train_batch_size", help="Batch size")
    parser.add_argument("-tb", type=int, default=test_batch_size,
                        dest="test_batch_size", help="Test Batch size")
    parser.add_argument("-e", type=int, default=epoch, dest="epoch",
                        help='Number of training epochs')
    parser.add_argument("--lr", type=float, default=learning_rate,
                        dest="learning_rate", help='Learning rate')
    parser.add_argument("--mom", type=float, default=momentum,
                        dest="momentum", help='Momentum')
    parser.add_argument("--nesterov", action="store_true", dest="nesterov",
                        help="Whether to use nesterov momentum in SGD")
    parser.set_defaults(nesterov=False)
    parser.add_argument("--decay", type=float, default=weight_decay,
                        dest="weight_decay", help="Weight Decay")
    parser.add_argument("--opt", type=str, default=optimiser, choices=['sgd', 'adam'],
                        dest="optimiser",
                        help='Choice of optimisation algorithm')

    parser.add_argument("--loss", type=str, default=loss, choices=['CE'], dest="loss_function",
                        help="Loss function to be used for training")
    parser.add_argument("--loss-mean", action="store_true", dest="loss_mean",
                        help="whether to take mean of loss instead of sum to train")
    parser.set_defaults(loss_mean=False)
    parser.add_argument("--gamma", type=float, default=None)

    parser.add_argument("--save-path", type=str, required=True,
                        dest="save_loc",
                        help='Stage 1 checkpoint under <dataset>/resnet50/')
    parser.add_argument("--model-name", type=str, default=model_name,
                        dest="model_name",
                        help='name of the model')
    parser.add_argument("--first-milestone", type=int, default=first_milestone,
                        dest="first_milestone", help="First milestone to change lr")
    parser.add_argument("--second-milestone", type=int, default=second_milestone,
                        dest="second_milestone", help="Second milestone to change lr")
    parser.add_argument("--sparsity", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1)

    return parser.parse_args()


if __name__ == "__main__":

    
    args = parseArgs()
    torch.manual_seed(args.seed)

    cuda = False
    if (torch.cuda.is_available() and args.gpu):
        cuda = True
    device = torch.device("cuda" if cuda else "cpu")
    print("CUDA set: " + str(cuda))
    
    # ===================path=====================
    path = Path(args.save_loc)
    if len(path.parts) < 3:
        raise ValueError("Expected <dataset>/resnet50/<checkpoint>.model")
    args.dataset = path.parts[-3]
    if args.gamma is None:
        args.gamma = {'cifar10': 0.7, 'cifar100': 0.6}[args.dataset]
    if not 0 < args.gamma < 1 or not 0 <= args.sparsity <= 1:
        raise ValueError("Require 0 < gamma < 1 and 0 <= sparsity <= 1")
    args.model = path.parts[-2]
    if args.model_name is None:
        args.model_name = path.parts[-1].replace(".model", "_mask")

    if (Path('Save') / args.dataset / args.model / (args.model_name + '.model')).resolve() == path.resolve():
        raise ValueError('Stage 2 must not overwrite the stage 1 model')
    num_classes = dataset_num_classes[args.dataset]

    print("====================================================")
    print(args.dataset + '_' + args.model+ '_' + args.model_name)
    print("====================================================")


    # Choosing the model to train
    net = models[args.model](num_classes=num_classes)

    # Setting model name
    


    if cuda:
        net.cuda()
        cudnn.benchmark = True

    # ===================load=====================
    state_dict = torch.load(args.save_loc, map_location=device, weights_only=True)
    missing, unexpected = net.load_state_dict(state_dict, strict=False)
    if set(missing) != {'fc.fc1.weight', 'fc.fc1.bias', 'fc.fc2.weight', 'fc.fc2.bias'} or set(unexpected) != {'fc.weight', 'fc.bias'}:
        raise ValueError("Expected a stage 1 checkpoint with a matching backbone and a linear fc")
    # ===================froz=====================
    for name, param in net.named_parameters():
        if "fc" not in name:
            param.requires_grad = False


    start_epoch = 0
    num_epochs = args.epoch
    if num_epochs < 1:
        raise ValueError('Use at least one epoch')
    
    if args.optimiser == "sgd":
        opt_params = net.parameters()
        optimizer = optim.SGD(opt_params,
                              lr=args.learning_rate,
                              momentum=args.momentum,
                              weight_decay=args.weight_decay,
                              nesterov=args.nesterov)
    elif args.optimiser == "adam":
        opt_params = net.parameters()
        optimizer = optim.Adam(opt_params,
                               lr=args.learning_rate,
                               weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[args.first_milestone, args.second_milestone], gamma=0.1)

    train_loader, val_loader = dataset_loader[args.dataset].get_train_valid_loader(
            batch_size=args.train_batch_size,
            augment=args.data_aug,
            random_seed=args.seed,
            pin_memory=cuda
        )

    test_loader = dataset_loader[args.dataset].get_test_loader(
            batch_size=args.test_batch_size,
            pin_memory=cuda
        )



    best_dif = float('inf')
    for epoch in range(start_epoch, num_epochs):
        start_time = time.time()
        scheduler.step()

        train_loss,acc,conf = train_mask_epoch(epoch,
                                        net,
                                        train_loader,
                                        optimizer,
                                        device,
                                        loss_function=args.loss_function,

                                        loss_mean=args.loss_mean,
                                        sparsity=args.sparsity,
                                        num_classes=num_classes)
        
        test_loss = test_single_epoch(epoch,
                                      net,
                                      val_loader,
                                      device,
                                      loss_function=args.loss_function)
        print('Train-acc: %.4f, conf:%.4f' % (acc, conf))
    
        progress = epoch / num_epochs
        initial_max_step = 0.1
        final_max_step = 0.001
        decay_rate = np.log(final_max_step / initial_max_step)
        max_step = initial_max_step * np.exp(decay_rate * progress)
        err = (conf - args.gamma * acc).detach().cpu().numpy()
        step = np.clip(err, -max_step, max_step)

        args.sparsity -= step
        args.sparsity = np.clip(args.sparsity, 0.0, 1.0)

        if (abs(args.gamma * acc-conf)) < best_dif:
            best_dif = abs(args.gamma * acc-conf)
            save_name = 'Save/'+ args.dataset + '/' + args.model+ '/' +\
                        args.model_name + '.model'
            os.makedirs(os.path.dirname(save_name), exist_ok=True)
            torch.save(net.state_dict(), save_name)

        end_time = time.time()
        epoch_time = end_time - start_time
        print('epoch time:' ,str(epoch_time))
        
    print("===============Test================")
    state_dict = torch.load(save_name, map_location=device, weights_only=True)
    net.load_state_dict(state_dict)
    test_acc, test_conf, test_ece, test_adaece, test_cece, test_nll = test_classification_net_train(net, test_loader, device)
    print('Test-acc: %.4f, conf:%.4f, ece:%.4f, adaece:%.4f, cece:%.4f, nll:%.4f' % (test_acc, test_conf, test_ece, test_adaece, test_cece, test_nll))
