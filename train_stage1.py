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
from Net.resnet import resnet50


# Import train and validation utilities
from train_utils import train_single_epoch, test_single_epoch

# Import validation metrics
from Metrics.metrics import test_classification_net_train

import time

dataset_num_classes = {
    'cifar10': 10,
    'cifar100': 100,
}

dataset_loader = {
    'cifar10': cifar10,
    'cifar100': cifar100,
}

models = {
    'resnet50': resnet50,
}


def parseArgs():
    default_dataset = 'cifar10'
    train_batch_size = 256
    test_batch_size = 512
    learning_rate = 0.1
    momentum = 0.9
    optimiser = "sgd"
    loss = "CE"

    weight_decay = 5e-4
    save_loc = './'
    model_name = None
    saved_model_name = "resnet50_cross_entropy_350.model"
    model = "resnet50"
    epoch = 350
    first_milestone = 150 #Milestone for change in lr
    second_milestone = 250 #Milestone for change in lr

    parser = argparse.ArgumentParser(
        description="Training for calibration.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset", type=str, default=default_dataset, choices=list(dataset_loader),
                        dest="dataset", help='dataset to train on')
    parser.add_argument("--data-aug", action="store_true", dest="data_aug")
    parser.set_defaults(data_aug=True)

    parser.add_argument("-g", action="store_true", dest="gpu",
                        help="Use GPU")
    parser.set_defaults(gpu=True)
    parser.add_argument("--load", action="store_true", dest="load",
                        help="Load from pretrained model")
    parser.set_defaults(load=False)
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

    parser.add_argument("--saved_model_name", type=str, default=saved_model_name,
                        dest="saved_model_name", help="file name of the pre-trained model")
    parser.add_argument("--save-path", type=str, default=save_loc,
                        dest="save_loc",
                        help='Path to export the model')
    parser.add_argument("--model-name", type=str, default=model_name,
                        dest="model_name",
                        help='name of the model')

    parser.add_argument("--model", type=str, default=model, choices=list(models), dest="model",
                        help='Model to train')
    parser.add_argument("--first-milestone", type=int, default=first_milestone,
                        dest="first_milestone", help="First milestone to change lr")
    parser.add_argument("--second-milestone", type=int, default=second_milestone,
                        dest="second_milestone", help="Second milestone to change lr")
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


    num_classes = dataset_num_classes[args.dataset]

    # Choosing the model to train
    net = models[args.model](num_classes=num_classes)

    # Setting model name
    if args.model_name is None:
        args.model_name = str(args.loss_function)


    if cuda:
        net.cuda()
        cudnn.benchmark = True

    start_epoch = 0
    num_epochs = args.epoch
    if args.load:
        net.load_state_dict(torch.load(args.save_loc + args.saved_model_name, map_location=device, weights_only=True))
        # Loading restores weights only; CE.model has no epoch suffix.
        suffix = os.path.splitext(args.saved_model_name)[0].rsplit('_', 1)[-1]
        start_epoch = int(suffix) if suffix.isdigit() else 0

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
    training_set_loss = {}
    val_set_loss = {}
    test_set_loss = {}
    val_set_err = {}

    for epoch in range(0, start_epoch):
        scheduler.step()

    best_val_acc = -1.0
    best_epoch = 0
    s_time = time.time()
    for epoch in range(start_epoch, num_epochs):
        start_time = time.time()
        scheduler.step()

        train_loss = train_single_epoch(epoch,
                                        net,
                                        train_loader,
                                        optimizer,
                                        device,
                                        loss_function=args.loss_function,

                                        loss_mean=args.loss_mean,
                                        num_classes=num_classes)
        
        test_loss = test_single_epoch(epoch,
                                      net,
                                      val_loader,
                                      device,
                                      loss_function=args.loss_function)
        val_acc, val_conf, val_ece, val_adaece, val_cece, val_nll = test_classification_net_train(net, val_loader, device)
        print('acc: %.4f, conf:%.4f, ece:%.4f, adaece:%.4f, cece:%.4f, nll:%.4f,' % (val_acc, val_conf, val_ece, val_adaece, val_cece, val_nll))
              
        training_set_loss[epoch] = train_loss
        test_set_loss[epoch] = test_loss
        val_set_err[epoch] = 1 - val_acc

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            print('New best error: %.4f' % (1 - best_val_acc))
            save_name = 'Save/'+ args.dataset + '/' + args.model+ '/' +\
                        args.model_name + '.model'
            os.makedirs(os.path.dirname(save_name), exist_ok=True)
            torch.save(net.state_dict(), save_name)

        end_time = time.time()
        epoch_time = end_time - start_time
        print('epoch time:' ,str(epoch_time))
    e_time = time.time()
    all_time = e_time - s_time
    print('end time:' ,str(all_time))
