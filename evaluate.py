import torch
import argparse
from torch import nn

# Import dataloaders
import Data.cifar10 as cifar10
import Data.cifar100 as cifar100

# Import network architectures
from Net.resnet import resnet50, resnet50_mask

# Import metrics to compute
from Metrics.metrics import test_classification_net_logits
from Metrics.metrics import ECELoss, AdaptiveECELoss, ClasswiseECELoss

# Import temperature scaling and NLL utilities
from pathlib import Path


# Dataset params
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

models_mask = {
    'resnet50': resnet50_mask,
}


def parseArgs():
    num_bins = 15
    model_name = None
    test_batch_size = 128

    parser = argparse.ArgumentParser(
        description="Evaluating a single model on calibration metrics.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model-name", type=str, default=model_name,
                        dest="model_name", help='name of the model')
    parser.add_argument("--save-path", type=str, required=True,
                        dest="save_loc",
                        help='Path to import the model')
    parser.add_argument("--num-bins", type=int, default=num_bins, dest="num_bins",
                        help='Number of bins')
    parser.add_argument("-g", action="store_true", dest="gpu",
                        help="Use GPU")
    parser.set_defaults(gpu=True)
    parser.add_argument("-tb", type=int, default=test_batch_size,
                        dest="test_batch_size", help="Test Batch size")

    return parser.parse_args()

def get_logits_labels(data_loader, net):
    device = next(net.parameters()).device
    logits_list = []
    labels_list = []
    net.eval()
    with torch.no_grad():
        for data, label in data_loader:
            data = data.to(device)
            logits = net(data)
            logits_list.append(logits)
            labels_list.append(label)
        logits = torch.cat(logits_list).to(device)
        labels = torch.cat(labels_list).to(device)
    return logits, labels


if __name__ == "__main__":

    # Checking if GPU is available
    cuda = False
    if (torch.cuda.is_available()):
        cuda = True

    # Setting additional parameters
    torch.manual_seed(1)
    device = torch.device("cuda" if cuda else "cpu")

    args = parseArgs()

    path = Path(args.save_loc)
    args.dataset = path.parts[-3]
    args.model = path.parts[-2]
    model_basename = path.stem

    if args.model_name is None:
        args.model_name = args.model

    dataset = args.dataset
    model_name = args.model_name
    num_bins = args.num_bins

    print("===========================")
    print(model_name)
    print(path.parts[-1])
    print("===========================")

    # Taking input for the dataset
    num_classes = dataset_num_classes[dataset]
    test_loader = dataset_loader[args.dataset].get_test_loader(
            batch_size=args.test_batch_size,
            pin_memory=cuda
        )

    state_dict = torch.load(args.save_loc, map_location=device, weights_only=True)
    state_dict = {k.removeprefix('module.'): v for k,v in state_dict.items()}
    if 'fc.fc1.weight' in state_dict:
        model = models_mask[model_name]
    else:
        model = models[model_name]

    net = model(num_classes=num_classes, temp=1.0)
    net.to(device)
    net.load_state_dict(state_dict)

    nll_criterion = nn.CrossEntropyLoss().to(device)
    ece_criterion = ECELoss(n_bins=num_bins).to(device)
    adaece_criterion = AdaptiveECELoss(n_bins=num_bins).to(device)
    cece_criterion = ClasswiseECELoss(n_bins=num_bins).to(device)

    logits, labels = get_logits_labels(test_loader, net)
    conf_matrix, p_accuracy, _, _, p_conf = test_classification_net_logits(logits, labels)

    p_ece = ece_criterion(logits, labels).item()
    p_adaece = adaece_criterion(logits, labels).item()
    p_cece = cece_criterion(logits, labels).item()
    p_nll = nll_criterion(logits, labels).item()


    res_str = 'acc:{:.4f} conf:{:.4f} nll:{:.4f} ece:{:.4f} adaece:{:.4f} cece:{:.4f}'.format(p_accuracy,p_conf,  p_nll,  p_ece,  p_adaece, p_cece)
    print(res_str)


    
